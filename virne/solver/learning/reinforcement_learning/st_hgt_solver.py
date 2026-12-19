"""ST-HGT-PPO Solver: Ephemeris-Aware Spatio-Temporal Heterogeneous Graph Transformer
with Anchor Shortest-Delay Structural Bias and Handover-Risk-Aware Reward Shaping."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
import torch
from omegaconf import DictConfig
from torch_geometric.data import Batch, Data

from virne.core import Controller, Counter, Logger, Recorder
from virne.network import PhysicalNetwork, VirtualNetwork
from virne.solver import SolverRegistry
from virne.solver.learning.rl_core import JointPRStepInstanceRLEnv
from virne.solver.learning.rl_core.instance_agent import InstanceAgent
from virne.solver.learning.rl_core.policy_builder import OptimizerBuilder
from virne.solver.learning.rl_core.rl_solver import PPOSolver
from virne.solver.learning.rl_policy.st_hgt_policy import STHGTActorCritic

LINK_TYPE_MAP = {'G2G': 0, 'A2G': 1, 'A2A': 2, 'ISL': 3, 'S2A': 4, 'S2G': 5}
P_NODE_FEAT_DIM = 9
P_EDGE_FEAT_DIM = 3
V_NODE_FEAT_DIM = 6
V_EDGE_FEAT_DIM = 2
ANCHOR_FEAT_DIM = 4


class STHGTInstanceEnv(JointPRStepInstanceRLEnv):
    """Instance RL environment extracting heterogeneous SAGIN, ephemeris, and anchor features."""

    def __init__(
        self,
        p_net: PhysicalNetwork,
        v_net: VirtualNetwork,
        controller: Controller,
        recorder: Recorder,
        counter: Counter,
        logger: Logger,
        config: DictConfig,
        **kwargs,
    ):
        super().__init__(p_net, v_net, controller, recorder, counter, logger, config, **kwargs)
        st_cfg = config.get('st_hgt', {})
        self.use_handover_risk_reward: bool = bool(st_cfg.get('use_handover_risk_reward', True))
        self.handover_risk_coef: float = float(st_cfg.get('handover_risk_coef', 0.15))
        self.use_lifetime_aware_risk: bool = bool(st_cfg.get('use_lifetime_aware_risk', False))
        self.risk_mode: str = str(st_cfg.get('risk_mode', 'lifetime' if self.use_lifetime_aware_risk else 'targeted'))
        if self.risk_mode == 'lifetime':
            self.use_lifetime_aware_risk = True
        self.ephemeris_horizon_sec: float = float(st_cfg.get('ephemeris_horizon_sec', 600.0))
        self.use_ephemeris: bool = bool(st_cfg.get('use_ephemeris', True))
        self.use_anchor_bias: bool = bool(st_cfg.get('use_anchor_bias', True))
        self.anchor_bw_filter: bool = bool(st_cfg.get('anchor_bw_filter', True))
        self._last_routed_v_links: set = set()
        self._last_placed_p_node: int | None = None

    def reset(self):
        self._last_routed_v_links = set()
        self._last_placed_p_node = None
        return super().reset()

    def step(self, p_node_id: int):
        prev_routed = set(self.solution['link_paths'].keys())
        self._last_placed_p_node = int(p_node_id)
        step_out = super().step(p_node_id)
        curr_routed = set(self.solution['link_paths'].keys())
        newly_routed = curr_routed - prev_routed

        if self.use_handover_risk_reward and self.handover_risk_coef > 0.0:
            risk = self._compute_step_handover_risk(self._last_placed_p_node, newly_routed)
            step_out = (step_out[0], float(step_out[1]) - self.handover_risk_coef * risk, *step_out[2:])
        self._last_routed_v_links = curr_routed
        return step_out

    def _compute_step_handover_risk(self, p_node_id: int, newly_routed: set) -> float:
        """Compute step-wise handover risk under three selectable fixed formulations:
        - 'linear': dense (1 - rct) signal;
        - 'targeted' (default v2): quadratic urgency only when rct < 0.4;
        - 'lifetime': lifetime-aligned exposure ((L - RCT_sec)/L)^2 for rct < 1 and RCT_sec < L."""
        if self.risk_mode == 'lifetime' or self.use_lifetime_aware_risk:
            vn_lifetime = max(float(getattr(self.v_net, 'lifetime', 500.0)), 1.0)

            def _urgency(rct_val: float) -> float:
                if rct_val >= 1.0 - 1e-6:
                    return 0.0
                rct_sec = self.ephemeris_horizon_sec * rct_val
                if rct_sec >= vn_lifetime:
                    return 0.0
                return ((vn_lifetime - rct_sec) / vn_lifetime) ** 2
        elif self.risk_mode == 'linear':
            def _urgency(rct_val: float) -> float:
                return max(0.0, 1.0 - rct_val)
        else:
            def _urgency(rct_val: float, threshold: float = 0.4) -> float:
                if rct_val >= threshold:
                    return 0.0
                return ((threshold - rct_val) / threshold) ** 2

        risk = 0.0
        # 1. Node stability risk: only penalize space/air nodes whose incident links are breaking soon
        if p_node_id in self.p_net.nodes:
            layer = int(self.p_net.nodes[p_node_id].get('layer', 0))
            inc_rcts = [
                float(self.p_net.edges[p_node_id, nb].get('rct', 1.0))
                for nb in self.p_net.neighbors(p_node_id)
            ]
            min_rct = min(inc_rcts) if inc_rcts else 0.0
            if layer == 2:
                risk += 0.25 * _urgency(min_rct)
            elif layer == 1:
                risk += 0.10 * _urgency(min_rct)

        # 2. Link stability risk: penalize paths traversing imminent-break S2A/S2G links
        if newly_routed:
            link_risks = []
            for vl in newly_routed:
                p_links = self.solution['link_paths'].get(vl, [])
                if not p_links:
                    continue
                path_min_rct = min(
                    float(self.p_net.edges[e].get('rct', 1.0))
                    for e in p_links
                    if self.p_net.has_edge(e[0], e[1])
                )
                link_risks.append(_urgency(path_min_rct))
            if link_risks:
                risk += float(np.mean(link_risks))
        return risk

    def get_observation(self) -> Dict[str, Any]:
        p_net = self.p_net
        v_net = self.v_net
        num_p = p_net.num_nodes
        num_v = v_net.num_nodes
        placed_p_set = set(self.solution['node_slots'].values())

        # --- Physical node features [N_p, 9] & node types [N_p] ---
        p_x = np.zeros((num_p, P_NODE_FEAT_DIM), dtype=np.float32)
        p_node_type = np.zeros(num_p, dtype=np.int64)
        max_deg = max(1, max((d for _, d in p_net.degree()), default=1))
        for i in range(num_p):
            nd = p_net.nodes[i]
            cpu = float(nd.get('cpu', 0.0))
            max_cpu = max(float(nd.get('max_cpu', max(cpu, 1.0))), 1.0)
            layer = int(nd.get('layer', 0))
            p_node_type[i] = min(max(layer, 0), 2)
            nbs = list(p_net.neighbors(i))
            if nbs:
                bws = [float(p_net.edges[i, nb].get('bw', 0.0)) for nb in nbs]
                ltcs = [float(p_net.edges[i, nb].get('ltc', 1.0)) for nb in nbs]
                rcts = [float(p_net.edges[i, nb].get('rct', 1.0)) for nb in nbs]
                sum_bw = sum(bws) / 1000.0
                mean_ltc = float(np.mean(ltcs)) / 50.0
                mean_rct = float(np.mean(rcts))
                min_rct = float(min(rcts))
            else:
                sum_bw, mean_ltc, mean_rct, min_rct = 0.0, 1.0, 0.0, 0.0
            p_x[i] = [
                cpu / 120.0,
                max_cpu / 120.0,
                cpu / max_cpu,
                1.0 if i in placed_p_set else 0.0,
                len(nbs) / float(max_deg),
                sum_bw,
                mean_ltc,
                mean_rct if self.use_ephemeris else 0.0,
                min_rct if self.use_ephemeris else 0.0,
            ]

        # --- Physical edges (bidirectional) ---
        src_list, dst_list = [], []
        e_attr_list, e_type_list, e_rct_list, e_dltc_list = [], [], [], []
        for u, v, ed in p_net.edges(data=True):
            bw = float(ed.get('bw', 0.0))
            max_bw = max(float(ed.get('max_bw', max(bw, 1.0))), 1.0)
            ltc = float(ed.get('ltc', 1.0))
            rct = float(ed.get('rct', 1.0))
            dltc = float(ed.get('delta_ltc', 0.0))
            etype = LINK_TYPE_MAP.get(str(ed.get('link_type', 'G2G')), 0)
            feat = [bw / 120.0, bw / max_bw, ltc / 50.0]
            for a, b in ((u, v), (v, u)):
                src_list.append(a)
                dst_list.append(b)
                e_attr_list.append(feat)
                e_type_list.append(etype)
                e_rct_list.append(rct if self.use_ephemeris else 0.0)
                e_dltc_list.append(np.clip(dltc / 10.0, -1.0, 1.0) if self.use_ephemeris else 0.0)

        if src_list:
            p_edge_index = np.array([src_list, dst_list], dtype=np.int64)
            p_edge_attr = np.array(e_attr_list, dtype=np.float32)
            p_edge_type = np.array(e_type_list, dtype=np.int64)
            p_edge_rct = np.array(e_rct_list, dtype=np.float32)
            p_edge_dltc = np.array(e_dltc_list, dtype=np.float32)
        else:
            p_edge_index = np.zeros((2, 0), dtype=np.int64)
            p_edge_attr = np.zeros((0, P_EDGE_FEAT_DIM), dtype=np.float32)
            p_edge_type = np.zeros((0,), dtype=np.int64)
            p_edge_rct = np.zeros((0,), dtype=np.float32)
            p_edge_dltc = np.zeros((0,), dtype=np.float32)

        # --- Virtual graph features ---
        curr_v = int(self.curr_v_node_id) if self.num_placed_v_net_nodes < num_v else 0
        v_dim = V_NODE_FEAT_DIM + (1 if self.use_lifetime_aware_risk else 0)
        norm_lifetime = min(float(getattr(v_net, 'lifetime', 500.0)) / max(self.ephemeris_horizon_sec, 1.0), 2.0) / 2.0
        v_x = np.zeros((num_v, v_dim), dtype=np.float32)
        for i in range(num_v):
            nd = v_net.nodes[i]
            nbs = list(v_net.neighbors(i))
            v_bws = [float(v_net.edges[i, nb].get('bw', 0.0)) for nb in nbs]
            v_ltcs = [float(v_net.edges[i, nb].get('ltc', 50.0)) for nb in nbs]
            base_feat = [
                float(nd.get('cpu', 0.0)) / 50.0,
                len(nbs) / max(float(num_v), 1.0),
                1.0 if i in self.solution['node_slots'] else 0.0,
                1.0 if i == curr_v else 0.0,
                (sum(v_bws) / 200.0) if v_bws else 0.0,
                (float(np.mean(v_ltcs)) / 100.0) if v_ltcs else 0.5,
            ]
            if self.use_lifetime_aware_risk:
                base_feat.append(norm_lifetime)
            v_x[i] = base_feat

        v_src, v_dst, v_eattr = [], [], []
        for u, v, ed in v_net.edges(data=True):
            feat = [float(ed.get('bw', 0.0)) / 50.0, float(ed.get('ltc', 50.0)) / 100.0]
            for a, b in ((u, v), (v, u)):
                v_src.append(a)
                v_dst.append(b)
                v_eattr.append(feat)
        if v_src:
            v_edge_index = np.array([v_src, v_dst], dtype=np.int64)
            v_edge_attr = np.array(v_eattr, dtype=np.float32)
        else:
            v_edge_index = np.zeros((2, 0), dtype=np.int64)
            v_edge_attr = np.zeros((0, V_EDGE_FEAT_DIM), dtype=np.float32)

        # --- Anchor shortest-delay & bottleneck feasibility features [N_p, 4] ---
        anchor_feat = self._compute_anchor_features(curr_v, num_p)

        return {
            'p_net_x': p_x,
            'p_net_node_type': p_node_type,
            'p_net_edge_index': p_edge_index,
            'p_net_edge_attr': p_edge_attr,
            'p_net_edge_type': p_edge_type,
            'p_net_edge_rct': p_edge_rct,
            'p_net_edge_delta_ltc': p_edge_dltc,
            'v_net_x': v_x,
            'v_net_edge_index': v_edge_index,
            'v_net_edge_attr': v_edge_attr,
            'curr_v_node_id': curr_v,
            'anchor_feat': anchor_feat,
            'action_mask': self.generate_action_mask(),
        }

    def _compute_anchor_features(self, curr_v: int, num_p: int) -> np.ndarray:
        """Compute per-physical-node shortest-delay & feasibility features w.r.t. placed anchors."""
        anchor_feat = np.zeros((num_p, ANCHOR_FEAT_DIM), dtype=np.float32)
        if not self.use_anchor_bias:
            return anchor_feat
        if self.num_placed_v_net_nodes == 0 or curr_v >= self.v_net.num_nodes:
            # First node: no placed anchors yet -> neutral feasibility = 1.0
            anchor_feat[:, 3] = 1.0
            return anchor_feat

        anchors: List[Tuple[int, float, float]] = []
        for nb in self.v_net.neighbors(curr_v):
            if nb in self.solution['node_slots'] and self.solution['node_slots'][nb] != -1:
                p_anc = int(self.solution['node_slots'][nb])
                req_bw = float(self.v_net.edges[curr_v, nb].get('bw', 0.0))
                req_ltc = float(self.v_net.edges[curr_v, nb].get('ltc', 100.0))
                anchors.append((p_anc, req_bw, req_ltc))

        if not anchors:
            anchor_feat[:, 3] = 1.0
            return anchor_feat

        worst_margin = np.full(num_p, 1.0, dtype=np.float32)
        sum_delay = np.zeros(num_p, dtype=np.float32)
        sum_hops = np.zeros(num_p, dtype=np.float32)
        feasible_cnt = np.zeros(num_p, dtype=np.float32)

        for p_anc, req_bw, req_ltc in anchors:
            if self.anchor_bw_filter:
                # Build bandwidth-feasible subgraph view (zero-copy edge filter)
                sub_edges = [
                    (u, v) for u, v, d in self.p_net.edges(data=True)
                    if float(d.get('bw', 0.0)) >= req_bw
                ]
                sub_g = self.p_net.edge_subgraph(sub_edges)
            else:
                # CARE w/o BF: compute path features without bandwidth filtering
                sub_g = self.p_net
            if p_anc in sub_g:
                ltc_dists = nx.single_source_dijkstra_path_length(sub_g, p_anc, weight='ltc')
                hop_dists = nx.single_source_shortest_path_length(sub_g, p_anc)
            else:
                ltc_dists = {p_anc: 0.0}
                hop_dists = {p_anc: 0}

            for p in range(num_p):
                if p in ltc_dists:
                    d_ltc = float(ltc_dists[p])
                    d_hop = float(hop_dists.get(p, 10))
                    margin = np.clip((req_ltc - d_ltc) / 100.0, -1.0, 1.0)
                    if d_ltc <= req_ltc + 1e-6:
                        feasible_cnt[p] += 1.0
                else:
                    d_ltc = 100.0
                    d_hop = 10.0
                    margin = -1.0
                worst_margin[p] = min(worst_margin[p], margin)
                sum_delay[p] += min(d_ltc / 100.0, 1.0)
                sum_hops[p] += min(d_hop / 10.0, 1.0)

        n_anc = float(len(anchors))
        anchor_feat[:, 0] = worst_margin
        anchor_feat[:, 1] = sum_delay / n_anc
        anchor_feat[:, 2] = sum_hops / n_anc
        anchor_feat[:, 3] = feasible_cnt / n_anc
        return anchor_feat


def _single_obs_to_pyg(obs: Dict[str, Any]) -> Tuple[Data, Data]:
    p_data = Data(
        x=torch.from_numpy(obs['p_net_x']),
        edge_index=torch.from_numpy(obs['p_net_edge_index']),
        edge_attr=torch.from_numpy(obs['p_net_edge_attr']),
        node_type=torch.from_numpy(obs['p_net_node_type']),
        edge_type=torch.from_numpy(obs['p_net_edge_type']),
        edge_rct=torch.from_numpy(obs['p_net_edge_rct']),
        edge_delta_ltc=torch.from_numpy(obs['p_net_edge_delta_ltc']),
    )
    v_data = Data(
        x=torch.from_numpy(obs['v_net_x']),
        edge_index=torch.from_numpy(obs['v_net_edge_index']),
        edge_attr=torch.from_numpy(obs['v_net_edge_attr']),
    )
    return p_data, v_data


def obs_as_tensor_for_st_hgt(obs: Any, device: torch.device) -> Dict[str, Any]:
    obs_list = [obs] if isinstance(obs, dict) else list(obs)
    p_list, v_list = [], []
    curr_v_ids, anchor_feats, action_masks = [], [], []
    for o in obs_list:
        p_d, v_d = _single_obs_to_pyg(o)
        p_list.append(p_d)
        v_list.append(v_d)
        curr_v_ids.append(o['curr_v_node_id'])
        anchor_feats.append(o['anchor_feat'])
        action_masks.append(o['action_mask'])

    return {
        'p_net': Batch.from_data_list(p_list).to(device),
        'v_net': Batch.from_data_list(v_list).to(device),
        'curr_v_node_id': torch.as_tensor(np.array(curr_v_ids), dtype=torch.long, device=device),
        'anchor_feat': torch.as_tensor(np.array(anchor_feats), dtype=torch.float32, device=device),
        'action_mask': torch.as_tensor(np.array(action_masks), dtype=torch.float32, device=device),
    }


def build_st_hgt_policy(agent: Any):
    cfg = agent.config
    st_cfg = cfg.get('st_hgt', {})
    is_lifetime = bool(st_cfg.get('use_lifetime_aware_risk', False)) or (str(st_cfg.get('risk_mode', 'targeted')) == 'lifetime')
    v_dim = V_NODE_FEAT_DIM + (1 if is_lifetime else 0)
    policy = STHGTActorCritic(
        p_net_num_nodes=cfg.simulation.p_net_setting_num_nodes,
        p_net_x_dim=P_NODE_FEAT_DIM,
        p_net_edge_dim=P_EDGE_FEAT_DIM,
        v_net_x_dim=v_dim,
        v_net_edge_dim=V_EDGE_FEAT_DIM,
        anchor_dim=ANCHOR_FEAT_DIM,
        embedding_dim=int(cfg.nn.embedding_dim),
        num_layers=int(cfg.nn.num_gnn_layers),
        num_heads=int(st_cfg.get('num_heads', 4)),
        dropout_prob=float(cfg.nn.dropout_prob),
        use_hetero_rel=bool(st_cfg.get('use_hetero_rel', True)),
        hetero_mode=str(st_cfg.get('hetero_mode', 'full')),
        use_ephemeris=bool(st_cfg.get('use_ephemeris', True)),
        use_anchor_bias=bool(st_cfg.get('use_anchor_bias', True)),
    ).to(agent.device)
    optimizer = OptimizerBuilder.build_optimizer(cfg, policy)
    return policy, optimizer


@SolverRegistry.register(solver_name='st_hgt_ppo', solver_type='r_learning')
class STHGTPpoSolver(InstanceAgent, PPOSolver):
    """Ephemeris-Aware Spatio-Temporal Heterogeneous Graph Transformer PPO Solver."""

    def __init__(self, controller, recorder, counter, logger, config, **kwargs):
        InstanceAgent.__init__(self, STHGTInstanceEnv)
        PPOSolver.__init__(
            self,
            controller,
            recorder,
            counter,
            logger,
            config,
            build_st_hgt_policy,
            obs_as_tensor_for_st_hgt,
            **kwargs,
        )

    def learn_singly(self, env, num_epochs=1, **kwargs):
        """Train with CosineAnnealingLR and retain the best-performing checkpoint."""
        import copy
        import time

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(int(num_epochs), 1), eta_min=1e-4
        )
        best_score = -1e9
        best_state = None
        start_time = time.time()

        for epoch_id in range(num_epochs):
            self.logger.info(f'Training Epoch: {epoch_id}')
            self.training_epoch_id = epoch_id
            instance = env.reset(seed=self.get_training_seed())
            success_count = 0
            did_update = False
            epoch_logprobs = []
            while True:
                solution, instance_buffer, last_value = self.learn_with_instance(instance)
                epoch_logprobs += instance_buffer.logprobs
                self.merge_instance_experience(instance, solution, instance_buffer, last_value)
                if solution.is_feasible():
                    success_count += 1
                if self.buffer.size() >= self.target_steps:
                    update_steps = (
                        self.get_update_steps(instance_buffer)
                        if hasattr(self, 'get_update_steps')
                        else 1
                    )
                    for _ in range(update_steps):
                        self.update()
                        did_update = True
                instance, reward, done, info = env.step(solution)
                if done:
                    break

            if did_update:
                scheduler.step()
            epoch_logprobs_tensor = np.concatenate(epoch_logprobs, axis=0)
            time_cost = time.time() - start_time
            ac_rate = success_count / max(int(env.v_net_simulator.num_v_nets), 1)
            r2c = float(info.get('long_term_r2c_ratio', 0.0))
            curr_lr = float(self.optimizer.param_groups[0]['lr'])
            # Track best checkpoint (composite survival-oriented score)
            score = ac_rate + 0.3 * r2c
            if score >= best_score:
                best_score = score
                best_state = copy.deepcopy(self.policy.state_dict())
                if self.rank == 0:
                    self.save_model('best_model.pkl')

            self.logger.info(
                f'\nepoch {epoch_id:4d}, success_count {success_count:5d}, r2c {r2c:1.4f}, '
                f'lr {curr_lr:.6f}, mean logprob {epoch_logprobs_tensor.mean():2.4f}, time_cost {time_cost:.1f}'
            )
            self.logger.log(
                {
                    'train_epochs/epoch': epoch_id,
                    'train_epochs/success_count': success_count,
                    'train_epochs/r2c': r2c,
                    'train_epochs/mean_logprob': epoch_logprobs_tensor.mean(),
                    'train_epochs/time_cost': time_cost,
                },
                step=epoch_id,
            )
            if self.rank == 0:
                if (epoch_id + 1) != num_epochs and (epoch_id + 1) % self.config.training.save_interval == 0:
                    self.save_model(f'model-{epoch_id}.pkl')
                    self.save_model('model.pkl')
                if (epoch_id + 1) != num_epochs and (epoch_id + 1) % self.config.training.eval_interval == 0:
                    self.validate(env)

        # Restore peak policy weights before final save & evaluation
        if best_state is not None:
            self.policy.load_state_dict(best_state)
            if self.rank == 0:
                self.save_model('model.pkl')
