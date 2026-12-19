# ==============================================================================
# FlagVNE-Adapted Solver (IJCAI 2024: GeminiLight/flag-vne)
# Faithful port of official FlagVNE into Virne DynamicSAGINEnvironment:
#   - Original FlagVNE observation features ONLY (no ephemeris/RCT/anchor/risk)
#   - Original FlagVNE bidirectional (v_node, p_node) action space
#   - Original FlagVNE reward function:
#       +r2c_ratio on full VN success, +1/|V| on intermediate step, -1/|V| on failure
#   - Transactional place_and_route with CPU, BW, and propagation delay constraints
#   - Single-policy PPO (official FlagVneMetaFreeSinglePolicy variant, avoiding
#     deprecated higher/torchopt dependencies incompatible with PyTorch 2.13)
#   - Size-invariant Critic head for zero-shot Iridium -> OneWeb / Starlink transfer
# ==============================================================================

import numpy as np
import networkx as nx
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from torch_geometric.data import Data, Batch
from omegaconf import DictConfig

from virne.network import PhysicalNetwork, VirtualNetwork
from virne.core import Controller, Recorder, Counter, Solution, Logger
from virne.solver import SolverRegistry
from virne.solver.learning.rl_core.instance_rl_environment import InstanceRLEnv
from virne.solver.learning.rl_core.rl_solver import PPOSolver
from virne.solver.learning.rl_core.instance_agent import InstanceAgent
from virne.solver.learning.rl_policy.flag_vne_policy import FlagVneActorCritic
from virne.solver.learning.utils import apply_mask_to_logit, get_pyg_data


class FlagVneInstanceEnv(InstanceRLEnv):
    """
    Bidirectional (v_node, p_node) InstanceRLEnv faithful to official FlagVNE.
    Uses ONLY original FlagVNE features (CPU, BW aggregations, degree, avg_distance,
    node placement status, VN size/progress) — no EFA-VNE ephemeris, anchor, or risk.
    """

    def __init__(self, p_net: PhysicalNetwork, v_net: VirtualNetwork,
                 controller: Controller, recorder: Recorder, counter: Counter,
                 logger: Logger, config: DictConfig, **kwargs):
        super().__init__(p_net, v_net, controller, recorder, counter, logger, config, **kwargs)
        self._p_nodes = list(self.p_net.nodes)
        self._v_nodes = list(self.v_net.nodes)
        self._num_p = len(self._p_nodes)
        self._num_v = len(self._v_nodes)

        # Static benchmarks for feature normalization (matching Virne/FlagVNE scale)
        p_cpus = [float(self.p_net.nodes[n].get('max_cpu', self.p_net.nodes[n].get('cpu', 100.0))) for n in self._p_nodes]
        self._cpu_bench = max(max(p_cpus, default=100.0), 1.0)
        p_bws = [float(self.p_net.edges[e].get('max_bw', self.p_net.edges[e].get('bw', 100.0))) for e in self.p_net.edges]
        self._bw_bench = max(max(p_bws, default=100.0), 1.0)
        p_degs = [float(self.p_net.degree[n]) for n in self._p_nodes]
        max_deg = max(max(p_degs, default=1.0), 1.0)
        self._p_deg_norm = np.array(p_degs, dtype=np.float32).reshape(-1, 1) / max_deg
        self._bw_sum_bench = max(self._bw_bench * max_deg, 1.0)

        # Precompute hop distance matrix for avg_distance feature (fast BFS)
        self._hop_dist = None
        self._max_hop = 1.0

    def _ensure_hop_dist(self):
        if self._hop_dist is None:
            dist_mat = np.full((self._num_p, self._num_p), float(self._num_p), dtype=np.float32)
            for src, lengths in nx.all_pairs_shortest_path_length(self.p_net):
                for dst, d in lengths.items():
                    if src < self._num_p and dst < self._num_p:
                        dist_mat[src, dst] = float(d)
            finite = dist_mat[dist_mat < float(self._num_p)]
            self._max_hop = float(finite.max()) if finite.size > 0 else 1.0
            self._max_hop = max(self._max_hop, 1.0)
            self._hop_dist = dist_mat / self._max_hop

    def _compute_avg_distance(self) -> np.ndarray:
        selected = list(self.solution['node_slots'].values())
        if not selected:
            return np.zeros((self._num_p, 1), dtype=np.float32)
        self._ensure_hop_dist()
        sub = self._hop_dist[:, selected]
        return sub.mean(axis=1, keepdims=True).astype(np.float32)

    def generate_action_mask(self) -> np.ndarray:
        """
        Joint bidirectional action mask of shape (v_net_size, p_net_num_nodes).
        Entry [v_idx, p_idx] == 1.0 iff v_idx is unplaced, p_idx is unused, and
        p_net.nodes[p_idx]['cpu'] >= v_net.nodes[v_idx]['cpu'].
        """
        mask = np.zeros((self._num_v, self._num_p), dtype=np.float32)
        placed_v = set(self.solution['node_slots'].keys())
        used_p = set(self.solution['node_slots'].values())

        p_cpu = np.array([float(self.p_net.nodes[p].get('cpu', 0.0)) for p in self._p_nodes], dtype=np.float32)
        avail_p = np.ones(self._num_p, dtype=bool)
        if not self.reusable:
            for p in used_p:
                if 0 <= p < self._num_p:
                    avail_p[p] = False

        for v in self._v_nodes:
            if v in placed_v:
                continue
            req_cpu = float(self.v_net.nodes[v].get('cpu', 0.0))
            feasible = avail_p & (p_cpu >= req_cpu - 1e-9)
            mask[v, feasible] = 1.0

        self._no_feasible_action = (mask.sum() == 0.0)
        return mask

    def _get_p_net_obs(self):
        placed_v = set(self.solution['node_slots'].keys())
        used_p = set(self.solution['node_slots'].values())

        cpu = np.array([float(self.p_net.nodes[p].get('cpu', 0.0)) / self._cpu_bench for p in self._p_nodes], dtype=np.float32).reshape(-1, 1)
        v_size = np.full((self._num_p, 1), self._num_v / 10.0, dtype=np.float32)
        v_placed = np.full((self._num_p, 1), len(placed_v) / 10.0, dtype=np.float32)

        # p_nodes_status: [is_selected, is_neighbor_of_selected]
        p_status = np.zeros((self._num_p, 2), dtype=np.float32)
        for p in used_p:
            if 0 <= p < self._num_p:
                p_status[p, 0] = 1.0
                for nb in self.p_net.adj[p]:
                    if 0 <= nb < self._num_p:
                        p_status[nb, 1] = 1.0

        bw_sum = np.zeros((self._num_p, 1), dtype=np.float32)
        bw_max = np.zeros((self._num_p, 1), dtype=np.float32)
        bw_mean = np.zeros((self._num_p, 1), dtype=np.float32)
        for p in self._p_nodes:
            bws = [float(self.p_net.adj[p][nb].get('bw', 0.0)) for nb in self.p_net.adj[p]]
            if bws:
                bw_sum[p, 0] = sum(bws) / self._bw_sum_bench
                bw_max[p, 0] = max(bws) / self._bw_bench
                bw_mean[p, 0] = (sum(bws) / len(bws)) / self._bw_bench

        avg_dist = self._compute_avg_distance()
        # 10 features: cpu(1), v_size(1), v_placed(1), p_status(2), bw_sum(1), bw_max(1), bw_mean(1), degree(1), avg_dist(1)
        x = np.concatenate([cpu, v_size, v_placed, p_status, bw_sum, bw_max, bw_mean, self._p_deg_norm, avg_dist], axis=-1)

        src_list, dst_list, edge_bw = [], [], []
        for u, v, data in self.p_net.edges(data=True):
            bw_n = float(data.get('bw', 0.0)) / self._bw_bench
            src_list.extend([u, v])
            dst_list.extend([v, u])
            edge_bw.extend([[bw_n], [bw_n]])
        if src_list:
            edge_index = np.array([src_list, dst_list], dtype=np.int64)
            edge_attr = np.array(edge_bw, dtype=np.float32)
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)
            edge_attr = np.zeros((0, 1), dtype=np.float32)
        return {'x': x, 'edge_index': edge_index, 'edge_attr': edge_attr}

    def _get_v_net_obs(self):
        placed_v = set(self.solution['node_slots'].keys())

        cpu = np.array([float(self.v_net.nodes[v].get('cpu', 0.0)) / self._cpu_bench for v in self._v_nodes], dtype=np.float32).reshape(-1, 1)
        v_size = np.full((self._num_v, 1), self._num_v / 10.0, dtype=np.float32)
        v_placed = np.full((self._num_v, 1), len(placed_v) / 10.0, dtype=np.float32)

        # v_node_status: [is_placed, is_neighbor_of_placed]
        v_status = np.zeros((self._num_v, 2), dtype=np.float32)
        for v in placed_v:
            if 0 <= v < self._num_v:
                v_status[v, 0] = 1.0
                for nb in self.v_net.adj[v]:
                    if 0 <= nb < self._num_v and nb not in placed_v:
                        v_status[nb, 1] = 1.0

        bw_max = np.zeros((self._num_v, 1), dtype=np.float32)
        bw_sum = np.zeros((self._num_v, 1), dtype=np.float32)
        bw_mean = np.zeros((self._num_v, 1), dtype=np.float32)
        for v in self._v_nodes:
            bws = [float(self.v_net.adj[v][nb].get('bw', 0.0)) for nb in self.v_net.adj[v]]
            if bws:
                bw_max[v, 0] = max(bws) / self._bw_bench
                bw_sum[v, 0] = sum(bws) / self._bw_sum_bench
                bw_mean[v, 0] = (sum(bws) / len(bws)) / self._bw_bench

        # 8 features: cpu(1), v_size(1), v_placed(1), v_status(2), bw_max(1), bw_sum(1), bw_mean(1)
        x = np.concatenate([cpu, v_size, v_placed, v_status, bw_max, bw_sum, bw_mean], axis=-1)

        src_list, dst_list, edge_bw = [], [], []
        for u, v, data in self.v_net.edges(data=True):
            bw_n = float(data.get('bw', 0.0)) / self._bw_bench
            src_list.extend([u, v])
            dst_list.extend([v, u])
            edge_bw.extend([[bw_n], [bw_n]])
        if src_list:
            edge_index = np.array([src_list, dst_list], dtype=np.int64)
            edge_attr = np.array(edge_bw, dtype=np.float32)
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)
            edge_attr = np.zeros((0, 1), dtype=np.float32)
        return {'x': x, 'edge_index': edge_index, 'edge_attr': edge_attr}

    def get_observation(self):
        p_obs = self._get_p_net_obs()
        v_obs = self._get_v_net_obs()
        mask = self.generate_action_mask().flatten()
        return {
            'p_net_x': p_obs['x'],
            'p_net_edge_index': p_obs['edge_index'],
            'p_net_edge_attr': p_obs['edge_attr'],
            'v_net_x': v_obs['x'],
            'v_net_edge_index': v_obs['edge_index'],
            'v_net_edge_attr': v_obs['edge_attr'],
            'v_net_size': self._num_v,
            'p_net_size': self._num_p,
            'action_mask': mask,
        }

    def compute_reward(self, solution=None):
        """Exact official FlagVNE reward function (instance_env.py lines 90-100)."""
        sol = self.solution if solution is None else solution
        weight = 1.0 / float(self._num_v)
        if sol.get('result', False):
            reward = float(sol.get('v_net_r2c_ratio', 0.0))
        elif sol.get('place_result', False) and sol.get('route_result', False):
            reward = weight
        else:
            reward = -weight
        self.solution['v_net_reward'] = self.solution.get('v_net_reward', 0.0) + reward
        return float(reward)

    def step(self, action):
        """Decode joint action (v_node, p_node) and run transactional place_and_route."""
        self.solution['num_interactions'] += 1
        if self._no_feasible_action:
            return self.fail_no_feasible_action()

        action_int = int(action)
        v_node_id = action_int % self._num_v
        p_node_id = action_int // self._num_v

        if (v_node_id in self.solution['node_slots']) or (not self.reusable and p_node_id in self.selected_p_net_nodes):
            self.solution['place_result'] = False
            solution_info = self.counter.count_solution(self.v_net, self.solution)
            return self._make_step_result(self.compute_reward(self.solution), True, solution_info)

        ok, _ = self.controller.place_and_route(
            self.v_net,
            self.p_net,
            v_node_id,
            p_node_id,
            self.solution,
            shortest_method=self.shortest_method,
            k=self.k_shortest,
            if_allow_constraint_violation=False,
        )
        if not ok:
            self.solution['place_result'] = False
            self.solution['route_result'] = False
            solution_info = self.counter.count_solution(self.v_net, self.solution)
            return self._make_step_result(self.compute_reward(self.solution), True, solution_info)

        self.solution['place_result'] = True
        self.solution['route_result'] = True
        if self.num_placed_v_net_nodes == self._num_v:
            self.solution['result'] = True
            solution_info = self.counter.count_solution(self.v_net, self.solution)
            return self._make_step_result(self.compute_reward(solution_info), True, solution_info)

        solution_info = self.solution.to_dict()
        return self._make_step_result(self.compute_reward(self.solution), False, solution_info)


def obs_as_tensor_for_flag_vne(obs, device):
    """Convert single or batch FlagVNE observations to PyG Batch + padded action mask."""
    if isinstance(obs, dict):
        p_data = get_pyg_data(obs['p_net_x'], obs['p_net_edge_index'], obs['p_net_edge_attr'])
        v_data = get_pyg_data(obs['v_net_x'], obs['v_net_edge_index'], obs['v_net_edge_attr'])
        return {
            'p_net': Batch.from_data_list([p_data]).to(device),
            'v_net': Batch.from_data_list([v_data]).to(device),
            'v_net_size': torch.LongTensor([obs['v_net_size']]).to(device),
            'p_net_size': torch.LongTensor([obs['p_net_size']]).to(device),
            'action_mask': torch.FloatTensor(np.array([obs['action_mask']], dtype=np.float32)).to(device),
        }
    elif isinstance(obs, list):
        p_list, v_list, v_sizes, p_sizes, masks = [], [], [], [], []
        for o in obs:
            p_list.append(get_pyg_data(o['p_net_x'], o['p_net_edge_index'], o['p_net_edge_attr']))
            v_list.append(get_pyg_data(o['v_net_x'], o['v_net_edge_index'], o['v_net_edge_attr']))
            v_sizes.append(o['v_net_size'])
            p_sizes.append(o['p_net_size'])
            masks.append(o['action_mask'])
        max_len = max(len(m) for m in masks)
        padded = np.zeros((len(masks), max_len), dtype=np.float32)
        for i, m in enumerate(masks):
            padded[i, :len(m)] = m
        return {
            'p_net': Batch.from_data_list(p_list).to(device),
            'v_net': Batch.from_data_list(v_list).to(device),
            'v_net_size': torch.LongTensor(v_sizes).to(device),
            'p_net_size': torch.LongTensor(p_sizes).to(device),
            'action_mask': torch.FloatTensor(padded).to(device),
        }
    raise TypeError(f"Unsupported FlagVNE observation type: {type(obs)}")


def build_flag_vne_policy(agent, **kwargs):
    embedding_dim = int(getattr(agent.config.nn, 'embedding_dim', 128))
    dropout_prob = float(getattr(agent.config.nn, 'dropout_prob', 0.0))
    batch_norm = bool(getattr(agent.config.nn, 'batch_norm', False))
    policy = FlagVneActorCritic(
        p_net_feature_dim=10,
        p_net_edge_dim=1,
        v_net_feature_dim=8,
        v_net_edge_dim=1,
        embedding_dim=embedding_dim,
        dropout_prob=dropout_prob,
        batch_norm=batch_norm,
    ).to(agent.device)
    lr = float(getattr(agent.config.training, 'lr', getattr(agent.config.training, 'lr_actor', 1e-3)))
    weight_decay = float(getattr(agent.config.training, 'weight_decay', 1e-5))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)
    return policy, optimizer


@SolverRegistry.register(solver_name='flag_vne_adapted', solver_type='r_learning')
class FlagVneAdaptedSolver(InstanceAgent, PPOSolver):
    """
    FlagVNE-Adapted (IJCAI 2024): Bidirectional Dual-GCN PPO solver adapted for
    Dynamic SAGIN and zero-shot multi-constellation evaluation.
    """

    def __init__(self, controller, recorder, counter, logger, config, **kwargs):
        InstanceAgent.__init__(self, FlagVneInstanceEnv)
        PPOSolver.__init__(
            self, controller, recorder, counter, logger, config,
            build_flag_vne_policy, obs_as_tensor_for_flag_vne, **kwargs
        )
        self.use_bidirectional_action = True

    def solve(self, instance):
        v_net, p_net = instance['v_net'], instance['p_net']
        instance_env = self.InstanceEnv(
            p_net, v_net, self.controller, self.recorder, self.counter, self.logger, self.config
        )
        obs, _ = instance_env.reset()
        done = False
        while not done:
            if instance_env._no_feasible_action:
                obs, _, terminated, truncated, _ = instance_env.step(0)
                done = terminated or truncated
                break
            tensor_obs = self.preprocess_obs(obs, device=self.device)
            action, _ = self.select_action(tensor_obs, sample=False)
            obs, _, terminated, truncated, _ = instance_env.step(action)
            done = terminated or truncated
        return instance_env.solution

    def select_action(self, observation, sample=True):
        v_net_size = int(observation['v_net_size'][0].item())
        p_net_size = int(observation['p_net_size'][0].item())
        # mask: (1, v_net_size, p_net_size) -> permute -> (1, p_net_size, v_net_size)
        mask = observation['action_mask'].reshape(1, v_net_size, p_net_size).permute(0, 2, 1)

        with torch.no_grad():
            encoded = self.policy.encode(observation)

            # 1) High-level action: pick unplaced virtual node v_k
            high_mask = (mask.sum(dim=1) > 0).float()  # (1, v_net_size)
            if high_mask.sum() <= 0:
                return 0, np.array([0.0], dtype=np.float32)
            high_logits = self.policy.forward(observation, actor_high=True, encoded=encoded)
            high_masked = apply_mask_to_logit(high_logits, high_mask)
            high_dist = Categorical(logits=high_masked / self.softmax_temp)
            if sample:
                high_action = high_dist.sample()
            else:
                high_action = high_masked.argmax(dim=-1)
            high_logprob = high_dist.log_prob(high_action)

            # 2) Low-level action: pick physical node p_k conditioned on v_k
            low_mask = mask[0, :, high_action[0]].unsqueeze(0)  # (1, p_net_size)
            low_logits = self.policy.forward(
                observation, actor_low=True, high_level_action=high_action, encoded=encoded
            )
            low_masked = apply_mask_to_logit(low_logits, low_mask)
            low_dist = Categorical(logits=low_masked / self.softmax_temp)
            if sample:
                low_action = low_dist.sample()
            else:
                low_action = low_masked.argmax(dim=-1)
            low_logprob = low_dist.log_prob(low_action)

        action_logprob = high_logprob + low_logprob
        action = int(v_net_size * low_action.item() + high_action.item())
        return action, action_logprob.cpu().detach().numpy()

    def evaluate_actions(self, old_observations, old_actions, return_others=False):
        v_net_sizes = old_observations['v_net_size'].long()
        p_net_size = int(old_observations['p_net_size'][0].item())
        batch_size = v_net_sizes.shape[0]

        high_old = (old_actions % v_net_sizes).long()
        low_old = (old_actions // v_net_sizes).long()

        encoded = self.policy.encode(old_observations)
        v_node_dense = encoded[1]  # (B, max_v_in_batch, D)
        max_v_in_batch = v_node_dense.size(1)

        # Reshape padded action_mask to (B, max_v_padded, p_net_size) then slice to max_v_in_batch
        raw_mask = old_observations['action_mask'].reshape(batch_size, -1, p_net_size)
        raw_mask = raw_mask[:, :max_v_in_batch, :]  # (B, max_v_in_batch, p_net_size)
        mask = raw_mask.permute(0, 2, 1)  # (B, p_net_size, max_v_in_batch)

        high_mask = (mask.sum(dim=1) > 0).float()  # (B, max_v_in_batch)
        # Guard against all-zero mask rows (no-feasible-action terminal steps)
        row_valid = (high_mask.sum(dim=1, keepdim=True) > 0)
        safe_high_mask = torch.where(row_valid, high_mask, torch.ones_like(high_mask))

        high_logits = self.policy.forward(old_observations, actor_high=True, encoded=encoded)
        high_masked = apply_mask_to_logit(high_logits, safe_high_mask)
        high_dist = Categorical(logits=high_masked)
        high_logprobs = high_dist.log_prob(high_old.clamp(max=max_v_in_batch - 1))
        high_entropy = high_dist.entropy()

        low_mask = mask[torch.arange(batch_size, device=mask.device), :, high_old.clamp(max=max_v_in_batch - 1)]
        low_valid = (low_mask.sum(dim=1, keepdim=True) > 0)
        safe_low_mask = torch.where(low_valid, low_mask, torch.ones_like(low_mask))

        low_logits = self.policy.forward(
            old_observations, actor_low=True, high_level_action=high_old.clamp(max=max_v_in_batch - 1), encoded=encoded
        )
        low_masked = apply_mask_to_logit(low_logits, safe_low_mask)
        low_dist = Categorical(logits=low_masked)
        low_logprobs = low_dist.log_prob(low_old.clamp(max=p_net_size - 1))
        low_entropy = low_dist.entropy()

        action_logprobs = high_logprobs + low_logprobs
        dist_entropy = high_entropy + low_entropy
        values = self.policy.forward(old_observations, critic=True, encoded=encoded).squeeze(-1)

        if return_others:
            return values, action_logprobs, dist_entropy, {}
        return values, action_logprobs, dist_entropy
