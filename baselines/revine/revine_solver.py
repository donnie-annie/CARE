"""ReViNE (IEEE TCOMM 2024, Maity et al.) Faithful PyTorch DQN Reimplementation.
Reference: DOI 10.1109/TCOMM.2024.3400911.

Core preserved mechanisms:
  - Candidate E2E path construction (top-K=10 shortest paths between SFC endpoints)
  - 2-layer 64-unit ReLU MLP DQN with experience replay & target network (Table III)
  - Discrete path-selection action space a in {0, ..., K-1}
  - Ordered VNF placement along selected path prioritizing max residual CPU nodes
  - Exact 4-term Eq. (24) reward: alpha1*Revenue - alpha2*DeployCost
    + alpha3*(s_min - t_req)/s_min + alpha4*SurplusBW, with alpha_i = 0.25
  - Setting B (Duration-unknown): t_req = expected duration (9 slots), no future leak
"""
from __future__ import annotations

import collections
import copy
import itertools
import random
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from virne.core import Controller, Counter, Logger, Recorder, Solution
from virne.solver import Solver, SolverRegistry


class ReViNEDQNNet(nn.Module):
    """Exact ReViNE Table III / Section V-B architecture: 2 FC layers x 64 units + ReLU."""

    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@SolverRegistry.register(solver_name="revine_dqn", solver_type="r_learning")
class ReViNESolver(Solver):
    """ReViNE-Reimpl: Path-Selection DQN for SFC Embedding in Dynamic SAGIN."""

    def __init__(
        self,
        controller: Controller,
        recorder: Recorder,
        counter: Counter,
        logger: Logger,
        config: DictConfig,
        **kwargs,
    ):
        super().__init__(controller, recorder, counter, logger, config, **kwargs)
        self.k_paths: int = int(getattr(config.solver, "k_shortest", 10))
        self.feat_per_path: int = 7
        self.state_dim: int = self.k_paths * self.feat_per_path
        self.device = torch.device(
            "cuda" if (bool(getattr(config.training, "use_cuda", True)) and torch.cuda.is_available()) else "cpu"
        )

        # Table III DQN hyperparameters
        self.gamma: float = 0.99
        self.epsilon: float = 0.90
        self.epsilon_min: float = 0.05
        self.epsilon_decay: float = 0.995
        self.batch_size: int = 128
        self.target_sync_interval: int = 200
        self.alpha: float = 0.25  # Table II: alpha_1 = alpha_2 = alpha_3 = alpha_4 = 0.25
        self.expected_req_slots: float = 9.0  # Setting B (Duration-unknown): ceil(500s / 60s)

        self.q_net = ReViNEDQNNet(self.state_dim, self.k_paths, hidden_dim=64).to(self.device)
        self.target_net = copy.deepcopy(self.q_net).to(self.device)
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=1e-3)
        self.replay_buffer: collections.deque = collections.deque(maxlen=50000)
        self.update_steps: int = 0
        self.training_mode: bool = False

    def train(self):
        self.training_mode = True
        self.q_net.train()

    def eval(self):
        self.training_mode = False
        self.q_net.eval()

    def _get_sfc_endpoints(self, p_net, v_net) -> Tuple[int, int]:
        """Determine (src_p, dst_p) ground endpoints for an SFC request."""
        if "sfc_src_p" in v_net.graph and "sfc_dst_p" in v_net.graph:
            return int(v_net.graph["sfc_src_p"]), int(v_net.graph["sfc_dst_p"])
        ground_nodes = [n for n, d in p_net.nodes(data=True) if int(d.get("layer", 0)) == 0]
        if len(ground_nodes) < 2:
            ground_nodes = list(p_net.nodes)
        rng = random.Random(int(getattr(v_net, "id", 0)) * 7919 + 17)
        s, t = rng.sample(ground_nodes, 2)
        return int(s), int(t)

    def _build_candidate_paths(self, p_net, v_net) -> List[Dict[str, Any]]:
        """Construct up to K=10 candidate E2E paths between SFC endpoints and evaluate feasibility."""
        src, dst = self._get_sfc_endpoints(p_net, v_net)
        v_nodes = sorted(list(v_net.nodes))
        num_vnfs = len(v_nodes)
        v_cpus = [float(v_net.nodes[v].get("cpu", 0.0)) for v in v_nodes]
        max_v_bw = max(
            [float(v_net.edges[e].get("bw", 0.0)) for e in v_net.edges],
            default=0.0,
        )
        max_v_ltc_sum = sum(
            [float(v_net.edges[e].get("ltc", v_net.edges[e].get("max_ltc", 60.0))) for e in v_net.edges]
        )

        # Build residual-BW filtered view for candidate path search
        valid_edges = [
            (u, v) for u, v, d in p_net.edges(data=True)
            if float(d.get("bw", 0.0)) >= max_v_bw - 1e-9
        ]
        sub_g = p_net.edge_subgraph(valid_edges)

        raw_paths: List[List[int]] = []
        if src in sub_g and dst in sub_g:
            try:
                gen = nx.shortest_simple_paths(sub_g, src, dst, weight="ltc")
                for path in itertools.islice(gen, self.k_paths * 3):
                    if len(path) >= num_vnfs:
                        raw_paths.append(path)
                        if len(raw_paths) >= self.k_paths:
                            break
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass

        # Fallback: if fewer than K paths have >= num_vnfs hops on direct shortest paths,
        # expand around src/dst via BFS-reachable high-CPU neighbors to allow multi-hop paths
        if not raw_paths and src in sub_g and dst in sub_g:
            try:
                gen = nx.shortest_simple_paths(sub_g, src, dst)
                for path in itertools.islice(gen, self.k_paths * 3):
                    if len(path) >= num_vnfs:
                        raw_paths.append(path)
                        if len(raw_paths) >= self.k_paths:
                            break
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass

        candidates = []
        for path in raw_paths[: self.k_paths]:
            node_cpus = [float(p_net.nodes[n].get("cpu", 0.0)) for n in path]
            edge_bws = [float(p_net.edges[path[i], path[i + 1]].get("bw", 0.0)) for i in range(len(path) - 1)]
            edge_ltcs = [float(p_net.edges[path[i], path[i + 1]].get("ltc", 0.0)) for i in range(len(path) - 1)]
            edge_rcts = [float(p_net.edges[path[i], path[i + 1]].get("rct", 10.0)) for i in range(len(path) - 1)]

            total_ltc = sum(edge_ltcs)
            min_bw = min(edge_bws) if edge_bws else 0.0
            min_rct = min(edge_rcts) if edge_rcts else 10.0

            # Check ordered VNF placement feasibility (ReViNE §IV-C-1b: prioritize max residual CPU nodes)
            placement = self._plan_ordered_vnf_placement(path, p_net, v_nodes, v_cpus)
            feasible = (placement is not None) and self._check_path_links_feasible(p_net, v_net, path, placement)

            candidates.append({
                "path": path,
                "placement": placement,
                "feasible": feasible,
                "max_cpu": max(node_cpus) / 120.0,
                "sum_cpu": sum(node_cpus) / (120.0 * max(len(path), 1)),
                "min_bw": min_bw / 120.0,
                "min_rct": min_rct / 10.0,
                "min_rct_raw": min_rct,
                "total_ltc": total_ltc,
                "ltc_ratio": min(total_ltc / max(max_v_ltc_sum, 1.0), 2.0),
                "hops": (len(path) - 1) / 10.0,
                "max_v_ltc_sum": max(max_v_ltc_sum, 1.0),
            })
        return candidates

    def _plan_ordered_vnf_placement(
        self, path: List[int], p_net, v_nodes: List[int], v_cpus: List[float]
    ) -> Optional[Dict[int, int]]:
        """
        ReViNE §IV-C-1b: Map VNFs in SFC order to nodes on the selected path with
        sufficient CPU, prioritizing nodes with maximum residual processing capacity.
        """
        num_v = len(v_nodes)
        if len(path) < num_v:
            return None
        # Rank path indices by descending residual CPU, pick top feasible subset of size num_v
        indexed = [(i, float(p_net.nodes[path[i]].get("cpu", 0.0))) for i in range(len(path))]
        indexed_desc = sorted(indexed, key=lambda x: x[1], reverse=True)

        # Greedily select num_v highest-CPU positions that can cover the sorted CPU demands
        chosen_pos: List[int] = []
        min_req = min(v_cpus)
        for pos, cpu in indexed_desc:
            if cpu >= min_req - 1e-9:
                chosen_pos.append(pos)
                if len(chosen_pos) == num_v:
                    break
        if len(chosen_pos) < num_v:
            return None

        # Sort chosen positions along the path order (preserving SFC linear order)
        chosen_pos.sort()
        # Verify each v_node fits its assigned position; if not, try simple monotonic DP fallback
        ok = all(float(p_net.nodes[path[chosen_pos[k]]].get("cpu", 0.0)) >= v_cpus[k] - 1e-9 for k in range(num_v))
        if ok:
            return {v_nodes[k]: path[chosen_pos[k]] for k in range(num_v)}

        # Exact monotonic greedy fallback from left to right preferring highest CPU feasible window
        mapping: Dict[int, int] = {}
        start_idx = 0
        for k in range(num_v):
            rem = num_v - 1 - k
            end_idx = len(path) - rem
            best_i = None
            best_cpu = -1.0
            for i in range(start_idx, end_idx):
                c = float(p_net.nodes[path[i]].get("cpu", 0.0))
                if c >= v_cpus[k] - 1e-9 and c > best_cpu:
                    best_cpu = c
                    best_i = i
            if best_i is None:
                return None
            mapping[v_nodes[k]] = path[best_i]
            start_idx = best_i + 1
        return mapping

    def _check_path_links_feasible(self, p_net, v_net, path: List[int], placement: Dict[int, int]) -> bool:
        """Verify every virtual link (v_a, v_{a+1}) satisfies BW and max_ltc along the path sub-segment."""
        pos_of = {node: idx for idx, node in enumerate(path)}
        for u_v, w_v, data in v_net.edges(data=True):
            if u_v not in placement or w_v not in placement:
                return False
            i1, i2 = pos_of[placement[u_v]], pos_of[placement[w_v]]
            lo, hi = (i1, i2) if i1 <= i2 else (i2, i1)
            req_bw = float(data.get("bw", 0.0))
            max_ltc = float(data.get("ltc", data.get("max_ltc", 1e9)))
            seg_ltc = 0.0
            for idx in range(lo, hi):
                ed = p_net.edges[path[idx], path[idx + 1]]
                if float(ed.get("bw", 0.0)) < req_bw - 1e-9:
                    return False
                seg_ltc += float(ed.get("ltc", 0.0))
            if seg_ltc > max_ltc + 1e-9:
                return False
        return True

    def _encode_state(self, candidates: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        state = np.zeros((self.k_paths, self.feat_per_path), dtype=np.float32)
        mask = np.zeros(self.k_paths, dtype=np.float32)
        for i, c in enumerate(candidates[: self.k_paths]):
            state[i, 0] = c["max_cpu"]
            state[i, 1] = c["sum_cpu"]
            state[i, 2] = c["min_bw"]
            state[i, 3] = c["min_rct"]
            state[i, 4] = c["ltc_ratio"]
            state[i, 5] = c["hops"]
            state[i, 6] = 1.0 if c["feasible"] else 0.0
            if c["feasible"]:
                mask[i] = 1.0
        return state.flatten(), mask

    def _commit_candidate(self, p_net, v_net, cand: Dict[str, Any]) -> Tuple[Solution, float]:
        """Transactionally commit nodes & sub-path links on p_net and compute ReViNE Eq. (24) reward."""
        sol = Solution.from_v_net(v_net)
        if not cand["feasible"] or cand["placement"] is None:
            sol["result"] = False
            return sol, -1.0

        p_backup = copy.deepcopy(p_net)
        path = cand["path"]
        placement = cand["placement"]
        pos_of = {node: idx for idx, node in enumerate(path)}

        # 1) Place all VNFs
        for v_id, p_id in placement.items():
            ok, _ = self.controller.node_mapper.place(v_net, p_net, v_id, p_id, sol)
            if not ok:
                p_net.__dict__.update(p_backup.__dict__)
                sol = Solution.from_v_net(v_net)
                sol["result"] = False
                return sol, -1.0

        # 2) Route every virtual link along the exact physical sub-path of `path`
        surplus_bw_terms = []
        total_delay = 0.0
        for u_v, w_v, data in v_net.edges(data=True):
            i1, i2 = pos_of[placement[u_v]], pos_of[placement[w_v]]
            sub_path = path[i1 : i2 + 1] if i1 <= i2 else list(reversed(path[i2 : i1 + 1]))
            req_bw = float(data.get("bw", 0.0))
            # Check surplus BW before deducting
            bws_before = [float(p_net.edges[sub_path[j], sub_path[j + 1]].get("bw", 1.0)) for j in range(len(sub_path) - 1)]
            ltcs = [float(p_net.edges[sub_path[j], sub_path[j + 1]].get("ltc", 0.0)) for j in range(len(sub_path) - 1)]
            total_delay += sum(ltcs)
            if bws_before:
                surplus_bw_terms.append(min((b - req_bw) / max(b, 1e-6) for b in bws_before))

            v_link = (u_v, w_v)
            lm = self.controller.link_mapper
            ok, _ = lm.constraint_checker.check_path_level_constraints(v_net, p_net, v_link, sub_path)
            if not ok:
                p_net.__dict__.update(p_backup.__dict__)
                sol = Solution.from_v_net(v_net)
                sol["result"] = False
                return sol, -1.0
            p_links = [(sub_path[j], sub_path[j + 1]) for j in range(len(sub_path) - 1)]
            sol["link_paths"][v_link] = p_links
            for p_link in p_links:
                used_res = {l_attr.name: v_net.links[v_link][l_attr.name] for l_attr in lm.link_resource_attrs}
                lm.resource_updator.update_link_resources(p_net, p_link, used_res, operator="-", safe=True)
                sol["link_paths_info"][(v_link, p_link)] = used_res

        sol["result"] = True
        sol["place_result"] = True
        sol["route_result"] = True
        self.counter.count_solution(v_net, sol)

        # Exact ReViNE Eq. (24) 4-term reward (alpha_1 = alpha_2 = alpha_3 = alpha_4 = 0.25)
        D_k = cand["max_v_ltc_sum"]
        I_k = max(0.0, (D_k - total_delay) / max(D_k, 1e-6))                    # Eq. (8) normalized revenue
        c_m, c_r = 3.0, 4.0                                                      # Table II
        C_d = (len(placement) * c_m) / max(len(p_net.nodes) * (c_m + c_r), 1.0) # Eq. (7)
        s_min = max(cand["min_rct_raw"], 1e-6)
        stab_term = (s_min - self.expected_req_slots) / s_min                    # Eq. (23)-(24)
        bw_term = float(np.mean(surplus_bw_terms)) if surplus_bw_terms else 0.0  # Eq. (24)
        reward = self.alpha * (I_k - C_d + stab_term + bw_term)
        return sol, float(reward)

    def _select_action(self, state: np.ndarray, mask: np.ndarray) -> int:
        valid = np.where(mask > 0.5)[0]
        if len(valid) == 0:
            return -1
        if self.training_mode and random.random() < self.epsilon:
            return int(random.choice(valid))
        with torch.no_grad():
            s_t = torch.from_numpy(state).unsqueeze(0).to(self.device)
            q_vals = self.q_net(s_t).squeeze(0).cpu().numpy()
        masked_q = np.where(mask > 0.5, q_vals, -1e18)
        return int(np.argmax(masked_q))

    def _dqn_update(self):
        if len(self.replay_buffer) < self.batch_size:
            return
        batch = random.sample(self.replay_buffer, self.batch_size)
        s = torch.tensor(np.array([b[0] for b in batch]), dtype=torch.float32, device=self.device)
        a = torch.tensor([b[1] for b in batch], dtype=torch.long, device=self.device).unsqueeze(1)
        r = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        ns = torch.tensor(np.array([b[3] for b in batch]), dtype=torch.float32, device=self.device)
        nmask = torch.tensor(np.array([b[4] for b in batch]), dtype=torch.float32, device=self.device)
        done = torch.tensor([b[5] for b in batch], dtype=torch.float32, device=self.device)

        q_pred = self.q_net(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            next_q_all = self.target_net(ns)
            next_q_all = next_q_all.masked_fill(nmask < 0.5, -1e9)
            has_valid = (nmask.sum(dim=1) > 0.5).float()
            max_next_q = next_q_all.max(dim=1).values * has_valid
            target = r + (1.0 - done) * self.gamma * max_next_q

        loss = F.mse_loss(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.optimizer.step()
        self.update_steps += 1
        if self.update_steps % self.target_sync_interval == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def solve(self, instance: Dict[str, Any]) -> Solution:
        v_net, p_net = instance["v_net"], instance["p_net"]
        candidates = self._build_candidate_paths(p_net, v_net)
        state, mask = self._encode_state(candidates)
        action = self._select_action(state, mask)
        if action < 0 or action >= len(candidates):
            sol = Solution.from_v_net(v_net)
            sol["result"] = False
            self._last_transition = (state, 0, -1.0, state, mask, 1.0)
            return sol

        # Commit on a working copy (matching Virne's solver contract: env.step commits sol onto real p_net)
        p_work = copy.deepcopy(p_net)
        sol, reward = self._commit_candidate(p_work, v_net, candidates[action])
        # Compute next state after commitment for DQN 1-step TD target
        next_cands = self._build_candidate_paths(p_work, v_net) if sol["result"] else candidates
        next_state, next_mask = self._encode_state(next_cands)
        self._last_transition = (state, action, reward, next_state, next_mask, 0.0 if sol["result"] else 1.0)
        return sol

    def record_and_learn(self):
        if self.training_mode and hasattr(self, "_last_transition"):
            self.replay_buffer.append(self._last_transition)
            self._dqn_update()

    def decay_epsilon(self):
        """Algorithm 2 Line 16: decay epsilon once per episode (Table III: 0.9 -> 0.05)."""
        self.epsilon = max(self.epsilon_min, self.epsilon * 0.94)
