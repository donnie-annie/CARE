"""Non-learning heuristic baselines for dynamic SAGIN VNE:
  1. DC-Greedy (dc_greedy): Demand- and contact-aware greedy solver.
  2. RCT-Greedy (rct_greedy): Ephemeris-aware resource heuristic.
  3. Ground-First (ground_first): Tier-priority heuristic (Ground -> HAPS -> LEO).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from omegaconf import DictConfig

from virne.core import Controller, Counter, Logger, Recorder, Solution
from virne.solver import Solver, SolverRegistry
from virne.solver.learning.reinforcement_learning.st_hgt_solver import STHGTInstanceEnv


class _BaseSAGINStepHeuristic(Solver):
    """Base step-by-step greedy solver sharing STHGTInstanceEnv & action masks with B2."""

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
        self._last_decision_latencies_ms: list[float] = []

    def _score_candidates(self, env: STHGTInstanceEnv, obs: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError

    def solve(self, instance: Dict[str, Any]) -> Solution:
        import time

        v_net, p_net = instance['v_net'], instance['p_net']
        inst_env = STHGTInstanceEnv(
            p_net, v_net, self.controller, self.recorder, self.counter, self.logger, self.config
        )
        obs = inst_env.get_observation()
        done = False
        while not done:
            t0 = time.perf_counter()
            mask = np.asarray(obs['action_mask'], dtype=np.float32)
            valid_ids = np.where(mask > 0.5)[0]
            if len(valid_ids) == 0:
                inst_env.solution['result'] = False
                return inst_env.solution
            scores = self._score_candidates(inst_env, obs)
            masked_scores = np.where(mask > 0.5, scores, -1e18)
            p_node_id = int(np.argmax(masked_scores))
            self._last_decision_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            step_out = inst_env.step(p_node_id)
            obs, done = step_out[0], bool(step_out[2])
        return inst_env.solution


@SolverRegistry.register(solver_name='dc_greedy', solver_type='heuristic')
class DCGreedySolver(_BaseSAGINStepHeuristic):
    """Demand-and-Contact-Aware Greedy (Information-Matched P0 Non-Learning Baseline)."""

    def __init__(self, controller, recorder, counter, logger, config, **kwargs):
        super().__init__(controller, recorder, counter, logger, config, **kwargs)
        dc_cfg = config.get('dc_greedy', {}) if hasattr(config, 'get') else {}
        self.score_mode: str = str(dc_cfg.get('score_mode', 'linear_comb'))
        # Default normalized weights (overridden by validation-tuned weights via config)
        self.w_c: float = float(dc_cfg.get('w_c', 0.20))
        self.w_b: float = float(dc_cfg.get('w_b', 0.15))
        self.w_a: float = float(dc_cfg.get('w_a', 0.35))
        self.w_r: float = float(dc_cfg.get('w_r', 0.15))
        self.w_d: float = float(dc_cfg.get('w_d', 0.15))

    def _score_candidates(self, env: STHGTInstanceEnv, obs: Dict[str, Any]) -> np.ndarray:
        p_x = obs['p_net_x']             # [N_p, 9]: cpu/120, max_cpu/120, cpu_ratio, placed, deg, sum_bw/1000, mean_ltc/50, mean_rct, min_rct
        p_types = obs['p_net_node_type']  # [N_p]: 0=G, 1=A, 2=S
        anchor = obs['anchor_feat']       # [N_p, 4]: worst_margin, avg_delay/100, avg_hops/10, feas_frac

        num_p = p_x.shape[0]
        # Compute mean positive latency drift per node from edge features
        e_idx = obs['p_net_edge_index']
        e_dltc = obs['p_net_edge_delta_ltc']
        pos_dltc_sum = np.zeros(num_p, dtype=np.float32)
        deg_cnt = np.zeros(num_p, dtype=np.float32)
        if e_idx.shape[1] > 0:
            np.add.at(pos_dltc_sum, e_idx[0], np.maximum(e_dltc, 0.0))
            np.add.at(deg_cnt, e_idx[0], 1.0)
        mean_pos_dltc = pos_dltc_sum / np.maximum(deg_cnt, 1.0)

        c_cap = p_x[:, 0]                                   # normalized remaining CPU
        b_cap = p_x[:, 5]                                   # normalized incident BW
        mean_rct = p_x[:, 7]
        min_rct = p_x[:, 8]
        layer_w = np.where(p_types == 2, 0.25, np.where(p_types == 1, 0.10, 0.0)).astype(np.float32)

        worst_margin = np.clip(anchor[:, 0], -1.0, 1.0)
        avg_delay = anchor[:, 1]                            # delay / 100
        avg_hops = anchor[:, 2]                             # hops / 10
        feas_frac = anchor[:, 3]

        if self.score_mode == 'cost_exposure':
            # S_alt(p) = -w_c*ResourceCost - w_b*LatencyCost - w_a*ExposureRisk + w_r*ResidualCapacity + w_d*Feasibility
            res_cost = avg_hops
            lat_cost = avg_delay + 0.25 * mean_pos_dltc
            exp_risk = (1.0 - min_rct) * (0.5 + layer_w) + 0.5 * (1.0 - mean_rct)
            res_cap = 0.5 * c_cap + 0.5 * b_cap
            return (
                -self.w_c * res_cost
                - self.w_b * lat_cost
                - self.w_a * exp_risk
                + self.w_r * res_cap
                + self.w_d * (feas_frac + 0.5 * worst_margin)
            )

        # Default 'linear_comb': S(p) = w_c*C + w_b*B + w_a*A + w_r*R - w_d*D
        a_score = feas_frac + 0.5 * worst_margin - 0.35 * avg_hops
        r_score = 0.5 * mean_rct + 0.5 * min_rct
        d_cost = avg_delay + 0.25 * mean_pos_dltc + layer_w * (1.0 - min_rct)
        return (
            self.w_c * c_cap
            + self.w_b * b_cap
            + self.w_a * a_score
            + self.w_r * r_score
            - self.w_d * d_cost
        )


@SolverRegistry.register(solver_name='rct_greedy', solver_type='heuristic')
class RCTGreedySolver(_BaseSAGINStepHeuristic):
    """Simple Ephemeris-Aware Resource Heuristic (P1, NO Demand-Conditioned Anchor)."""

    def _score_candidates(self, env: STHGTInstanceEnv, obs: Dict[str, Any]) -> np.ndarray:
        p_x = obs['p_net_x']
        res_score = p_x[:, 0] * (0.5 + p_x[:, 5])           # CPU * incident BW capacity
        rct_score = 0.5 * p_x[:, 7] + 0.5 * p_x[:, 8]       # mean & min incident RCT
        ltc_pen = p_x[:, 6]                                 # mean incident latency / 50
        return 0.45 * res_score + 0.45 * rct_score - 0.10 * ltc_pen


@SolverRegistry.register(solver_name='ground_first', solver_type='heuristic')
class GroundFirstSolver(_BaseSAGINStepHeuristic):
    """Tier-priority heuristic: Ground (0) > HAPS (1) > LEO (2)."""

    def _score_candidates(self, env: STHGTInstanceEnv, obs: Dict[str, Any]) -> np.ndarray:
        p_x = obs['p_net_x']
        p_types = obs['p_net_node_type']
        tier_bonus = np.where(p_types == 0, 100.0, np.where(p_types == 1, 50.0, 0.0)).astype(np.float32)
        res_score = p_x[:, 0] * (0.5 + p_x[:, 5])
        return tier_bonus + res_score
