"""CARE PPO solver combining connectivity-aware graph features, demand-aware path
features, and connectivity risk penalty with an edge-conditioned DualGAT backbone."""

from __future__ import annotations

from typing import Any

from virne.solver import SolverRegistry
from virne.solver.learning.rl_core.instance_agent import InstanceAgent
from virne.solver.learning.rl_core.policy_builder import OptimizerBuilder
from virne.solver.learning.rl_core.rl_solver import PPOSolver
from virne.solver.learning.rl_policy.dual_gat_enhanced_policy import DualGATEnhancedActorCritic
from virne.solver.learning.reinforcement_learning.st_hgt_solver import (
    ANCHOR_FEAT_DIM,
    P_EDGE_FEAT_DIM,
    P_NODE_FEAT_DIM,
    V_EDGE_FEAT_DIM,
    V_NODE_FEAT_DIM,
    STHGTInstanceEnv,
    obs_as_tensor_for_st_hgt,
)


def build_dual_gat_enhanced_policy(agent: Any):
    cfg = agent.config
    st_cfg = cfg.get('st_hgt', {})
    policy = DualGATEnhancedActorCritic(
        p_net_num_nodes=cfg.simulation.p_net_setting_num_nodes,
        p_net_x_dim=P_NODE_FEAT_DIM,
        p_net_edge_dim=P_EDGE_FEAT_DIM,
        v_net_x_dim=V_NODE_FEAT_DIM,
        v_net_edge_dim=V_EDGE_FEAT_DIM,
        anchor_dim=ANCHOR_FEAT_DIM,
        embedding_dim=int(cfg.nn.embedding_dim),
        num_layers=int(cfg.nn.num_gnn_layers),
        num_heads=int(st_cfg.get('num_heads', 4)),
        dropout_prob=float(cfg.nn.dropout_prob),
    ).to(agent.device)
    optimizer = OptimizerBuilder.build_optimizer(cfg, policy)
    return policy, optimizer


@SolverRegistry.register(solver_name='ppo_dual_gat_enhanced', solver_type='r_learning')
class DualGATEnhancedPpoSolver(InstanceAgent, PPOSolver):
    """DualGAT-Enhanced PPO solver for controlled architecture attribution (B2)."""

    def __init__(self, controller, recorder, counter, logger, config, **kwargs):
        InstanceAgent.__init__(self, STHGTInstanceEnv)
        PPOSolver.__init__(
            self,
            controller,
            recorder,
            counter,
            logger,
            config,
            build_dual_gat_enhanced_policy,
            obs_as_tensor_for_st_hgt,
            **kwargs,
        )
