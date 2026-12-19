"""Edge-conditioned DualGAT Actor-Critic policy for CARE.

Receives the EXACT same information as ST-HGT-Lite (9D physical node features +
4D Anchor shortest-delay/hop/feasibility features + 3D edge features + 2D Ephemeris
(rct, delta_ltc) + 6D one-hot Edge-Type + 6D virtual node + 2D virtual edge features),
but uses a standard homogeneous DualGAT message-passing backbone (GATConv over physical
and virtual graphs + simple additive/concat fusion) WITHOUT Time2Vec Fourier encoding,
WITHOUT gated relation-aware HGT layers, and WITHOUT Graphormer global self-attention.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import to_dense_batch

from virne.solver.learning.rl_policy.base_policy import ActorCriticRegistry, BaseActorCritic
from virne.solver.learning.rl_policy.st_hgt_policy import VirtualNetEncoder


class DualGATEnhancedBackbone(nn.Module):
    """Standard DualGAT backbone fed with identical Anchor, Ephemeris, and Edge-Type features."""

    def __init__(
        self,
        p_x_dim: int,
        p_edge_dim: int,
        v_x_dim: int,
        v_edge_dim: int,
        anchor_dim: int = 4,
        num_edge_types: int = 6,
        embedding_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout_prob: float = 0.0,
    ):
        super().__init__()
        self.dim = embedding_dim
        self.num_edge_types = num_edge_types
        total_p_x_dim = p_x_dim + anchor_dim           # 9 + 4 = 13
        total_p_e_dim = p_edge_dim + 2 + num_edge_types  # 3 + (rct, dltc) + 6 one-hot = 11

        self.p_in = nn.Linear(total_p_x_dim, embedding_dim)
        self.p_convs = nn.ModuleList([
            GATConv(
                embedding_dim,
                embedding_dim // num_heads,
                heads=num_heads,
                edge_dim=total_p_e_dim,
                dropout=dropout_prob,
                add_self_loops=True,
            )
            for _ in range(num_layers)
        ])
        self.p_norms = nn.ModuleList([nn.LayerNorm(embedding_dim) for _ in range(num_layers)])
        self.v_encoder = VirtualNetEncoder(v_x_dim, v_edge_dim, dim=embedding_dim, num_layers=2)
        self.fuse = nn.Sequential(
            nn.Linear(embedding_dim * 3, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, obs: Dict[str, Any]) -> torch.Tensor:
        p_batch = obs['p_net']
        v_batch = obs['v_net']
        curr_v_id = obs['curr_v_node_id'].long()  # [B]
        anchor_feat = obs['anchor_feat']          # [B, N_p, 4]

        # Flatten anchor_feat [B, N_p, 4] -> [total_p_nodes, 4] matching p_batch.x
        _, p_mask = to_dense_batch(p_batch.x, p_batch.batch)
        anchor_flat = anchor_feat[p_mask]
        p_x_full = torch.cat([p_batch.x, anchor_flat], dim=-1)

        # Concatenate raw edge_attr + (rct, delta_ltc) + 6-D one-hot edge_type
        e_type_oh = F.one_hot(
            p_batch.edge_type.clamp(0, self.num_edge_types - 1),
            num_classes=self.num_edge_types,
        ).float()
        p_e_full = torch.cat(
            [
                p_batch.edge_attr,
                p_batch.edge_rct.unsqueeze(-1),
                p_batch.edge_delta_ltc.unsqueeze(-1),
                e_type_oh,
            ],
            dim=-1,
        )

        # Standard 3-layer GAT message passing on physical graph
        px = F.gelu(self.p_in(p_x_full))
        for conv, norm in zip(self.p_convs, self.p_norms):
            px = norm(px + F.gelu(conv(px, p_batch.edge_index, edge_attr=p_e_full)))
        p_dense, _ = to_dense_batch(px, p_batch.batch)  # [B, N_p, D]

        # Standard 2-layer GAT on virtual graph + DualGAT-style readout fusion
        v_dense, v_mask = self.v_encoder(v_batch)       # [B, N_v, D]
        idx = curr_v_id.view(-1, 1, 1).expand(-1, 1, self.dim)
        curr_v_emb = v_dense.gather(1, idx).expand_as(p_dense)
        v_mask_f = v_mask.unsqueeze(-1).float()
        v_pool = ((v_dense * v_mask_f).sum(dim=1, keepdim=True) / v_mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)).expand_as(p_dense)

        return self.fuse(torch.cat([p_dense, curr_v_emb, v_pool], dim=-1))


class _DualGATEnhancedActor(nn.Module):
    def __init__(self, backbone: DualGATEnhancedBackbone, embedding_dim: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1),
        )

    def forward(self, obs: Dict[str, Any]) -> torch.Tensor:
        return self.head(self.backbone(obs)).squeeze(-1)


class _DualGATEnhancedCritic(nn.Module):
    def __init__(self, backbone: DualGATEnhancedBackbone, embedding_dim: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1),
        )

    def forward(self, obs: Dict[str, Any]) -> torch.Tensor:
        return self.head(self.backbone(obs).mean(dim=1))


@ActorCriticRegistry.register('dual_gat_enhanced')
class DualGATEnhancedActorCritic(BaseActorCritic):
    """DualGAT-Enhanced Actor-Critic receiving identical Anchor/Ephemeris/Edge-Type features."""

    def __init__(
        self,
        p_net_num_nodes: int,
        p_net_x_dim: int,
        p_net_edge_dim: int,
        v_net_x_dim: int,
        v_net_edge_dim: int,
        anchor_dim: int = 4,
        embedding_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout_prob: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        actor_bb = DualGATEnhancedBackbone(
            p_net_x_dim, p_net_edge_dim, v_net_x_dim, v_net_edge_dim,
            anchor_dim=anchor_dim, embedding_dim=embedding_dim,
            num_layers=num_layers, num_heads=num_heads, dropout_prob=dropout_prob,
        )
        critic_bb = DualGATEnhancedBackbone(
            p_net_x_dim, p_net_edge_dim, v_net_x_dim, v_net_edge_dim,
            anchor_dim=anchor_dim, embedding_dim=embedding_dim,
            num_layers=num_layers, num_heads=num_heads, dropout_prob=dropout_prob,
        )
        self.actor = _DualGATEnhancedActor(actor_bb, embedding_dim)
        self.critic = _DualGATEnhancedCritic(critic_bb, embedding_dim)
