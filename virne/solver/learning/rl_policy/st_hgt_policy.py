"""Ephemeris-Aware Spatio-Temporal Heterogeneous Graph Transformer (ST-HGT)
Actor-Critic policy for Dynamic SAGIN Virtual Network Embedding.

Core Architectural Contributions:
  1. EphemerisTemporalEncoder (Time2Vec / Fourier continuous-time encoding):
     Encodes LEO satellite Remaining Contact Time (RCT) and latency rate of
     change (delta_ltc) directly into edge attention keys and values.
  2. RelationAwareHGTLayer:
     3-node-type (Ground/Air/Space) x 6-relation-type (G2G/A2G/A2A/ISL/S2A/S2G)
     heterogeneous graph transformer message passing with pre-LayerNorm & FFN.
  3. AnchorDelayGraphTransformer:
     Cross-graph attention (physical <-> virtual) plus Graphormer-style global
     self-attention biased by shortest-delay & bottleneck feasibility to
     already-placed anchor endpoints.
  4. Built-in ablation switches (`use_hetero_rel`, `use_ephemeris`,
     `use_anchor_bias`) for clean scientific evaluation.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import softmax, to_dense_batch

from virne.solver.learning.rl_policy.base_policy import ActorCriticRegistry, BaseActorCritic


class EphemerisTemporalEncoder(nn.Module):
    """Continuous-time Fourier / Time2Vec encoder for (rct, delta_ltc)."""

    def __init__(self, out_dim: int, num_freqs: int = 8):
        super().__init__()
        self.num_freqs = num_freqs
        # Learnable frequencies & phases for 2 scalar temporal signals (rct, delta_ltc)
        self.freq = nn.Parameter(torch.randn(2, num_freqs) * 0.5)
        self.phase = nn.Parameter(torch.zeros(2, num_freqs))
        self.lin = nn.Linear(2 * (1 + 2 * num_freqs), out_dim)

    def forward(self, rct: torch.Tensor, delta_ltc: torch.Tensor) -> torch.Tensor:
        # rct, delta_ltc: [E]
        t = torch.stack([rct, delta_ltc], dim=-1)  # [E, 2]
        proj = t.unsqueeze(-1) * self.freq.unsqueeze(0) + self.phase.unsqueeze(0)  # [E, 2, F]
        feats = torch.cat([t.unsqueeze(-1), torch.sin(proj), torch.cos(proj)], dim=-1)  # [E, 2, 1+2F]
        return F.gelu(self.lin(feats.reshape(t.size(0), -1)))


class RelationAwareHGTLayer(nn.Module):
    """Heterogeneous Graph Transformer layer over 3 SAGIN node types & 6 link types."""

    def __init__(
        self,
        dim: int,
        edge_dim: int,
        num_heads: int = 4,
        num_node_types: int = 3,
        num_edge_types: int = 6,
        dropout: float = 0.0,
        use_hetero_rel: bool = True,
        hetero_mode: str = 'full',
        use_ephemeris: bool = True,
    ):
        super().__init__()
        assert dim % num_heads == 0, f'dim ({dim}) must be divisible by num_heads ({num_heads})'
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_hetero_rel = use_hetero_rel
        self.hetero_mode = 'none' if not use_hetero_rel else str(hetero_mode)
        self.use_ephemeris = use_ephemeris

        # Node/edge-type embeddings with small-variance init + learnable residual gates
        # so heterogeneous type priors never drown out fine-grained resource features early.
        self.node_type_emb = nn.Embedding(num_node_types, dim)
        self.edge_type_emb = nn.Embedding(num_edge_types, dim)
        nn.init.normal_(self.node_type_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.edge_type_emb.weight, mean=0.0, std=0.02)
        self.node_type_gate = nn.Parameter(torch.tensor(0.1))
        self.edge_type_gate = nn.Parameter(torch.tensor(0.1))
        self.rel_att_delta = nn.Parameter(torch.zeros(num_edge_types, num_heads))

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.edge_proj = nn.Linear(edge_dim, dim)
        self.ephemeris_enc = EphemerisTemporalEncoder(dim)

        self.out_proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        node_type: torch.Tensor,
        edge_type: torch.Tensor,
        edge_rct: torch.Tensor,
        edge_delta_ltc: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm1(x)
        if self.hetero_mode == 'full':
            h = h + self.node_type_gate * self.node_type_emb(node_type)

        src, dst = edge_index[0], edge_index[1]
        q = self.q_proj(h[dst]).view(-1, self.num_heads, self.head_dim)
        k = self.k_proj(h[src]).view(-1, self.num_heads, self.head_dim)
        v = self.v_proj(h[src]).view(-1, self.num_heads, self.head_dim)

        e_emb = self.edge_proj(edge_attr)
        if self.hetero_mode in ('full', 'edge_only'):
            e_emb = e_emb + self.edge_type_gate * self.edge_type_emb(edge_type)
        if self.use_ephemeris:
            e_emb = e_emb + self.ephemeris_enc(edge_rct, edge_delta_ltc)
        e_heads = e_emb.view(-1, self.num_heads, self.head_dim)

        # Edge-conditioned multi-head attention score
        att = ((q * (k + e_heads)).sum(dim=-1)) / math.sqrt(self.head_dim)  # [E, H]
        if self.hetero_mode == 'full':
            rel_scale = 1.0 + 0.1 * torch.tanh(self.rel_att_delta[edge_type])
            att = att * rel_scale
        alpha = softmax(att, dst, num_nodes=x.size(0))
        alpha = self.dropout(alpha)

        msg = (v + e_heads) * alpha.unsqueeze(-1)  # [E, H, D_h]
        msg = msg.reshape(-1, self.dim)

        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, msg)
        x = x + self.dropout(self.out_proj(agg))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class VirtualNetEncoder(nn.Module):
    """Lightweight GAT encoder for the incoming virtual network graph."""

    def __init__(self, v_x_dim: int, v_edge_dim: int, dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(v_x_dim, dim)
        self.convs = nn.ModuleList([
            GATConv(dim, dim // 4, heads=4, edge_dim=v_edge_dim, add_self_loops=True)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])

    def forward(self, v_batch):
        x = F.gelu(self.in_proj(v_batch.x))
        for conv, norm in zip(self.convs, self.norms):
            x = norm(x + F.gelu(conv(x, v_batch.edge_index, edge_attr=v_batch.edge_attr)))
        v_dense, v_mask = to_dense_batch(x, v_batch.batch)  # [B, N_v, D], [B, N_v]
        return v_dense, v_mask


class STHGTBackbone(nn.Module):
    """Full ST-HGT backbone: Physical HGT + Virtual GAT + Cross-Graph + Anchor-Biased Transformer."""

    def __init__(
        self,
        p_x_dim: int,
        p_edge_dim: int,
        v_x_dim: int,
        v_edge_dim: int,
        anchor_dim: int = 4,
        embedding_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout_prob: float = 0.0,
        use_hetero_rel: bool = True,
        hetero_mode: str = 'full',
        use_ephemeris: bool = True,
        use_anchor_bias: bool = True,
    ):
        super().__init__()
        self.dim = embedding_dim
        self.num_heads = num_heads
        self.use_anchor_bias = use_anchor_bias

        self.p_in = nn.Linear(p_x_dim, embedding_dim)
        self.p_layers = nn.ModuleList([
            RelationAwareHGTLayer(
                dim=embedding_dim,
                edge_dim=p_edge_dim,
                num_heads=num_heads,
                dropout=dropout_prob,
                use_hetero_rel=use_hetero_rel,
                hetero_mode=hetero_mode,
                use_ephemeris=use_ephemeris,
            )
            for _ in range(num_layers)
        ])
        self.v_encoder = VirtualNetEncoder(v_x_dim, v_edge_dim, dim=embedding_dim, num_layers=2)

        # Anchor shortest-delay & bottleneck structural encoder + Graphormer-style bias
        self.anchor_proj = nn.Sequential(
            nn.Linear(anchor_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.anchor_bias_head = nn.Linear(anchor_dim, num_heads)

        # Cross-graph attention (physical queries attending to virtual graph)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embedding_dim, num_heads=num_heads, dropout=dropout_prob, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(embedding_dim)

        # Global physical self-attention with anchor delay bias
        self.global_q = nn.Linear(embedding_dim, embedding_dim)
        self.global_k = nn.Linear(embedding_dim, embedding_dim)
        self.global_v = nn.Linear(embedding_dim, embedding_dim)
        self.global_out = nn.Linear(embedding_dim, embedding_dim)
        self.global_norm1 = nn.LayerNorm(embedding_dim)
        self.global_norm2 = nn.LayerNorm(embedding_dim)
        self.global_ffn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.GELU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )

    def forward(self, obs: Dict[str, Any]) -> torch.Tensor:
        p_batch = obs['p_net']
        v_batch = obs['v_net']
        curr_v_id = obs['curr_v_node_id'].long()  # [B]
        anchor_feat = obs['anchor_feat']          # [B, N_p, 4]

        # 1. Encode physical SAGIN graph with Relation-Aware Ephemeris HGT
        px = F.gelu(self.p_in(p_batch.x))
        for layer in self.p_layers:
            px = layer(
                px,
                p_batch.edge_index,
                p_batch.edge_attr,
                p_batch.node_type,
                p_batch.edge_type,
                p_batch.edge_rct,
                p_batch.edge_delta_ltc,
            )
        p_dense, _ = to_dense_batch(px, p_batch.batch)  # [B, N_p, D]

        # 2. Encode virtual network graph & extract current virtual node embedding
        v_dense, v_mask = self.v_encoder(v_batch)       # [B, N_v, D]
        idx = curr_v_id.view(-1, 1, 1).expand(-1, 1, self.dim)
        curr_v_emb = v_dense.gather(1, idx)             # [B, 1, D]

        # 3. Cross-graph attention: physical nodes attend to virtual graph
        cross_out, _ = self.cross_attn(
            query=p_dense + curr_v_emb,
            key=v_dense,
            value=v_dense,
            key_padding_mask=~v_mask,
        )
        h = self.cross_norm(p_dense + cross_out + curr_v_emb)

        # 4. Anchor shortest-delay structural embedding & Graphormer-style global self-attention
        if self.use_anchor_bias:
            h = h + self.anchor_proj(anchor_feat)

        B, N, D = h.shape
        H = self.num_heads
        Dh = D // H
        hn = self.global_norm1(h)
        q = self.global_q(hn).view(B, N, H, Dh).transpose(1, 2)  # [B, H, N, Dh]
        k = self.global_k(hn).view(B, N, H, Dh).transpose(1, 2)
        v = self.global_v(hn).view(B, N, H, Dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)  # [B, H, N, N]
        if self.use_anchor_bias:
            # Broadcast per-key anchor feasibility bias into attention logits
            bias_k = self.anchor_bias_head(anchor_feat).permute(0, 2, 1).unsqueeze(2)  # [B, H, 1, N]
            scores = scores + bias_k
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        h = h + self.global_out(out)
        h = h + self.global_ffn(self.global_norm2(h))
        return h  # [B, N_p, D]


class _STHGTActor(nn.Module):
    def __init__(self, backbone: STHGTBackbone, embedding_dim: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1),
        )

    def forward(self, obs: Dict[str, Any]) -> torch.Tensor:
        return self.head(self.backbone(obs)).squeeze(-1)


class _STHGTCritic(nn.Module):
    def __init__(self, backbone: STHGTBackbone, embedding_dim: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1),
        )

    def forward(self, obs: Dict[str, Any]) -> torch.Tensor:
        return self.head(self.backbone(obs).mean(dim=1))


@ActorCriticRegistry.register('st_hgt')
class STHGTActorCritic(BaseActorCritic):
    """Actor-Critic policy using ST-HGT backbone for Dynamic SAGIN VNE."""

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
        use_hetero_rel: bool = True,
        hetero_mode: str = 'full',
        use_ephemeris: bool = True,
        use_anchor_bias: bool = True,
        **kwargs,
    ):
        super().__init__()
        actor_backbone = STHGTBackbone(
            p_net_x_dim, p_net_edge_dim, v_net_x_dim, v_net_edge_dim,
            anchor_dim=anchor_dim, embedding_dim=embedding_dim,
            num_layers=num_layers, num_heads=num_heads, dropout_prob=dropout_prob,
            use_hetero_rel=use_hetero_rel, hetero_mode=hetero_mode, use_ephemeris=use_ephemeris,
            use_anchor_bias=use_anchor_bias,
        )
        critic_backbone = STHGTBackbone(
            p_net_x_dim, p_net_edge_dim, v_net_x_dim, v_net_edge_dim,
            anchor_dim=anchor_dim, embedding_dim=embedding_dim,
            num_layers=num_layers, num_heads=num_heads, dropout_prob=dropout_prob,
            use_hetero_rel=use_hetero_rel, hetero_mode=hetero_mode, use_ephemeris=use_ephemeris,
            use_anchor_bias=use_anchor_bias,
        )
        self.actor = _STHGTActor(actor_backbone, embedding_dim)
        self.critic = _STHGTCritic(critic_backbone, embedding_dim)
