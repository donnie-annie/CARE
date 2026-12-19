# ==============================================================================
# FlagVNE-Adapted Policy (IJCAI 2024: GeminiLight/flag-vne)
# Adapted for zero-shot multi-constellation transfer in Dynamic SAGIN:
#   - Preserves official Dual-GCN NetEncoder with init_lin residual + mean pooling
#   - Preserves official bidirectional Actor (high_policy for v_node, low_policy for p_node)
#   - Replaces fixed-size Critic.value_head(Linear(p_net_num_nodes, ...)) with
#     masked mean-pooling across physical nodes so the same policy evaluates
#     zero-shot on Iridium-114, OneWeb-176, and Starlink-264.
# ==============================================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch

from virne.solver.learning.neural_network import GCNConvNet, GraphPooling


class FlagVneNetEncoder(nn.Module):
    """Exact official FlagVNE Dual-GCN node/graph encoder."""

    def __init__(self, net_feature_dim: int, net_edge_dim: int, embedding_dim: int = 128,
                 dropout_prob: float = 0.0, batch_norm: bool = False):
        super().__init__()
        self.init_lin = nn.Linear(net_feature_dim, embedding_dim)
        self.net_gnn = GCNConvNet(
            embedding_dim,
            embedding_dim,
            num_layers=2,
            embedding_dim=embedding_dim,
            dropout_prob=dropout_prob if dropout_prob > 0.0 else 1.0,
            batch_norm=batch_norm,
        )
        self.net_mean_pooling = GraphPooling('mean')

    def forward(self, net_batch):
        node_init_embeddings = self.init_lin(net_batch.x)
        net_batch = net_batch.clone()
        net_batch.x = node_init_embeddings
        node_embeddings = self.net_gnn(net_batch)
        graph_embedding = self.net_mean_pooling(node_embeddings, net_batch.batch)
        node_dense_embeddings, net_mask = to_dense_batch(node_embeddings, net_batch.batch)
        node_init_dense_embeddings, _ = to_dense_batch(node_init_embeddings, net_batch.batch)
        node_dense_with_graph = node_dense_embeddings + graph_embedding.unsqueeze(1) + node_init_dense_embeddings
        return node_embeddings, graph_embedding, node_dense_with_graph, net_mask


class FlagVneBaseModel(nn.Module):
    """Dual-GCN encoder for virtual and physical networks (official FlagVNE BaseModel)."""

    def __init__(self, p_net_feature_dim: int, p_net_edge_dim: int,
                 v_net_feature_dim: int, v_net_edge_dim: int,
                 embedding_dim: int = 128, dropout_prob: float = 0.0, batch_norm: bool = False):
        super().__init__()
        self.v_net_encoder = FlagVneNetEncoder(
            v_net_feature_dim, v_net_edge_dim,
            embedding_dim=embedding_dim, dropout_prob=dropout_prob, batch_norm=batch_norm
        )
        self.p_net_encoder = FlagVneNetEncoder(
            p_net_feature_dim, p_net_edge_dim,
            embedding_dim=embedding_dim, dropout_prob=dropout_prob, batch_norm=batch_norm
        )
        self._init_parameters()

    def _init_parameters(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 1:
                stdv = 1.0 / math.sqrt(param.size(-1))
                param.data.uniform_(-stdv, stdv)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def forward(self, obs):
        v_net_batch, p_net_batch = obs['v_net'], obs['p_net']
        _, v_graph_emb, v_node_dense, v_mask = self.v_net_encoder(v_net_batch)
        _, p_graph_emb, p_node_dense, p_mask = self.p_net_encoder(p_net_batch)
        return v_graph_emb, v_node_dense, v_mask, p_graph_emb, p_node_dense, p_mask


class FlagVneActor(nn.Module):
    """Official FlagVNE bidirectional Actor (high_policy + low_policy)."""

    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.high_policy = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.ReLU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 1),
        )
        self.low_policy = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.ReLU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 1),
        )

    def get_high_policy(self, state_embeddings):
        return self.high_policy(state_embeddings).squeeze(-1)

    def get_low_policy(self, state_embeddings):
        return self.low_policy(state_embeddings).squeeze(-1)


class FlagVneSizeInvariantCritic(nn.Module):
    """
    Size-invariant Critic adapted from official FlagVNE Critic.
    Official Critic uses Linear(p_net_num_nodes, ...) which fails on unseen
    physical graph sizes (e.g. Iridium-114 -> OneWeb-176 / Starlink-264).
    Here we apply the same per-node MLP head + masked mean pooling over nodes
    followed by a small MLP value head, keeping size invariance.
    """

    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.node_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.ReLU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 1),
        )

    def forward(self, state_embeddings, p_mask=None):
        h = self.node_head(state_embeddings)  # (B, N_p, D)
        if p_mask is not None:
            mask_f = p_mask.unsqueeze(-1).float()
            pooled = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        else:
            pooled = h.mean(dim=1)
        return self.value_head(pooled).squeeze(-1)


class FlagVneActorCritic(nn.Module):
    """Official FlagVNE ActorCritic with size-invariant Critic adaptation."""

    def __init__(self, p_net_feature_dim: int, p_net_edge_dim: int,
                 v_net_feature_dim: int, v_net_edge_dim: int,
                 embedding_dim: int = 128, dropout_prob: float = 0.0, batch_norm: bool = False):
        super().__init__()
        self.encoder = FlagVneBaseModel(
            p_net_feature_dim, p_net_edge_dim,
            v_net_feature_dim, v_net_edge_dim,
            embedding_dim=embedding_dim, dropout_prob=dropout_prob, batch_norm=batch_norm,
        )
        self.actor = FlagVneActor(embedding_dim=embedding_dim)
        self.critic = FlagVneSizeInvariantCritic(embedding_dim=embedding_dim)

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x, actor_high: bool = False, actor_low: bool = False,
                critic: bool = False, high_level_action=None, encoded=None):
        if encoded is None:
            encoded = self.encoder(x)
        v_graph_emb, v_node_dense, v_mask, p_graph_emb, p_node_dense, p_mask = encoded

        if actor_high:
            state_emb = v_node_dense + p_graph_emb.unsqueeze(1)
            return self.actor.get_high_policy(state_emb)

        if actor_low:
            idx = high_level_action.long().view(-1, 1, 1).expand(-1, 1, v_node_dense.size(-1))
            curr_v_emb = v_node_dense.gather(1, idx).squeeze(1)
            v_cond = v_graph_emb + curr_v_emb
            state_emb = p_node_dense + v_cond.unsqueeze(1)
            return self.actor.get_low_policy(state_emb)

        if critic:
            state_emb = p_node_dense + v_graph_emb.unsqueeze(1)
            return self.critic(state_emb, p_mask)

        raise ValueError("One of actor_high, actor_low, or critic must be True.")

    def evaluate(self, x):
        return self.forward(x, critic=True)
