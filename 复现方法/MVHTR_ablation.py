"""
MVHTR_ablation.py - Ablation studies for MVHTR (Table 2)

Variants:
    A: Single hypergraph (no dual subspace)
       - V_S only / V_R only / raw hidden_state features
       - Feature dims: [32, 64, 128, 256, 512, 1024]
    B: Pairwise graph (no hypergraph) - MVHTR architecture on pairwise graph
    C: No gate fusion - disable cross-subspace gates
    D: No edge weight refinement - uniform edge weights (alpha=1)
    E: Raw attention (no subspace reweighting) - same topology for both subspaces
    F: CHARM baseline - directed pairwise graph + single stream + raw features

Layer selection:
    --layers supports per-layer ablation (caches produced by run_MVHTR_layer.py):
        --layers all          # all cached layers
        --layers middle       # middle layer
        --layers 0,8,16,24,31 # specific subset
        --layers 16           # single layer
    If --layers is omitted, uses legacy last-layer cache ([raw_{type}]{ds}.pt)
    for backward compatibility.

Prerequisites:
    Run run_MVHTR.py first to cache raw data and SVD.
    For per-layer ablation, also run:
        python run_MVHTR_layer.py --model_name X --dataset_name Y --layers all

Usage:
    # Legacy (last layer only)
    python MVHTR_ablation.py --model_name Qwen2.5-7B-Instruct --dataset_name nq_open
    python MVHTR_ablation.py --variant A   # run single variant

    # Per-layer ablation
    python MVHTR_ablation.py --model_name Llama-3.1-8B --dataset_name tydiqa \
        --variant F --layers 16
    python MVHTR_ablation.py --model_name Llama-3.1-8B --dataset_name tydiqa \
        --variant all --layers all

Outputs:
    ./MVHTR_ablation_result/{model}/{layer_tag}/[{ds}]ablation.json
    where layer_tag is 'lastlayer' (legacy) or 'layer{idx}'.
"""

import argparse
import copy
import json
import os
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean, scatter_add
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from hypergraph_builder import (
    DualHypergraphData,
    _build_hyperedges,
)
from dual_hypergraph_gnn import DualSubspaceHGNN
from mlp_trainer import calculate_auroc
from utils import seed_everything, split_data

# ===== Constants (same as run_MVHTR.py) =====

MODEL_PATH = {
    "Qwen2.5-7B-Instruct": "/share/home/tm902089733300000/a902082410/lzs/models/Qwen2.5-7B-Instruct",
    "Llama-3.1-8B-Instruct": "/share/home/tm902089733300000/a902082410/lzs/models/Llama-3.1-8B-Instruct",
    "Llama-3.1-8B": "/share/home/tm902089733300000/a902082410/lzs/models/Llama-3.1-8B",
    "Qwen3-8B":"/share/home/tm902089733300000/a902082410/lzs/models/Qwen3-8B",
    "Mistral-Small-24B-Instruct":"/share/home/tm902089733300000/a902082410/lzs/models/Mistral-Small-24B-Instruct-2501",
}

DATASET_PATH = {
    "truthful_qa": "truthfulqa/truthful_qa",
    "tydiqa": "google-research-datasets/tydiqa",
    "trivia_qa": "mandarjoshi/trivia_qa",
    "nq_open": "google-research-datasets/nq_open",
}

ABLATION_DIMS = [32, 64, 128, 256, 512, 1024]
DEFAULT_DIMS = [256, 512, 1024]

DEFAULT_CONFIG = {
    "hidden_dim": 256,
    "num_layers": 3,
    "dropout": 0.1,
    "batch_size": 64,
    "epochs": 100,
    "step_log": 10,
    "lr": 3e-4,
    "weight_decay": 1e-3,
    "max_grad_norm": 2.0,
    "random_seed": 42,
    "tau": 0.01,
    "eval_interval": 5,
    "patience": 10,
}


# ============================================================
# Data Classes
# ============================================================

class SingleHypergraphData(Data):
    """Single-stream hypergraph data for ablation A."""

    def __inc__(self, key, value, *args, **kwargs):
        if key == "he_index":
            num_edges = self.he_attr.size(0) if self.he_attr.numel() > 0 else 0
            return torch.tensor([[self.num_nodes], [num_edges]])
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == "he_index":
            return 1
        return super().__cat_dim__(key, value, *args, **kwargs)


class PairwiseGraphData(Data):
    """Pairwise graph data with dual features for ablation B."""
    pass  # PyG handles edge_index batching automatically


# ============================================================
# Graph Builders
# ============================================================

def build_single_subspace_graph(
    attn_weights: torch.Tensor,
    hidden_states: torch.Tensor,
    prompt_len: int,
    label: bool,
    proj_dim: int = 256,
    feature_type: str = "V_S",
    V_S: torch.Tensor = None,
    V_R: torch.Tensor = None,
    V_raw: torch.Tensor = None,
    tau: float = 0.01,
) -> SingleHypergraphData:
    """Build single-stream hypergraph with subspace-reweighted attention.

    Same hyperedge construction as MVHTR: cosine similarity reweighting
    applied to the selected subspace features.
    """
    attn_weights = attn_weights.cpu()
    hidden_states = hidden_states.cpu()
    seq_len = attn_weights.shape[1]
    H = attn_weights.shape[0]

    # Node features (same projection as MVHTR per-subspace)
    if feature_type == "V_S":
        x = (hidden_states.float() @ V_S.cpu())[:, :proj_dim]
    elif feature_type == "V_R":
        x = (hidden_states.float() @ V_R.cpu())[:, -proj_dim:]
    else:  # random orthogonal projection
        x = (hidden_states.float() @ V_raw.cpu())[:, :proj_dim]

    # Hyperedges with cosine similarity reweighting (same as MVHTR)
    x_norm = F.normalize(x, dim=1)
    S = x_norm @ x_norm.T
    A_reweighted = attn_weights * S.unsqueeze(0)
    he_index, he_attr = _build_hyperedges(A_reweighted, seq_len, prompt_len, tau, H)

    response_mask = torch.arange(seq_len) >= prompt_len

    return SingleHypergraphData(
        x=x,
        he_index=he_index,
        he_attr=he_attr,
        response_mask=response_mask,
        y=torch.tensor([1.0 if label else 0.0]),
        num_nodes=seq_len,
        prompt_len=prompt_len,
    )


def build_pairwise_graph(
    attn_weights: torch.Tensor,
    hidden_states: torch.Tensor,
    prompt_len: int,
    label: bool,
    proj_dim: int = 256,
    V_S: torch.Tensor = None,
    V_R: torch.Tensor = None,
    tau: float = 0.01,
) -> PairwiseGraphData:
    """Build pairwise graph from raw attention (CHARM-style, last layer only).

    Directed edges: messages flow from attended tokens (u) to attending tokens (i).
    Consistent with CHARM: prompt tokens only have outgoing edges (deg_in=0),
    never receive messages, avoiding response→prompt→response information leakage.
    Edge features: (mean_attn_across_heads, max_attn_across_heads).
    """
    attn_weights = attn_weights.cpu()
    hidden_states = hidden_states.cpu()
    seq_len = attn_weights.shape[1]

    # Node features (same dual subspace as MVHTR for fair comparison)
    x_S = (hidden_states.float() @ V_S.cpu())[:, :proj_dim]
    x_R = (hidden_states.float() @ V_R.cpu())[:, -proj_dim:]

    # Aggregate attention across heads
    A_mean = attn_weights.mean(dim=0)  # [seq_len, seq_len]
    A_max, _ = attn_weights.max(dim=0)  # [seq_len, seq_len]

    # Causal mask: response token i attends to any earlier token u
    i_idx = torch.arange(seq_len).unsqueeze(1)
    u_idx = torch.arange(seq_len).unsqueeze(0)
    causal = (i_idx > u_idx) & (i_idx >= prompt_len)

    # Edge exists if any head exceeds tau
    valid = causal & (A_max > tau)
    src, dst = valid.nonzero(as_tuple=True)

    if src.numel() == 0:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        edge_attr = torch.zeros(0, 2)
    else:
        # Directed: messages flow from attended tokens (u) to attending tokens (i)
        # src=response_i (attending), dst=earlier_u (attended)
        # Reversed: edge_index = (u, i) so messages go u→i
        # Prompt tokens only appear as source, never as destination (deg_in=0)
        edge_index = torch.stack([dst, src])
        edge_attr = torch.stack([A_mean[src, dst], A_max[src, dst]], dim=1)

    response_mask = torch.arange(seq_len) >= prompt_len

    return PairwiseGraphData(
        x_S=x_S,
        x_R=x_R,
        edge_index=edge_index,
        edge_attr=edge_attr,
        response_mask=response_mask,
        y=torch.tensor([1.0 if label else 0.0]),
        num_nodes=seq_len,
        prompt_len=prompt_len,
    )


def build_charm_graph(
    attn_weights: torch.Tensor,
    hidden_states: torch.Tensor,
    prompt_len: int,
    label: bool,
    tau: float = 0.01,
) -> Data:
    """Build CHARM-style directed pairwise graph.

    Faithful CHARM reproduction (last-layer only):
    - Node features: reflexive attention α_{i,i} per head (H-dimensional)
    - Edge features: per-head attention (thresholded) + 2D mark (H+2-dimensional)
    - Directed edges (attended→attending), prompt deg_in=0
    - Per-element thresholding: attention entries ≤ τ are zeroed
    """
    attn_weights = attn_weights.cpu()
    seq_len = attn_weights.shape[1]
    H = attn_weights.shape[0]

    # Node features: reflexive attention α_{i,i} across heads [seq_len, H]
    x = torch.diagonal(attn_weights, dim1=1, dim2=2).T  # [seq_len, H]

    # Edge construction: directed, response token i → earlier token u
    A_max, _ = attn_weights.max(dim=0)  # [seq_len, seq_len]
    i_idx = torch.arange(seq_len).unsqueeze(1)
    u_idx = torch.arange(seq_len).unsqueeze(0)
    causal = (i_idx > u_idx) & (i_idx >= prompt_len)
    valid = causal & (A_max > tau)
    src, dst = valid.nonzero(as_tuple=True)

    if src.numel() == 0:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        edge_attr = torch.zeros(0, H + 2)
    else:
        edge_index = torch.stack([dst, src])

        # Per-head attention: [num_edges, H], zero entries below τ
        edge_attn = attn_weights[:, src, dst].T  # [num_edges, H]
        edge_attn = edge_attn * (edge_attn > tau).float()

        # Edge mark: 2D one-hot (prompt/response source indicator)
        u_nodes = dst
        is_prompt = (u_nodes < prompt_len).float().unsqueeze(1)
        is_response = (u_nodes >= prompt_len).float().unsqueeze(1)
        edge_attr = torch.cat([edge_attn, is_prompt, is_response], dim=1)

    response_mask = torch.arange(seq_len) >= prompt_len

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        response_mask=response_mask,
        y=torch.tensor([1.0 if label else 0.0]),
        num_nodes=seq_len,
        prompt_len=prompt_len,
    )


def build_dual_no_reweight(
    attn_weights: torch.Tensor,
    hidden_states: torch.Tensor,
    prompt_len: int,
    label: bool,
    proj_dim: int = 256,
    V_S: torch.Tensor = None,
    V_R: torch.Tensor = None,
    tau: float = 0.01,
) -> DualHypergraphData:
    """Build dual hypergraph using raw attention (no cosine similarity reweighting).

    Both subspaces get the SAME hyperedges from raw attention.
    Node features are still V_S/V_R projected (same as full MVHTR).
    """
    attn_weights = attn_weights.cpu()
    hidden_states = hidden_states.cpu()
    V_S = V_S.cpu()
    V_R = V_R.cpu()
    seq_len = attn_weights.shape[1]

    # Node features (same subspace projection)
    x_S = (hidden_states.float() @ V_S)[:, :proj_dim]
    x_R = (hidden_states.float() @ V_R)[:, -proj_dim:]

    # Hyperedges from raw attention — identical for both subspaces
    he_index, he_attr = build_single_hyperedges(attn_weights, prompt_len, tau)

    response_mask = torch.arange(seq_len) >= prompt_len

    return DualHypergraphData(
        x_S=x_S,
        x_R=x_R,
        he_index_S=he_index,
        he_attr_S=he_attr,
        he_index_R=he_index.clone(),
        he_attr_R=he_attr.clone(),
        response_mask=response_mask,
        y=torch.tensor([1.0 if label else 0.0]),
        num_nodes=seq_len,
        prompt_len=prompt_len,
    )


# ============================================================
# Model: Single Subspace Hypergraph GNN (Ablation A)
# ============================================================

class SingleSubspaceHGLayer(nn.Module):
    """Single-stream hypergraph layer (node→edge→node with edge weight refinement)."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.05):
        super().__init__()
        self.mlp_e2n = nn.Sequential(
            nn.Linear(in_dim + 3, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, in_dim),
        )
        self.edge_weight = nn.Sequential(
            nn.Linear(in_dim + 3, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.norm = nn.LayerNorm(in_dim)

    def forward(self, h, he_index, he_attr, response_mask=None):
        num_nodes = h.size(0)
        num_edges = he_attr.size(0) if he_attr.numel() > 0 else 0

        # Node → edge (parameter-free scatter mean)
        if num_edges == 0:
            h_e = torch.zeros(num_edges, h.size(1), device=h.device)
        else:
            h_e = scatter_mean(h[he_index[0]], he_index[1], dim=0, dim_size=num_edges)

        # Edge → node (with learnable edge weight)
        if num_edges == 0:
            m = torch.zeros_like(h)
        else:
            h_e_exp = h_e[he_index[1]]
            attr_exp = he_attr[he_index[1]]
            feat = torch.cat([h_e_exp, attr_exp], dim=1)
            alpha = torch.sigmoid(self.edge_weight(feat))
            msg = self.mlp_e2n(feat) * alpha
            m = scatter_mean(msg, he_index[0], dim=0, dim_size=num_nodes)

        # Block prompt token updates to prevent information leakage
        if response_mask is not None:
            m = m * response_mask.unsqueeze(1)

        return self.norm(h + m)


class SingleSubspaceHGNN(nn.Module):
    """Full single-stream hypergraph GNN for ablation A."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, num_layers: int = 3,
                 dropout: float = 0.05):
        super().__init__()
        self.layers = nn.ModuleList([
            SingleSubspaceHGLayer(in_dim, hidden_dim, dropout)
            for _ in range(num_layers)
        ])
        self.readout = nn.Sequential(
            nn.Linear(in_dim * 2, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )
    def forward(self, batch):
        h = batch.x
        response_mask = batch.response_mask
        for layer in self.layers:
            h = layer(h, batch.he_index, batch.he_attr, response_mask)

        node_scores = self.readout(torch.cat([h, h], dim=1)).squeeze(-1)
        response_mask = batch.response_mask
        masked_scores = node_scores.masked_fill(~response_mask, float("-inf"))

        batch_index = batch.batch
        num_graphs = int(batch_index.max()) + 1
        max_scores = torch.full((num_graphs,), float("-inf"), device=h.device)
        max_scores.scatter_reduce_(0, batch_index, masked_scores, reduce="amax")

        return max_scores


# ============================================================
# Model: Pairwise GNN (Ablation B, CHARM-style)
# ============================================================

class PairwiseLayer(nn.Module):
    """Pairwise message passing layer with edge features and dual streams."""

    def __init__(self, proj_dim: int, edge_attr_dim: int = 2,
                 hidden_dim: int = 128, dropout: float = 0.05):
        super().__init__()
        # Shared MLP across both streams (consistent with MVHTR design)
        self.mlp_e2n = nn.Sequential(
            nn.Linear(proj_dim + edge_attr_dim, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, proj_dim),
        )
        self.norm_S = nn.LayerNorm(proj_dim)
        self.norm_R = nn.LayerNorm(proj_dim)
        self.gate_S = nn.Linear(proj_dim, proj_dim)
        self.gate_R = nn.Linear(proj_dim, proj_dim)

    def _propagate(self, h, edge_index, edge_attr, response_mask=None):
        """Message passing: src → dst with edge features.

        If response_mask is provided, prompt tokens (mask=False) are NOT updated.
        """
        src, dst = edge_index
        if src.numel() == 0:
            return torch.zeros_like(h)
        h_src = h[src]
        msg_input = torch.cat([h_src, edge_attr], dim=1)
        msg = self.mlp_e2n(msg_input)
        m = scatter_mean(msg, dst, dim=0, dim_size=h.size(0))

        # Block prompt token updates to prevent information leakage
        if response_mask is not None:
            m = m * response_mask.unsqueeze(1)

        return m

    def forward(self, h_S, h_R, edge_index, edge_attr, response_mask=None):
        m_S = self._propagate(h_S, edge_index, edge_attr, response_mask)
        m_R = self._propagate(h_R, edge_index, edge_attr, response_mask)
        h_S = self.norm_S(h_S + m_S)
        h_R = self.norm_R(h_R + m_R)
        # Gate fusion
        cross_S = torch.sigmoid(self.gate_S(m_R)) * m_R
        cross_R = torch.sigmoid(self.gate_R(m_S)) * m_S
        h_S = h_S + cross_S
        h_R = h_R + cross_R
        return h_S, h_R


class PairwiseGNN(nn.Module):
    """Pairwise GNN for ablation B (CHARM-style, dual stream)."""

    EDGE_ATTR_DIM = 2  # (mean_attn_across_heads, max_attn_across_heads)

    def __init__(self, proj_dim: int, hidden_dim: int = 128, num_layers: int = 3,
                 dropout: float = 0.05):
        super().__init__()
        self.layers = nn.ModuleList([
            PairwiseLayer(proj_dim, self.EDGE_ATTR_DIM, hidden_dim, dropout)
            for _ in range(num_layers)
        ])
        self.readout = nn.Sequential(
            nn.Linear(proj_dim * 2, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )
    def forward(self, batch):
        h_S = batch.x_S
        h_R = batch.x_R
        edge_index = batch.edge_index
        edge_attr = batch.edge_attr
        response_mask = batch.response_mask

        for layer in self.layers:
            h_S, h_R = layer(h_S, h_R, edge_index, edge_attr, response_mask)

        node_features = torch.cat([h_S, h_R], dim=1)
        node_scores = self.readout(node_features).squeeze(-1)

        masked_scores = node_scores.masked_fill(~response_mask, float("-inf"))

        batch_index = batch.batch
        num_graphs = int(batch_index.max()) + 1
        max_scores = torch.full((num_graphs,), float("-inf"), device=h_S.device)
        max_scores.scatter_reduce_(0, batch_index, masked_scores, reduce="amax")

        return max_scores


# ============================================================
# Model: CHARM Baseline (Ablation F)
# ============================================================

class CharmLayer(nn.Module):
    """CHARM message passing layer with separate message and update MLPs.

    CHARM formula: h_i' = update([h_i | mean_agg(message([h_j | edge_attr | mark]))])
    """

    def __init__(self, node_dim: int, edge_attr_dim: int,
                 hidden_dim: int = 128, dropout: float = 0.05):
        super().__init__()
        # Message MLP: [h_j | edge_attr] → node_dim
        self.msg_mlp = nn.Sequential(
            nn.Linear(node_dim + edge_attr_dim, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, node_dim),
        )
        # Update MLP: [h_i | aggregated_msg] → node_dim
        self.update_mlp = nn.Sequential(
            nn.Linear(node_dim * 2, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, node_dim),
        )
        self.norm = nn.LayerNorm(node_dim)

    def forward(self, h, edge_index, edge_attr, response_mask=None):
        src, dst = edge_index
        if src.numel() == 0:
            m = torch.zeros_like(h)
        else:
            h_src = h[src]
            msg_input = torch.cat([h_src, edge_attr], dim=1)
            msg = self.msg_mlp(msg_input)
            m = scatter_mean(msg, dst, dim=0, dim_size=h.size(0))

        # Block prompt token updates (CHARM: prompt deg_in=0)
        if response_mask is not None:
            m = m * response_mask.unsqueeze(1)

        # Update: h_i' = LN(update_mlp([h_i | m_i]))
        update_input = torch.cat([h, m], dim=1)
        h = self.norm(self.update_mlp(update_input))

        return h


class CharmGNN(nn.Module):
    """CHARM baseline: single-stream directed pairwise GNN.

    Faithful to CHARM paper:
    - Node features: reflexive attention α_{i,i} per head (H-dim)
    - Edge features: per-head attention (thresholded) + 2D mark
    - Separate message MLP and update MLP per layer
    - Average pooling over response tokens → prediction head
    """

    def __init__(self, node_dim: int, edge_attr_dim: int,
                 hidden_dim: int = 128, num_layers: int = 3,
                 dropout: float = 0.05):
        super().__init__()
        self.layers = nn.ModuleList([
            CharmLayer(node_dim, edge_attr_dim, hidden_dim, dropout)
            for _ in range(num_layers)
        ])
        # Prediction head: pooled graph representation → score
        self.predict = nn.Sequential(
            nn.Linear(node_dim, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch):
        h = batch.x
        edge_index = batch.edge_index
        edge_attr = batch.edge_attr
        response_mask = batch.response_mask

        for layer in self.layers:
            h = layer(h, edge_index, edge_attr, response_mask)

        # Average pool over response tokens per graph (CHARM: f_pool)
        batch_index = batch.batch
        num_graphs = int(batch_index.max()) + 1
        mask_float = response_mask.float().unsqueeze(1)
        mask_counts = scatter_add(
            response_mask.float(), batch_index, dim=0, dim_size=num_graphs
        ).clamp(min=1).unsqueeze(1)
        Z = scatter_add(h * mask_float, batch_index, dim=0, dim_size=num_graphs) / mask_counts

        return self.predict(Z).squeeze(-1)


# ============================================================
# Model: Dual Subspace HGNN Variant (Ablations C, D, E)
# ============================================================

class DualSubspaceHGLayerVariant(nn.Module):
    """Dual subspace hypergraph layer with optional gate and edge weight."""

    def __init__(self, proj_dim: int, hidden_dim: int = 128, dropout: float = 0.05,
                 use_gate: bool = True, use_edge_weight: bool = True):
        super().__init__()
        self.use_gate = use_gate
        self.use_edge_weight = use_edge_weight

        # Shared edge→node MLP
        self.mlp_e2n = nn.Sequential(
            nn.Linear(proj_dim + 3, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, proj_dim),
        )
        if use_edge_weight:
            self.edge_weight = nn.Sequential(
                nn.Linear(proj_dim + 3, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
        if use_gate:
            self.gate_S = nn.Linear(proj_dim, proj_dim)
            self.gate_R = nn.Linear(proj_dim, proj_dim)
        self.norm_S = nn.LayerNorm(proj_dim)
        self.norm_R = nn.LayerNorm(proj_dim)

    def _node_to_edge(self, h, he_index, num_edges):
        if num_edges == 0:
            return torch.zeros(num_edges, h.size(1), device=h.device)
        return scatter_mean(h[he_index[0]], he_index[1], dim=0, dim_size=num_edges)

    def _edge_to_node(self, h_e, he_index, he_attr, num_nodes, response_mask=None):
        if he_attr.numel() == 0:
            return torch.zeros(num_nodes, h_e.size(1), device=h_e.device)
        node_idx = he_index[0]
        edge_idx = he_index[1]
        h_e_exp = h_e[edge_idx]
        attr_exp = he_attr[edge_idx]
        feat = torch.cat([h_e_exp, attr_exp], dim=1)

        if self.use_edge_weight:
            alpha = torch.sigmoid(self.edge_weight(feat))
        else:
            alpha = 1.0

        msg = self.mlp_e2n(feat) * alpha
        m = scatter_mean(msg, node_idx, dim=0, dim_size=num_nodes)

        # Block prompt token updates to prevent information leakage
        if response_mask is not None:
            m = m * response_mask.unsqueeze(1)

        return m

    def forward(self, h_S, h_R, he_index_S, he_attr_S, he_index_R, he_attr_R, response_mask=None):
        num_nodes = h_S.size(0)
        num_edges_S = he_attr_S.size(0) if he_attr_S.numel() > 0 else 0
        num_edges_R = he_attr_R.size(0) if he_attr_R.numel() > 0 else 0

        # Semantic stream
        h_e_S = self._node_to_edge(h_S, he_index_S, num_edges_S)
        m_S = self._edge_to_node(h_e_S, he_index_S, he_attr_S, num_nodes, response_mask)
        h_S = self.norm_S(h_S + m_S)

        # Reasoning stream
        h_e_R = self._node_to_edge(h_R, he_index_R, num_edges_R)
        m_R = self._edge_to_node(h_e_R, he_index_R, he_attr_R, num_nodes, response_mask)
        h_R = self.norm_R(h_R + m_R)

        # Cross-subspace gate fusion
        if self.use_gate:
            cross_S = torch.sigmoid(self.gate_S(m_R)) * m_R
            cross_R = torch.sigmoid(self.gate_R(m_S)) * m_S
            h_S = h_S + cross_S
            h_R = h_R + cross_R

        return h_S, h_R


class DualSubspaceHGNNVariant(nn.Module):
    """Dual subspace HGNN with configurable gate and edge weight."""

    def __init__(self, proj_dim: int, hidden_dim: int = 128, num_layers: int = 3,
                 dropout: float = 0.05, use_gate: bool = True, use_edge_weight: bool = True):
        super().__init__()
        self.layers = nn.ModuleList([
            DualSubspaceHGLayerVariant(proj_dim, hidden_dim, dropout, use_gate, use_edge_weight)
            for _ in range(num_layers)
        ])
        self.readout = nn.Sequential(
            nn.Linear(proj_dim * 2, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )
    def forward(self, batch):
        h_S = batch.x_S
        h_R = batch.x_R
        response_mask = batch.response_mask

        for layer in self.layers:
            h_S, h_R = layer(
                h_S, h_R,
                batch.he_index_S, batch.he_attr_S,
                batch.he_index_R, batch.he_attr_R,
                response_mask,
            )

        node_features = torch.cat([h_S, h_R], dim=1)
        node_scores = self.readout(node_features).squeeze(-1)

        response_mask = batch.response_mask
        masked_scores = node_scores.masked_fill(~response_mask, float("-inf"))

        batch_index = batch.batch
        num_graphs = int(batch_index.max()) + 1
        max_scores = torch.full((num_graphs,), float("-inf"), device=h_S.device)
        max_scores.scatter_reduce_(0, batch_index, masked_scores, reduce="amax")

        return max_scores


# ============================================================
# Generic Training Function
# ============================================================

def train_and_evaluate(model, train_data, val_data, test_data, config, verbose=True):
    """Generic training function for any GNN model.

    Args:
        model: nn.Module, forward(batch) → per-graph logits (pre-sigmoid)
        train_data, val_data, test_data: list of Data objects
        config: dict with training hyperparameters

    Returns:
        dict with train/val/test AUROC
    """
    device = config.get("device", torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)

    cfg = {**DEFAULT_CONFIG, **config}
    seed_everything(seed=cfg["random_seed"])

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total_steps = cfg["epochs"] * (len(train_data) // cfg["batch_size"] + 1)
    warmup_steps = int(0.1 * total_steps)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(total_steps - warmup_steps, 1))

    train_loader = DataLoader(train_data, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=cfg["batch_size"], shuffle=False)
    test_loader = DataLoader(test_data, batch_size=cfg["batch_size"], shuffle=False)

    best_val_auroc = 0.0
    best_model_state = None
    best_epoch = 0
    patience_counter = 0
    total_step = 0

    # ---- Training phase ----
    t_train_start = time.perf_counter()

    for epoch in tqdm(range(cfg["epochs"]), disable=not verbose):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            logits = model(batch)
            labels = batch.y.view(-1).float().to(device)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["max_grad_norm"])
            optimizer.step()

            # LR schedule: warmup then cosine decay
            if total_step < warmup_steps:
                for pg in optimizer.param_groups:
                    pg["lr"] = cfg["lr"] * (total_step + 1) / warmup_steps
            else:
                scheduler.step()
            total_step += 1

        # Evaluate
        if (epoch + 1) % cfg["eval_interval"] == 0 or (epoch + 1) == cfg["epochs"]:
            val_res = _evaluate(model, val_loader, device)
            # print(
            #     f"  [Eval@{epoch + 1}] Val AUROC:{val_res:.2%}"
            # )
            if val_res > best_val_auroc:
                best_val_auroc = val_res
                best_model_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1
                patience_counter = 0
                
            else:
                patience_counter += 1
                if patience_counter >= cfg["patience"]:
                    if verbose:
                        print(f"  Early stopping at epoch {epoch + 1}")
                    break

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    t_train_end = time.perf_counter()
    train_time = t_train_end - t_train_start

    # ---- Inference phase ----
    t_infer_start = time.perf_counter()
    train_res = _evaluate(model, train_loader, device)
    val_res = _evaluate(model, val_loader, device)
    test_res = _evaluate(model, test_loader, device)
    t_infer_end = time.perf_counter()
    inference_time = t_infer_end - t_infer_start

    if verbose:
        print(f"  Train AUROC: {train_res:.2%}  Val AUROC: {val_res:.2%}  "
              f"Test AUROC: {test_res:.2%}  (best epoch: {best_epoch})")

    return {
        "train_auroc": train_res,
        "val_auroc": val_res,
        "test_auroc": test_res,
        "best_epoch": best_epoch,
        "train_time": train_time,
        "inference_time": inference_time,
        "test_samples": len(test_data),
    }


def _evaluate(model, loader, device):
    """Evaluate model, return AUROC."""
    model.eval()
    all_scores, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            all_scores.append(torch.sigmoid(model(batch)).cpu())
            all_labels.append(batch.y.cpu().view(-1))
    scores = torch.cat(all_scores).view(-1)
    labels = torch.cat(all_labels).view(-1)
    res = calculate_auroc(scores, labels)
    return res.roc_auc


# ============================================================
# Data Loading & Splitting
# ============================================================

def discover_cached_layers(model_name, dataset_name):
    """Scan raw_dir for layer-suffixed caches. Returns sorted list of indices.

    Matches run_MVHTR_layer.py save format:
        ./MVHTR_hidden_attention_data/{model}/[raw_{known|unknown}]{ds}_layer{idx}.pt
    """
    raw_dir = f"./MVHTR_hidden_attention_data/{model_name}"
    if not os.path.isdir(raw_dir):
        return []
    layers = set()
    for data_type in ["known", "unknown"]:
        prefix = f"[raw_{data_type}]{dataset_name}_layer"
        for name in os.listdir(raw_dir):
            if name.startswith(prefix) and name.endswith(".pt"):
                suffix = name[len(prefix):-3]
                try:
                    layers.add(int(suffix))
                except ValueError:
                    continue
    return sorted(layers)


def parse_layer_arg(layers_str, available_layers):
    """Parse --layers arg against available cached layers.

    Accepts:
        'all'     -> all available layers
        'middle'  -> single middle layer
        'N'       -> [N] if cached
        'N,M,K'   -> intersection with cached
    """
    if not available_layers:
        raise ValueError(
            f"No layer-suffixed caches found in ./MVHTR_hidden_attention_data/. "
            f"Run run_MVHTR_layer.py first."
        )
    s = layers_str.strip().lower()
    if s == "all":
        return list(available_layers)
    if s == "middle":
        return [available_layers[len(available_layers) // 2]]
    requested = [int(x.strip()) for x in layers_str.split(",") if x.strip()]
    valid = [l for l in requested if l in available_layers]
    skipped = [l for l in requested if l not in available_layers]
    if skipped:
        print(f"  WARNING: layers {skipped} not cached, skipping (available: {available_layers})")
    if not valid:
        raise ValueError(f"No valid layers in {requested}. Available: {available_layers}")
    return sorted(set(valid))


def load_raw_data(model_name, dataset_name, layer_idx=None):
    """Load cached raw data and SVD decomposition.

    Args:
        layer_idx: transformer layer index.
            None  -> legacy last-layer cache ([raw_{type}]{ds}.pt)
            int   -> per-layer cache ([raw_{type}]{ds}_layer{idx}.pt),
                     with fallback to legacy cache for the last layer
                     (matches run_MVHTR_layer.py format).
    """
    dataset_dir = "./gnn_dataset"
    raw_dir = f"./MVHTR_hidden_attention_data/{model_name}"
    svd_dir = "./gnn_svd"
    data_device = "cuda:0"

    # Load SVD (layer-independent)
    svd_path = f"./{svd_dir}/[{model_name}]unembedding_svd.pt"
    if not os.path.exists(svd_path):
        raise FileNotFoundError(f"SVD not found: {svd_path}. Run run_MVHTR.py first.")
    _, _, V = torch.load(svd_path, map_location=data_device, weights_only=False)

    # Compute V_S, V_R (same as run_MVHTR.py)
    proj_dim_list = DEFAULT_DIMS
    d = V.shape[1]
    reasoning_dim = max(max(proj_dim_list), d // 20)
    k = d - reasoning_dim
    V_S = V[:, :k]
    V_R = V[:, k:]

    # Load raw data
    known_path = f"./{dataset_dir}/{model_name}/[known]{dataset_name}.jsonl"
    unknown_path = f"./{dataset_dir}/{model_name}/[unknown]{dataset_name}.jsonl"
    if not os.path.exists(known_path) or not os.path.exists(unknown_path):
        raise FileNotFoundError("Known/unknown files not found. Run run_MVHTR.py first.")

    # Resolve cache path per layer (with legacy fallback)
    all_raw_data = {}
    for data_type in ["known", "unknown"]:
        if layer_idx is None:
            cache_path = f"./{raw_dir}/[raw_{data_type}]{dataset_name}.pt"
            if not os.path.exists(cache_path):
                raise FileNotFoundError(
                    f"Legacy cache not found: {cache_path}. Run run_MVHTR.py first."
                )
        else:
            cache_path = f"./{raw_dir}/[raw_{data_type}]{dataset_name}_layer{layer_idx}.pt"
            if not os.path.exists(cache_path):
                # Backward compat: run_MVHTR.py stores last layer without suffix
                legacy = f"./{raw_dir}/[raw_{data_type}]{dataset_name}.pt"
                if os.path.exists(legacy):
                    print(f"  Layer {layer_idx}: falling back to legacy cache {legacy}")
                    cache_path = legacy
                else:
                    raise FileNotFoundError(
                        f"Layer {layer_idx} cache not found: {cache_path}. "
                        f"Run run_MVHTR_layer.py --layers {layer_idx} first."
                    )
        all_raw_data[data_type] = torch.load(cache_path, map_location=data_device, weights_only=False)

    return all_raw_data, V_S, V_R


def split_raw_data(all_raw_data, train_ratio=0.75, random_seed=42):
    """Split raw data into train/val/test indices (same as main.py).

    Logic (matches main.py split_data exactly):
        1. Split known beams: first train_ratio -> train, rest -> test_known
           (same as main.py: train_size = int(n * train_ratio), torch.randperm)
        2. Carve val from train (10% of train) for early stopping
        3. test = test_known + all unknown
    """
    seed_everything(seed=random_seed)
    known_raw = all_raw_data["known"]
    n_known = len(known_raw["labels"])

    # 1. Split known beams (same as main.py: split_data with shuffle)
    train_size = int(n_known * train_ratio)
    perm = torch.randperm(n_known).tolist()
    train_known_idx = perm[:train_size]
    test_known_idx = perm[train_size:]

    # 2. Carve val from train (10% of train, for early stopping only)
    n_val = max(1, int(len(train_known_idx) * 0.1))
    val_perm = torch.randperm(len(train_known_idx)).tolist()
    val_idx = [train_known_idx[i] for i in val_perm[:n_val]]
    train_idx = [train_known_idx[i] for i in val_perm[n_val:]]

    # 3. Test = test_known + all unknown
    n_unknown = len(all_raw_data["unknown"]["labels"])
    test_unknown_idx = list(range(n_known, n_known + n_unknown))

    return {
        "train": train_idx,
        "val": val_idx,
        "test_known": test_known_idx,
        "test_unknown": test_unknown_idx,
    }


def build_graph_list(all_raw_data, indices, builder_fn, builder_kwargs):
    """Build graph data list from raw data using specified builder."""
    graphs = []
    # Merge known and unknown raw data
    known_raw = all_raw_data["known"]
    unknown_raw = all_raw_data["unknown"]
    n_known = len(known_raw["labels"])

    for idx in tqdm(indices, desc="Building graphs"):
        if idx < n_known:
            raw = known_raw
            local_idx = idx
        else:
            raw = unknown_raw
            local_idx = idx - n_known

        graph = builder_fn(
            attn_weights=raw["attn_weights"][local_idx],
            hidden_states=raw["hidden_states"][local_idx],
            prompt_len=raw["prompt_lens"][local_idx],
            label=raw["labels"][local_idx],
            **builder_kwargs,
        )
        graphs.append(graph)

    return graphs


def prepare_splits(all_raw_data, splits, builder_fn, builder_kwargs):
    """Build train/val/test graph lists."""
    train_data = build_graph_list(all_raw_data, splits["train"], builder_fn, builder_kwargs)
    val_data = build_graph_list(all_raw_data, splits["val"], builder_fn, builder_kwargs)
    test_data = build_graph_list(
        all_raw_data,
        splits["test_known"] + splits["test_unknown"],
        builder_fn, builder_kwargs,
    )
    return train_data, val_data, test_data


# ============================================================
# Ablation Runners
# ============================================================

def run_ablation_A(all_raw_data, V_S, V_R, splits, config):
    """Ablation A: Single hypergraph (no dual subspace).

    Feature types: V_S, V_R, raw hidden state
    Dims: [32, 64, 128, 256, 512, 1024]
    """
    results = {}
    feature_types = ["V_S", "V_R", "raw"]

    # Pre-compute random orthogonal projection for fair raw feature comparison
    d = V_S.shape[0]
    seed_everything(seed=config["random_seed"])
    V_raw, _ = torch.linalg.qr(torch.randn(d, max(ABLATION_DIMS)))

    for ft in feature_types:
        for proj_dim in ABLATION_DIMS:
            tag = f"A_{ft}_dim{proj_dim}"
            print(f"\n{'='*20} {tag} {'='*20}")

            builder_kwargs = {
                "proj_dim": proj_dim,
                "feature_type": ft,
                "V_S": V_S,
                "V_R": V_R,
                "tau": config["tau"],
            }
            if ft == "raw":
                builder_kwargs["V_raw"] = V_raw
            train_data, val_data, test_data = prepare_splits(
                all_raw_data, splits, build_single_subspace_graph, builder_kwargs,
            )
            print(f"  train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

            model = SingleSubspaceHGNN(
                in_dim=proj_dim,
                hidden_dim=config["hidden_dim"],
                num_layers=config["num_layers"],
                dropout=config["dropout"],
            )
            res = train_and_evaluate(model, train_data, val_data, test_data, config)
            results[tag] = res

            # Free memory
            del model, train_data, val_data, test_data
            torch.cuda.empty_cache()

    return results


def run_ablation_B(all_raw_data, V_S, V_R, splits, config):
    """Ablation B: Pairwise graph (no hypergraph) — CHARM-style, last layer only."""
    results = {}

    for proj_dim in DEFAULT_DIMS:
        tag = f"B_pairwise_dim{proj_dim}"
        print(f"\n{'='*20} {tag} {'='*20}")

        builder_kwargs = {
            "proj_dim": proj_dim,
            "V_S": V_S,
            "V_R": V_R,
            "tau": config["tau"],
        }
        train_data, val_data, test_data = prepare_splits(
            all_raw_data, splits, build_pairwise_graph, builder_kwargs,
        )
        print(f"  train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

        model = PairwiseGNN(
            proj_dim=proj_dim,
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
        )
        res = train_and_evaluate(model, train_data, val_data, test_data, config)
        results[tag] = res

        del model, train_data, val_data, test_data
        torch.cuda.empty_cache()

    return results


def run_ablation_C(all_raw_data, V_S, V_R, splits, config):
    """Ablation C: No gate fusion — cross-subspace gates disabled."""
    results = {}

    for proj_dim in DEFAULT_DIMS:
        tag = f"C_no_gate_dim{proj_dim}"
        print(f"\n{'='*20} {tag} {'='*20}")

        # Same graph construction as full MVHTR
        builder_kwargs = {
            "proj_dim": proj_dim,
            "V_S": V_S,
            "V_R": V_R,
            "tau": config["tau"],
        }
        # Build with build_dual_hypergraph (full MVHTR construction)
        from hypergraph_builder import build_dual_hypergraph

        def _build(attn_weights, hidden_states, prompt_len, label, **kw):
            return build_dual_hypergraph(
                attn_weights=attn_weights, hidden_states=hidden_states,
                prompt_len=prompt_len, V_S=kw["V_S"], V_R=kw["V_R"],
                label=label, tau=kw["tau"], proj_dim=kw["proj_dim"],
            )

        train_data, val_data, test_data = prepare_splits(
            all_raw_data, splits, _build, builder_kwargs,
        )
        print(f"  train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

        model = DualSubspaceHGNNVariant(
            proj_dim=proj_dim,
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
            use_gate=False,
            use_edge_weight=True,
        )
        res = train_and_evaluate(model, train_data, val_data, test_data, config)
        results[tag] = res

        del model, train_data, val_data, test_data
        torch.cuda.empty_cache()

    return results


def run_ablation_D(all_raw_data, V_S, V_R, splits, config):
    """Ablation D: No edge weight refinement — uniform edge weights (alpha=1)."""
    results = {}

    for proj_dim in DEFAULT_DIMS:
        tag = f"D_no_edge_weight_dim{proj_dim}"
        print(f"\n{'='*20} {tag} {'='*20}")

        builder_kwargs = {
            "proj_dim": proj_dim,
            "V_S": V_S,
            "V_R": V_R,
            "tau": config["tau"],
        }
        from hypergraph_builder import build_dual_hypergraph

        def _build(attn_weights, hidden_states, prompt_len, label, **kw):
            return build_dual_hypergraph(
                attn_weights=attn_weights, hidden_states=hidden_states,
                prompt_len=prompt_len, V_S=kw["V_S"], V_R=kw["V_R"],
                label=label, tau=kw["tau"], proj_dim=kw["proj_dim"],
            )

        train_data, val_data, test_data = prepare_splits(
            all_raw_data, splits, _build, builder_kwargs,
        )
        print(f"  train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

        model = DualSubspaceHGNNVariant(
            proj_dim=proj_dim,
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
            use_gate=True,
            use_edge_weight=False,
        )
        res = train_and_evaluate(model, train_data, val_data, test_data, config)
        results[tag] = res

        del model, train_data, val_data, test_data
        torch.cuda.empty_cache()

    return results


def run_ablation_E(all_raw_data, V_S, V_R, splits, config):
    """Ablation E: Raw attention (no subspace reweighting) — same topology for both subspaces."""
    results = {}

    for proj_dim in DEFAULT_DIMS:
        tag = f"E_raw_attn_dim{proj_dim}"
        print(f"\n{'='*20} {tag} {'='*20}")

        builder_kwargs = {
            "proj_dim": proj_dim,
            "V_S": V_S,
            "V_R": V_R,
            "tau": config["tau"],
        }
        train_data, val_data, test_data = prepare_splits(
            all_raw_data, splits, build_dual_no_reweight, builder_kwargs,
        )
        print(f"  train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

        # Use the standard DualSubspaceHGNN (with gate and edge weight)
        model = DualSubspaceHGNN(
            proj_dim=proj_dim,
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
        )
        res = train_and_evaluate(model, train_data, val_data, test_data, config)
        results[tag] = res

        del model, train_data, val_data, test_data
        torch.cuda.empty_cache()

    return results


def run_ablation_F(all_raw_data, V_S, V_R, splits, config):
    """Ablation F: CHARM baseline - directed pairwise graph + single stream.

    Faithful CHARM reproduction (last-layer only):
    - Node features: reflexive attention α_{i,i} per head (H-dim)
    - Edge features: per-head attention (thresholded) + 2D mark (H+2-dim)
    - Separate message MLP and update MLP per layer
    - Average pooling over response tokens → prediction head
    - Feature dim determined by number of attention heads H (no proj_dim needed)
    """
    results = {}

    # Feature dimension = number of attention heads (last layer)
    H = all_raw_data["known"]["attn_weights"][0].shape[0]
    node_dim = H
    edge_attr_dim = H + 2  # per-head attn + 2D edge mark

    tag = f"F_CHARM_dim{node_dim}"
    print(f"\n{'='*20} {tag} {'='*20}")
    print(f"  Node features: reflexive attention ({node_dim}D)")
    print(f"  Edge features: per-head attention + mark ({edge_attr_dim}D)")

    builder_kwargs = {"tau": config["tau"]}
    t_build_start = time.perf_counter()
    train_data, val_data, test_data = prepare_splits(
        all_raw_data, splits, build_charm_graph, builder_kwargs,
    )
    t_build_end = time.perf_counter()
    build_time = t_build_end - t_build_start
    n_total_graphs = len(train_data) + len(val_data) + len(test_data)
    print(f"  train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

    model = CharmGNN(
        node_dim=node_dim,
        edge_attr_dim=edge_attr_dim,
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    )
    res = train_and_evaluate(model, train_data, val_data, test_data, config)
    res["time_stats"] = {
        "graph_build_time": build_time,
        "graph_build_per_sample": build_time / max(n_total_graphs, 1),
        "graph_build_num_samples": n_total_graphs,
        "train_time": res["train_time"],
        "inference_time": res["inference_time"],
        "inference_per_sample": res["inference_time"] / max(res["test_samples"], 1),
        "test_samples": res["test_samples"],
    }
    results[tag] = res

    del model, train_data, val_data, test_data
    torch.cuda.empty_cache()

    return results


# ============================================================
# Main
# ============================================================

def print_summary(all_results):
    """Print ablation summary table."""
    print("\n" + "=" * 70)
    print("ABLATION SUMMARY")
    print("=" * 70)
    print(f"{'Variant':<35} {'Train':>8} {'Val':>8} {'Test':>8}")
    print("-" * 70)
    for tag, res in all_results.items():
        print(f"{tag:<35} {res['train_auroc']:>7.2%} {res['val_auroc']:>7.2%} "
              f"{res['test_auroc']:>7.2%}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="MVHTR Ablation Studies")
    parser.add_argument("--model_name", type=str, default="Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset_name", type=str, default="nq_open")
    parser.add_argument("--variant", type=str, default="F",
                        choices=["A", "B", "C", "D", "E", "F", "all"])
    parser.add_argument("--layers", type=str, default=None,
                        help="'all', 'middle', or comma-separated indices (e.g. '0,8,16,24,31'). "
                             "Default: legacy last-layer cache (no layer suffix).")
    parser.add_argument("--train_ratio", type=float, default=0.75)
    args = parser.parse_args()

    train_device = "cuda:1"

    config = {**DEFAULT_CONFIG}
    config["device"] = torch.device(train_device if torch.cuda.is_available() else "cpu")

    # Determine which layers to run
    if args.layers is None:
        layer_indices = [None]
        layer_tags = ["lastlayer"]
        print(f"Layers to run: [legacy last-layer cache]")
    else:
        available = discover_cached_layers(args.model_name, args.dataset_name)
        print(f"Cached layers available: {available}")
        layer_indices = parse_layer_arg(args.layers, available)
        layer_tags = [f"layer{l}" for l in layer_indices]
        print(f"Layers to run: {layer_indices}")

    # ===== Per-layer ablation loop =====
    for layer_idx, layer_tag in zip(layer_indices, layer_tags):
        print(f"\n{'#'*30} {layer_tag} {'#'*30}")
        print(f"Loading data for {args.model_name} / {args.dataset_name} (layer={layer_idx})...")
        all_raw_data, V_S, V_R = load_raw_data(
            args.model_name, args.dataset_name, layer_idx=layer_idx,
        )
        splits = split_raw_data(all_raw_data, args.train_ratio, config["random_seed"])

        print(f"Split: train={len(splits['train'])}, val={len(splits['val'])}, "
              f"test_known={len(splits['test_known'])}, "
              f"test_unknown={len(splits['test_unknown'])}")

        all_results = {}

        if args.variant in ("A", "all"):
            res_A = run_ablation_A(all_raw_data, V_S, V_R, splits, config)
            all_results.update(res_A)

        if args.variant in ("B", "all"):
            res_B = run_ablation_B(all_raw_data, V_S, V_R, splits, config)
            all_results.update(res_B)

        if args.variant in ("C", "all"):
            res_C = run_ablation_C(all_raw_data, V_S, V_R, splits, config)
            all_results.update(res_C)

        if args.variant in ("D", "all"):
            res_D = run_ablation_D(all_raw_data, V_S, V_R, splits, config)
            all_results.update(res_D)

        if args.variant in ("E", "all"):
            res_E = run_ablation_E(all_raw_data, V_S, V_R, splits, config)
            all_results.update(res_E)

        if args.variant in ("F", "all"):
            res_F = run_ablation_F(all_raw_data, V_S, V_R, splits, config)
            all_results.update(res_F)

        # Save per-layer results
        save_dir = f"./MVHTR_ablation_result/{args.model_name}/{layer_tag}"
        os.makedirs(save_dir, exist_ok=True)
        save_path = f"{save_dir}/[{args.dataset_name}]ablation.json"
        # Convert float values for JSON serialization
        json_results = {}
        for tag, res in all_results.items():
            json_results[tag] = {k: float(v) if isinstance(v, (int, float)) else v
                                 for k, v in res.items()}
        with open(save_path, "w") as f:
            json.dump({
                "model_name": args.model_name,
                "dataset_name": args.dataset_name,
                "layer_idx": layer_idx,
                "variant": args.variant,
                "results": json_results,
            }, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {save_path}")

        print_summary(all_results)

        # Free per-layer memory before next iteration
        del all_raw_data, V_S, V_R, all_results
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
