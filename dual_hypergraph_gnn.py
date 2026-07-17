import torch
import torch.nn as nn
from torch_scatter import scatter_mean, scatter_add


class DualSubspaceHGLayer(nn.Module):
    """Dual subspace hypergraph layer with learnable edge weight refinement.

    Architecture per layer:
    - Node→edge: parameter-free scatter_mean (structural prior from SVD)
    - Edge weight refinement: learnable MLP produces per-edge importance α
    - Edge→node: α-weighted scatter (model learns to modulate edge influence)
    - Cross-subspace gate fusion

    Total: 2 MLPs + 2 Linear + 2 LayerNorm per layer
    """

    def __init__(self, proj_dim: int, hidden_dim: int = 128, dropout: float = 0.05):
        super().__init__()
        # Shared edge→node MLP
        self.mlp_e2n = nn.Sequential(
            nn.Linear(proj_dim + 3, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, proj_dim),
        )
        # Learnable edge weight refinement: (edge_repr + edge_attr) → scalar weight
        self.edge_weight = nn.Sequential(
            nn.Linear(proj_dim + 3, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Gate fusion
        self.gate_S = nn.Linear(proj_dim, proj_dim)
        self.gate_R = nn.Linear(proj_dim, proj_dim)
        # Normalization
        self.norm_S = nn.LayerNorm(proj_dim)
        self.norm_R = nn.LayerNorm(proj_dim)

    def _node_to_edge(self, h, he_index, num_edges):
        """Aggregate node features into hyperedge representations."""
        if num_edges == 0:
            return torch.zeros(num_edges, h.size(1), device=h.device)
        node_idx = he_index[0]
        edge_idx = he_index[1]
        h_e = scatter_mean(h[node_idx], edge_idx, dim=0, dim_size=num_edges)
        return h_e

    def _edge_to_node(self, h_e, he_index, he_attr, num_nodes, response_mask=None):
        """Propagate hyperedge info back to nodes with learnable edge weights.

        If response_mask is provided, prompt tokens (mask=False) are NOT updated,
        preventing response→prompt→response information leakage.
        """
        node_idx = he_index[0]
        edge_idx = he_index[1]
        h_e_expanded = h_e[edge_idx]
        attr_expanded = he_attr[edge_idx]

        # Learnable per-edge importance weight α ∈ (0, 1)
        edge_feat = torch.cat([h_e_expanded, attr_expanded], dim=1)
        alpha = torch.sigmoid(self.edge_weight(edge_feat))  # [num_entries, 1]

        # α-weighted message
        msg_input = torch.cat([h_e_expanded, attr_expanded], dim=1)
        msg = self.mlp_e2n(msg_input) * alpha

        m = scatter_mean(msg, node_idx, dim=0, dim_size=num_nodes)

        # Block prompt token updates to prevent information leakage
        if response_mask is not None:
            m = m * response_mask.unsqueeze(1)

        return m

    def forward(self, h_S, h_R, he_index_S, he_attr_S, he_index_R, he_attr_R, response_mask=None):
        num_nodes = h_S.size(0)
        num_edges_S = he_attr_S.size(0) if he_attr_S.numel() > 0 else 0
        num_edges_R = he_attr_R.size(0) if he_attr_R.numel() > 0 else 0

        # 1. Semantic: node→edge → weighted edge→node
        h_e_S = self._node_to_edge(h_S, he_index_S, num_edges_S)
        m_S = self._edge_to_node(h_e_S, he_index_S, he_attr_S, num_nodes, response_mask)
        h_S = self.norm_S(h_S + m_S)

        # 2. Reasoning: node→edge → weighted edge→node
        h_e_R = self._node_to_edge(h_R, he_index_R, num_edges_R)
        m_R = self._edge_to_node(h_e_R, he_index_R, he_attr_R, num_nodes, response_mask)
        h_R = self.norm_R(h_R + m_R)

        # 3. Gate fusion
        cross_S = torch.sigmoid(self.gate_S(m_R)) * m_R
        cross_R = torch.sigmoid(self.gate_R(m_S)) * m_S
        h_S = h_S + cross_S
        h_R = h_R + cross_R

        return h_S, h_R


class DualSubspaceHGNN(nn.Module):
    """Full Dual Subspace Hypergraph GNN for hallucination detection."""

    def __init__(self, proj_dim: int, hidden_dim: int = 128, num_layers: int = 3,
                 dropout: float = 0.05):
        super().__init__()
        self.proj_dim = proj_dim

        self.layers = nn.ModuleList([
            DualSubspaceHGLayer(proj_dim, hidden_dim, dropout)
            for _ in range(num_layers)
        ])

        # Readout: per-token scoring
        self.readout = nn.Sequential(
            nn.Linear(proj_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
    def forward(self, batch):
        h_S = batch.x_S
        h_R = batch.x_R
        he_index_S = batch.he_index_S
        he_attr_S = batch.he_attr_S
        he_index_R = batch.he_index_R
        he_attr_R = batch.he_attr_R

        response_mask = batch.response_mask

        # Dual HGNN layers
        for layer in self.layers:
            h_S, h_R = layer(h_S, h_R, he_index_S, he_attr_S, he_index_R, he_attr_R, response_mask)

        # Per-token readout
        node_features = torch.cat([h_S, h_R], dim=1)
        node_scores = self.readout(node_features).squeeze(-1)

        # Mask non-response tokens
        response_mask = batch.response_mask
        masked_scores = node_scores.masked_fill(~response_mask, float('-inf'))

        batch_index = batch.batch
        num_graphs = int(batch_index.max()) + 1

        # Max pool per graph → raw logits
        max_scores = torch.full((num_graphs,), float('-inf'), device=node_scores.device)
        max_scores.scatter_reduce_(0, batch_index, masked_scores, reduce='amax')

        return max_scores

    def get_score(self, data_loader, device):
        """Evaluate on a DataLoader, return (scores_tensor, labels_tensor)."""
        self.eval()
        all_scores = []
        all_labels = []

        with torch.no_grad():
            for batch in data_loader:
                batch = batch.to(device)
                scores = torch.sigmoid(self.forward(batch))
                all_scores.append(scores.cpu())
                all_labels.append(batch.y.cpu().view(-1))

        return torch.cat(all_scores), torch.cat(all_labels)

    def get_analysis_outputs(self, batch):
        """Extract per-token scores and dual representations for analysis.

        Returns:
            node_scores: [total_nodes] per-token raw scores (before sigmoid)
            Z_S: [num_graphs, proj_dim] pooled semantic representation per graph
            Z_R: [num_graphs, proj_dim] pooled reasoning representation per graph
            labels: [num_graphs] ground truth labels
            response_mask: [total_nodes] response token mask
            batch_index: [total_nodes] graph assignment per node
        """
        h_S = batch.x_S
        h_R = batch.x_R
        he_index_S = batch.he_index_S
        he_attr_S = batch.he_attr_S
        he_index_R = batch.he_index_R
        he_attr_R = batch.he_attr_R

        response_mask = batch.response_mask

        for layer in self.layers:
            h_S, h_R = layer(h_S, h_R, he_index_S, he_attr_S, he_index_R, he_attr_R, response_mask)

        # Per-token scores (before sigmoid)
        node_features = torch.cat([h_S, h_R], dim=1)
        node_scores = self.readout(node_features).squeeze(-1)

        response_mask = batch.response_mask
        batch_index = batch.batch
        num_graphs = int(batch_index.max()) + 1

        # Mean pool over response tokens per graph for each stream
        mask_float = response_mask.float().unsqueeze(1)  # [total_nodes, 1]
        mask_count = scatter_add(mask_float.squeeze(1), batch_index, dim=0, dim_size=num_graphs)
        mask_count = mask_count.clamp(min=1).unsqueeze(1)  # [num_graphs, 1]

        Z_S = scatter_add(h_S * mask_float, batch_index, dim=0, dim_size=num_graphs) / mask_count
        Z_R = scatter_add(h_R * mask_float, batch_index, dim=0, dim_size=num_graphs) / mask_count

        labels = batch.y.view(-1)

        return node_scores, Z_S, Z_R, labels, response_mask, batch_index
