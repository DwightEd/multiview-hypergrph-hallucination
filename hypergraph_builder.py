import torch
import torch.nn.functional as F
from torch_geometric.data import Data


class DualHypergraphData(Data):
    """Custom Data class for dual subspace hypergraph with proper batching."""

    def __inc__(self, key, value, *args, **kwargs):
        # he_index: [2, num_entries] — row 0 = node idx, row 1 = hyperedge idx
        # Row 0 incremented by num_nodes, row 1 by num_edges
        if key == 'he_index_S':
            num_edges = self.he_attr_S.size(0) if self.he_attr_S.numel() > 0 else 0
            return torch.tensor([[self.num_nodes], [num_edges]])
        if key == 'he_index_R':
            num_edges = self.he_attr_R.size(0) if self.he_attr_R.numel() > 0 else 0
            return torch.tensor([[self.num_nodes], [num_edges]])
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        # he_index: [2, num_entries] — concatenate along dim 1 (entries)
        if key in ['he_index_S', 'he_index_R']:
            return 1
        return super().__cat_dim__(key, value, *args, **kwargs)


def build_dual_hypergraph(
    attn_weights: torch.Tensor,
    hidden_states: torch.Tensor,
    prompt_len: int,
    V_S: torch.Tensor,
    V_R: torch.Tensor,
    label: bool,
    tau: float = 0.05,
    proj_dim: int = 256,
) -> DualHypergraphData:
    """Build dual subspace hypergraph from attention and hidden states.

    All computation is done on CPU to avoid GPU OOM during graph building.
    """
    # Move everything to CPU to save GPU memory
    attn_weights = attn_weights.cpu()
    hidden_states = hidden_states.cpu()
    V_S = V_S.cpu()
    V_R = V_R.cpu()

    seq_len = attn_weights.shape[1]
    H = attn_weights.shape[0]

    # 1. Subspace projections (truncated to proj_dim)
    x_S = (hidden_states.float() @ V_S)[:, :proj_dim]   # [seq_len, proj_dim]
    x_R = (hidden_states.float() @ V_R)[:, -proj_dim:]  # [seq_len, proj_dim]

    # 2. Cosine similarity matrices
    x_S_norm = F.normalize(x_S, dim=1)
    x_R_norm = F.normalize(x_R, dim=1)
    S_S = x_S_norm @ x_S_norm.T  # [seq_len, seq_len]
    S_R = x_R_norm @ x_R_norm.T

    # 3. Subspace-reweighted attention
    A_S = attn_weights * S_S.unsqueeze(0)  # [H, seq_len, seq_len]
    A_R = attn_weights * S_R.unsqueeze(0)

    # 4. Build hyperedges for each subspace (vectorized)
    he_index_S, he_attr_S = _build_hyperedges(A_S, seq_len, prompt_len, tau, H)
    he_index_R, he_attr_R = _build_hyperedges(A_R, seq_len, prompt_len, tau, H)

    # 5. Response mask
    response_mask = torch.arange(seq_len) >= prompt_len

    return DualHypergraphData(
        x_S=x_S,
        x_R=x_R,
        he_index_S=he_index_S,
        he_attr_S=he_attr_S,
        he_index_R=he_index_R,
        he_attr_R=he_attr_R,
        response_mask=response_mask,
        y=torch.tensor([1.0 if label else 0.0]),
        num_nodes=seq_len,
        prompt_len=prompt_len,
    )


def _build_hyperedges(
    A_reweighted: torch.Tensor,
    seq_len: int,
    prompt_len: int,
    tau: float,
    H: int,
):
    """Vectorized hyperedge construction — no Python loops.

    For each head j and response token i:
        hyperedge = {u | u <= i, A_reweighted[j,i,u] > tau, (u != i)} ∪ {i}
        attr = (mean_attn, max_attn, head_id)
    """
    resp_len = seq_len - prompt_len
    if resp_len <= 0:
        return torch.zeros(2, 0, dtype=torch.long), \
               torch.zeros(0, 3)

    # Causal mask for response region: u <= i+prompt_len for each response token i
    # Shape: [resp_len, seq_len]
    abs_i = torch.arange(prompt_len, seq_len).unsqueeze(1)
    abs_u = torch.arange(seq_len).unsqueeze(0)
    causal_resp = abs_u <= abs_i  # [resp_len, seq_len]

    # Threshold mask over all heads: [H, resp_len, seq_len]
    A_resp = A_reweighted[:, prompt_len:, :]
    valid = (A_resp > tau) & causal_resp.unsqueeze(0)

    # Exclude self (u == i+prompt_len) from the "has members" check,
    # because original code requires at least one non-self member
    self_mask = torch.zeros(resp_len, seq_len, dtype=torch.bool)
    self_mask[torch.arange(resp_len),
              torch.arange(prompt_len, seq_len)] = True
    valid_nonself = valid & (~self_mask.unsqueeze(0))

    # Which (j, i) pairs have at least 1 non-self member?
    has_members = valid_nonself.any(dim=2)  # [H, resp_len]

    # Keep only valid entries for those (j, i) pairs
    j_idx, i_local, u_idx = (valid_nonself & has_members.unsqueeze(2)).nonzero(as_tuple=True)

    if j_idx.numel() == 0:
        return torch.zeros(2, 0, dtype=torch.long), \
               torch.zeros(0, 3)

    i_global = i_local + prompt_len

    # Assign edge IDs: each unique (j, i_local) → one hyperedge
    combined = j_idx * resp_len + i_local
    unique_combined, inverse = torch.unique(combined, return_inverse=True)
    num_edges = unique_combined.shape[0]

    unique_j = unique_combined // resp_len
    unique_i_local = unique_combined % resp_len
    unique_i_global = unique_i_local + prompt_len

    # === Incidence matrix ===
    # Non-self entries
    node_idx_nonself = u_idx
    edge_idx_nonself = inverse
    # Self-loop entries (always added for valid hyperedges)
    node_idx_self = unique_i_global
    edge_idx_self = torch.arange(num_edges)

    he_index = torch.stack([
        torch.cat([node_idx_nonself, node_idx_self]),
        torch.cat([edge_idx_nonself, edge_idx_self]),
    ])

    # === Edge attributes: (mean_attn, max_attn, head_id) ===
    a_nonself = A_reweighted[j_idx, i_global, u_idx]
    a_self = A_reweighted[unique_j, unique_i_global, unique_i_global]

    counts = torch.bincount(inverse, minlength=num_edges).float()
    sums = torch.bincount(inverse, weights=a_nonself, minlength=num_edges)
    mean_attn = (sums + a_self) / (counts + 1)

    max_nonself = torch.full((num_edges,), float('-inf'))
    max_nonself.scatter_reduce_(0, inverse, a_nonself, reduce='amax')
    max_attn = torch.maximum(max_nonself, a_self)

    head_id = unique_j.float() / max(H - 1, 1)

    he_attr = torch.stack([mean_attn, max_attn, head_id], dim=1)

    return he_index, he_attr


def build_single_hyperedges(
    attn_weights: torch.Tensor,
    prompt_len: int,
    tau: float = 0.05,
):
    """Build hyperedges from raw attention (no subspace reweighting).

    Used as baseline for HOTV comparison in analysis.

    Args:
        attn_weights: [H, seq_len, seq_len] raw attention weights (CPU)
        prompt_len: number of prompt tokens
        tau: sparsification threshold

    Returns:
        he_index: [2, num_entries] incidence matrix
        he_attr: [num_edges, 3] edge attributes
    """
    attn_weights = attn_weights.cpu()
    seq_len = attn_weights.shape[1]
    H = attn_weights.shape[0]
    return _build_hyperedges(attn_weights, seq_len, prompt_len, tau, H)
