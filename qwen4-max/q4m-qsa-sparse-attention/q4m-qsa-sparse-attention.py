import torch

def qsa_sparse_attention(block_scores: torch.Tensor, block_size: int, token_budget: int, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the sparse attention output shaped (seq_len, heads, head_dim) and the boolean token selection mask shaped (seq_len, seq_len).
    """
    T, H, d = queries.shape
    num_blocks = block_scores.shape[1]
    keep_blocks = token_budget // block_size

    mask = torch.zeros(T, T, dtype=torch.bool, device=queries.device)

    for i in range(T):
        scores_i = block_scores[i]
        order = torch.argsort(scores_i, descending=True, stable=True)
        finite_order = order[torch.isfinite(scores_i[order])]
        n_keep = min(keep_blocks, finite_order.numel())
        selected_blocks = finite_order[:n_keep]

        for b in selected_blocks.tolist():
            start = b * block_size
            mask[i, start:start + block_size] = True

        tail_start = block_size * ((i + 1) // block_size)
        if tail_start <= i:
            mask[i, tail_start:i + 1] = True

    out = torch.zeros(T, H, d, dtype=queries.dtype, device=queries.device)
    scale = 1.0 / math.sqrt(d)

    for i in range(T):
        idx = mask[i].nonzero(as_tuple=False).flatten()
        if idx.numel() == 0:
            continue

        q_i = queries[i]             
        k_sel = keys[idx]
        v_sel = values[idx]

        logits = torch.einsum('hd,shd->hs', q_i, k_sel) * scale  
        attn = torch.softmax(logits, dim=-1)                    
        out[i] = torch.einsum('hs,shd->hd', attn, v_sel)

    return out, mask
