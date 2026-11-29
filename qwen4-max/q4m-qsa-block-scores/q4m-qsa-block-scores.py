import torch
import torch.nn.functional as F

def zero_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * (1 + weight)

def partial_rope(x: torch.Tensor, positions: torch.Tensor, rotary_dim: int, base: float) -> torch.Tensor:
    inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=x.dtype) / rotary_dim))
    freqs = positions.to(x.dtype).unsqueeze(-1) * inv_freq
    angles = torch.cat((freqs, freqs), dim=-1)
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    half = rotary_dim // 2
    rotated = torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1)
    return torch.cat((x_rot * angles.cos() + rotated * angles.sin(), x_pass), dim=-1)

def qsa_block_scores(hidden_states: torch.Tensor, query_projections: torch.Tensor, key_projection: torch.Tensor, query_norm_weight: torch.Tensor, key_norm_weight: torch.Tensor, block_size: int, rotary_dim: int, rope_base: float) -> torch.Tensor:
    """
    Returns the block importance scores shaped (seq_len, seq_len // block_size), with minus infinity for blocks that are not complete at the query.
    """
    T = hidden_states.shape[0]
    num_blocks = T // block_size

    if num_blocks == 0:
        return torch.empty(T, 0, dtype=hidden_states.dtype, device=hidden_states.device)

    q = torch.einsum('td,hkd->htk', hidden_states, query_projections)
    q = zero_centered_rms_norm(q, query_norm_weight)
    token_pos = torch.arange(T, device=hidden_states.device)
    q = partial_rope(q, token_pos, rotary_dim, rope_base)         

    k = hidden_states @ key_projection.T           
    k = k[: num_blocks * block_size].reshape(num_blocks, block_size, -1).mean(dim=1)
    k = zero_centered_rms_norm(k, key_norm_weight)
    block_pos = torch.arange(num_blocks, device=hidden_states.device) * block_size
    k = partial_rope(k, block_pos, rotary_dim, rope_base)          

    dots = torch.einsum('htd,bd->htb', q, k)            
    scores = F.relu(dots).sum(dim=0) 
    
    query_pos = torch.arange(T, device=hidden_states.device).unsqueeze(1)
    block_last = (torch.arange(num_blocks, device=hidden_states.device) * block_size
                  + block_size - 1).unsqueeze(0)
    visible = query_pos >= block_last
    return scores.masked_fill(~visible, float('-inf'))
