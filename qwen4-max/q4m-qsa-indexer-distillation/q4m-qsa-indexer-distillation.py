import torch

def qsa_indexer_distillation_losses(teacher_attention: torch.Tensor, indexer_scores: torch.Tensor, block_size: int, selected_blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the stage 1 and stage 2 indexer distillation losses as a tuple of scalar tensors.
    """
    H, T, _ = teacher_attention.shape
    r = int(block_size)
    nb = indexer_scores.shape[1]
    device = teacher_attention.device
    dtype = teacher_attention.dtype

    a = teacher_attention.mean(dim=0) 

    if nb == 0:
        z = torch.zeros((), dtype=dtype, device=device)
        return z, z

    a_pool = a[:, : nb * r].reshape(T, nb, r).amax(dim=2) 

    block_last = torch.arange(nb, device=device) * r + r - 1
    query_pos = torch.arange(T, device=device).unsqueeze(1)
    complete = block_last.unsqueeze(0) <= query_pos 

    pool_masked = a_pool * complete.to(dtype)
    denom = pool_masked.sum(dim=1, keepdim=True)
    denom_safe = torch.where(denom > 0, denom, torch.ones_like(denom))
    a_hat = pool_masked / denom_safe 

    Q = torch.nonzero(complete.any(dim=1), as_tuple=False).flatten()
    if Q.numel() == 0:
        z = torch.zeros((), dtype=dtype, device=device)
        return z, z

    N = Q.numel()
    a_hat_q = a_hat[Q]

    logits1 = indexer_scores[Q]
    log_q1 = torch.log_softmax(logits1, dim=-1)
    log_q1_safe = torch.where(torch.isfinite(log_q1), log_q1, torch.zeros_like(log_q1))
    log_a_safe = torch.where(
        a_hat_q > 0,
        torch.log(a_hat_q.clamp_min(torch.finfo(dtype).tiny)),
        torch.zeros_like(a_hat_q),
    )
    terms1 = torch.where(
        a_hat_q > 0,
        a_hat_q * (log_a_safe - log_q1_safe),
        torch.zeros_like(a_hat_q),
    )
    loss1 = terms1.sum(dim=1).mean()

    sel = selected_blocks[Q] & complete[Q]
    teacher_sel = a_hat_q * sel.to(dtype)
    mass = teacher_sel.sum(dim=1, keepdim=True)
    mass_safe = torch.where(mass > 0, mass, torch.ones_like(mass))
    teacher_target = teacher_sel / mass_safe

    logits2 = indexer_scores[Q].masked_fill(~sel, float("-inf"))
    log_q2 = torch.log_softmax(logits2, dim=-1)
    log_q2_safe = torch.where(torch.isfinite(log_q2), log_q2, torch.zeros_like(log_q2))
    log_tt_safe = torch.where(
        teacher_target > 0,
        torch.log(teacher_target.clamp_min(torch.finfo(dtype).tiny)),
        torch.zeros_like(teacher_target),
    )
    terms2 = torch.where(
        teacher_target > 0,
        teacher_target * (log_tt_safe - log_q2_safe),
        torch.zeros_like(teacher_target),
    )
    loss2 = terms2.sum(dim=1).mean()

    return loss1, loss2
