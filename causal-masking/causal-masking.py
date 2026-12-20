import numpy as np

def apply_causal_mask(scores: list, mask_value: float = -1e9) -> np.ndarray:
    """
    Returns a causally masked NumPy array matching the shape of scores.
    """
    scores_arr = np.asarray(scores, dtype=np.float64)
    seq_len = scores_arr.shape[-1]

    future_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    return np.where(future_mask, float(mask_value), scores_arr)