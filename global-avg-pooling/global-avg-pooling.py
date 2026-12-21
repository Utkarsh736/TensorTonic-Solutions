import numpy as np

def global_avg_pool(x: list) -> np.ndarray:
    """
    Returns a spatially averaged NumPy array with shape (C,) or (N, C).
    """
    x = np.asarray(x, dtype=np.float64)
    return np.mean(x, axis=(-2, -1), dtype=np.float64)