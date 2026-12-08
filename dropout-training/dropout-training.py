import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    # Write code here
    x_arr = np.asarray(x, dtype=np.float64)

    rand_vals = (
      rng.random(x_arr.shape) if rng is not None else np.random.random(x_arr.shape)
    )
    
    keep_prob = 1.0 - p
    dropout_pattern = (rand_vals < keep_prob).astype(np.float64) / keep_prob
    
    output = x_arr * dropout_pattern
    
    return output, dropout_pattern