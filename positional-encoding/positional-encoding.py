import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    num_freqs = (d_model + 1) // 2

    positions = np.arange(seq_len, dtype=np.float64)[:, np.newaxis]

    two_i = 2.0 * np.arange(num_freqs, dtype=np.float64)[np.newaxis, :]
    inv_freq = 1.0 / (base ** (two_i / d_model))

    angles = positions * inv_freq

    pe = np.empty((seq_len, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles[:, : d_model // 2])

    return pe