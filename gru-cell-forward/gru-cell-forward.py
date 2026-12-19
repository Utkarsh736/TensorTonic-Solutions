import numpy as np

def _sigmoid(a: np.ndarray) -> np.ndarray:
    return np.where(a >= 0, 1.0 / (1.0 + np.exp(-a)), np.exp(a) / (1.0 + np.exp(a)))

def gru_cell_forward(x: list, h_prev: list, params: dict) -> np.ndarray:
    """
    Returns the updated hidden state as a NumPy array matching the shape of h_prev.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    h_arr = np.asarray(h_prev, dtype=np.float64)

    is_single = h_arr.ndim == 1
    if x_arr.ndim == 1:
        x_arr = x_arr[np.newaxis, :] 
    if is_single:
        h_arr = h_arr[np.newaxis, :]  

    Wz = np.asarray(params["Wz"], dtype=np.float64)
    Uz = np.asarray(params["Uz"], dtype=np.float64)
    bz = np.asarray(params["bz"], dtype=np.float64)

    Wr = np.asarray(params["Wr"], dtype=np.float64)
    Ur = np.asarray(params["Ur"], dtype=np.float64)
    br = np.asarray(params["br"], dtype=np.float64)

    Wh = np.asarray(params["Wh"], dtype=np.float64)
    Uh = np.asarray(params["Uh"], dtype=np.float64)
    bh = np.asarray(params["bh"], dtype=np.float64)

    z = _sigmoid(x_arr @ Wz + h_arr @ Uz + bz)
    r = _sigmoid(x_arr @ Wr + h_arr @ Ur + br)
    h_tilde = np.tanh(x_arr @ Wh + (r * h_arr) @ Uh + bh)
    h_next = (1.0 - z) * h_arr + z * h_tilde

    return h_next[0] if is_single else h_next