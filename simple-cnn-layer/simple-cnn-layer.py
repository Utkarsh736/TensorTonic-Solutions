import numpy as np

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)

    batch_size, _, height, width = x_arr.shape
    out_channels, _, kernel_h, kernel_w = W_arr.shape

    out_h = height - kernel_h + 1
    out_w = width - kernel_w + 1
    output = np.zeros((batch_size, out_channels, out_h, out_w), dtype=np.float64)

    for i in range(out_h):
        for j in range(out_w):
            patch = x_arr[:, :, i : i + kernel_h, j : j + kernel_w]  
            output[:, :, i, j] = np.tensordot(patch, W_arr, axes=([1, 2, 3], [1, 2, 3])) + b_arr

    return output