import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T_arr = np.asarray(T, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)

    is_single = pts.ndim == 1
    if is_single:
        pts = pts[np.newaxis, :] 

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    pts_h = np.hstack([pts, ones])

    transformed = (pts_h @ T_arr.T)[:, :3]

    return transformed[0] if is_single else transformed