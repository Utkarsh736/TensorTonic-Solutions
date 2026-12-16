import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    labels = np.asarray(y_true, dtype=np.intp)
    probs = np.asarray(y_pred, dtype=np.float64)

    row_indices = np.arange(probs.shape[0])
    target_probs = probs[row_indices, labels]
    loss = -np.mean(np.log(target_probs))
    return float(loss)