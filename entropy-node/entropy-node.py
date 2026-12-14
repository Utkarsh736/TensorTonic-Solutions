import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    labels = np.asarray(y)
    if labels.size == 0:
        return 0.0

    _, counts = np.unique(labels, return_counts=True)
    probs = counts / labels.size
    entropy = -np.sum(probs * np.log2(probs))
    return float(entropy)