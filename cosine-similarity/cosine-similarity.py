import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    
    dot = np.dot(a,b)
    norm = np.linalg.norm(a)*np.linalg.norm(b)

    if norm==0: return 0.0

    out = dot/norm

    return float(out)
    