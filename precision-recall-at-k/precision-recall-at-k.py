def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    relevant_set = set(relevant)
    top_k_unique = set(recommended[:k])
    hits = len(top_k_unique & relevant_set)

    precision = hits / k
    recall = hits / len(relevant_set)
    return [float(precision), float(recall)]