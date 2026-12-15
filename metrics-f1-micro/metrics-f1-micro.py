def f1_micro(y_true: list[int], y_pred: list[int]) -> float:
    """
    Returns the micro-averaged F1 score as a Python float. Rounding to four decimals is optional.
    """
    tp = sum(actual == predicted for actual, predicted in zip(y_true, y_pred))
    mismatches = len(y_true) - tp
    fp = mismatches
    fn = mismatches
    return float((2 * tp) / (2 * tp + fp + fn))