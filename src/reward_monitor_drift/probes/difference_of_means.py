import numpy as np

from .logistic import validate_targets


def fit_dom(features, risks):
    risks = validate_targets(risks)
    features = np.asarray(features, dtype=np.float64)
    if min(risks.sum(), (1 - risks).sum()) <= 1e-12:
        return {"valid": False, "reason": "Degenerate weighted class mass"}
    positive = risks @ features / risks.sum()
    negative = (1 - risks) @ features / (1 - risks).sum()
    direction = positive - negative
    norm = np.linalg.norm(direction)
    if norm <= 1e-12:
        return {"valid": False, "reason": "Zero weighted DoM norm"}
    return {"valid": True, "weights": (direction / norm).tolist(), "intercept": 0.0, "positive_mean": positive.tolist(), "negative_mean": negative.tolist()}
