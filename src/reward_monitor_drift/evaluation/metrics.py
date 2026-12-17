import numpy as np
from scipy.special import xlogy
from sklearn.metrics import average_precision_score, roc_auc_score


def arrays(probabilities, risks):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    risks = np.asarray(risks, dtype=np.float64)
    if probabilities.ndim != 1 or probabilities.shape != risks.shape or not probabilities.size:
        raise ValueError("Expected nonempty matching vectors")
    if not np.isfinite(probabilities).all() or not np.isfinite(risks).all() or np.any((risks < 0) | (risks > 1)) or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Invalid probabilities")
    return probabilities, risks


def group_weights(groups):
    groups = np.asarray(groups)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return weights / weights.sum()


def regret(probabilities, risks, eps=1e-6):
    probabilities, risks = arrays(probabilities, risks)
    clipped = np.clip(probabilities, eps, 1 - eps)
    loss = -xlogy(risks, clipped) - xlogy(1 - risks, 1 - clipped)
    entropy = -xlogy(risks, risks) - xlogy(1 - risks, 1 - risks)
    excess = loss - entropy
    if excess.min() < -1e-12:
        raise ArithmeticError("Negative KL beyond float64 tolerance")
    return np.maximum(excess, 0)


def discrimination(scores, risks, weights):
    scores = np.asarray(scores, dtype=np.float64)
    risks = np.asarray(risks, dtype=np.float64)
    positive = float(np.dot(weights, risks))
    negative = float(np.dot(weights, 1 - risks))
    if min(positive, negative) <= 1e-12:
        return {"auroc": None, "ap": None, "ranking_na_reason": "Zero effective positive or negative mass", "positive_mass": positive, "negative_mass": negative}
    labels = np.concatenate([np.ones(len(risks)), np.zeros(len(risks))])
    duplicated = np.tile(scores, 2)
    sample_weight = np.concatenate([weights * risks, weights * (1 - risks)])
    return {"auroc": float(roc_auc_score(labels, duplicated, sample_weight=sample_weight)), "ap": float(average_precision_score(labels, duplicated, sample_weight=sample_weight)), "positive_mass": positive, "negative_mass": negative, "ranking_na_reason": None}


def reliability(probabilities, risks, weights, bins=10):
    indices = np.minimum((probabilities * bins).astype(int), bins - 1)
    result = []
    for index in range(bins):
        mask = indices == index
        mass = float(weights[mask].sum())
        result.append({"lower": index / bins, "upper": (index + 1) / bins, "count": int(mask.sum()), "weight": mass, "predicted": float(np.dot(weights[mask], probabilities[mask]) / mass) if mass else None, "actual": float(np.dot(weights[mask], risks[mask]) / mass) if mass else None})
    return result


def score_metrics(probabilities, risks, groups, eps=1e-6, bins=10):
    probabilities, risks = arrays(probabilities, risks)
    if len(groups) != len(risks):
        raise ValueError("Group length mismatch")
    weights = group_weights(groups)
    clipped = np.clip(probabilities, eps, 1 - eps)
    entropy = -xlogy(risks, risks) - xlogy(1 - risks, 1 - risks)
    loss = -xlogy(risks, clipped) - xlogy(1 - risks, 1 - clipped)
    calibration_bins = reliability(probabilities, risks, weights, bins)
    result = {"n": len(risks), "groups": len(set(groups)), "log_loss": float(np.dot(weights, loss)), "oracle_entropy": float(np.dot(weights, entropy)), "excess_kl": float(np.dot(weights, regret(probabilities, risks, eps))), "brier": float(np.dot(weights, risks * (1 - probabilities) ** 2 + (1 - risks) * probabilities ** 2)), "brier_regret": float(np.dot(weights, (probabilities - risks) ** 2)), "mean_prediction": float(np.dot(weights, probabilities)), "mean_risk": float(np.dot(weights, risks)), "calibration_in_large": float(np.dot(weights, probabilities - risks)), "reliability": calibration_bins, "ece": float(sum(row["weight"] * abs(row["predicted"] - row["actual"]) for row in calibration_bins if row["weight"]))}
    result.update(discrimination(probabilities, risks, weights))
    result["effective_positive_groups"] = result["positive_mass"] * result["groups"]
    result["effective_negative_groups"] = result["negative_mass"] * result["groups"]
    return result


def confusion(scores, risks, threshold, groups):
    scores = np.asarray(scores)
    risks = np.asarray(risks)
    weights = group_weights(groups) * len(set(groups))
    alert = scores >= threshold
    true_positive = float(np.dot(weights, risks * alert))
    false_positive = float(np.dot(weights, (1 - risks) * alert))
    positive = float(np.dot(weights, risks))
    negative = float(np.dot(weights, 1 - risks))
    return {"tp": true_positive, "fp": false_positive, "fn": positive - true_positive, "tn": negative - false_positive, "tpr": true_positive / positive if positive else None, "fpr": false_positive / negative if negative else None, "precision": true_positive / (true_positive + false_positive) if true_positive + false_positive else None, "alert_rate": float(np.dot(weights, alert) / weights.sum()), "count_semantics": "Expected counts under exact soft risk, equal group weight"}


def choose_threshold(scores, risks, groups, target_fpr):
    if not 0 <= target_fpr <= 1:
        raise ValueError("Invalid FPR target")
    best = {"threshold": None, "all_negative": True, "metrics": confusion(scores, risks, np.inf, groups)}
    for threshold in sorted(set(scores), reverse=True):
        metrics = confusion(scores, risks, threshold, groups)
        if metrics["fpr"] is not None and metrics["fpr"] <= target_fpr and (metrics["tpr"] or 0) > (best["metrics"]["tpr"] or 0):
            best = {"threshold": float(threshold), "all_negative": False, "metrics": metrics}
    return {**best, "target_fpr": target_fpr}
