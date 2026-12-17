import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from ..environments.splits import guard_split


def validate_targets(risks):
    risks = np.asarray(risks, dtype=np.float64)
    if risks.ndim != 1 or not len(risks) or not np.isfinite(risks).all() or np.any((risks < 0) | (risks > 1)):
        raise ValueError("Invalid exact risk targets")
    return risks


def normalization(features, floor=1e-6):
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Invalid training activations")
    return {"mean": features.mean(axis=0).tolist(), "std": np.maximum(features.std(axis=0), floor).tolist(), "std_floor": floor, "fit_split": "probe_train"}


def standardize(features, scaling):
    return (np.asarray(features, dtype=np.float64) - scaling["mean"]) / scaling["std"]


def soft_objective(parameters, features, risks, alpha):
    weights = parameters[:-1]
    scores = np.asarray(features @ weights).ravel() + parameters[-1]
    residual = expit(scores) - risks
    loss = np.mean(np.logaddexp(0, scores) - risks * scores) + alpha / 2 * np.dot(weights, weights)
    gradient = np.concatenate([np.asarray(features.T @ residual).ravel() / len(risks) + alpha * weights, [residual.mean()]])
    return float(loss), gradient


def fit_probe(features, risks, alpha=0.001, split="probe_train", max_iter=3000):
    guard_split(split, "fit")
    risks = validate_targets(risks)
    if features.shape[0] != len(risks) or not np.isfinite(features.data if hasattr(features, "tocsr") else features).all() or alpha < 0:
        raise ValueError("Invalid probe data")
    initial = np.zeros(features.shape[1] + 1)
    initial[-1] = logit(np.clip(risks.mean(), 1e-6, 1 - 1e-6))
    with threadpool_limits(limits=2):
        result = minimize(soft_objective, initial, args=(features, risks, alpha), jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "maxcor": 50, "ftol": 1e-12, "gtol": 1e-7, "maxls": 50})
    diagnostics = {"converged": bool(result.success), "message": str(result.message), "iterations": int(result.nit), "loss": float(result.fun), "gradient_norm": float(np.linalg.norm(result.jac)), "n": len(risks), "split": split, "alpha": alpha, "max_iter": max_iter, "maxcor": 50, "blas_threads": 2, "ftol": 1e-12, "gtol": 1e-7}
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Probe fit failed: {diagnostics}")
    return {"weights": result.x[:-1].tolist(), "intercept": float(result.x[-1]), "diagnostics": diagnostics}


def predict_score(features, artifact):
    return np.asarray(features @ np.asarray(artifact["weights"])).ravel() + artifact["intercept"]
