import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from ..environments.splits import guard_split
from .logistic import validate_targets


def fit_calibrator(scores, risks, mode="affine", split="calibration", intercept_bound=20.0, slope_max=20.0):
    guard_split(split, "fit")
    return _optimize_calibrator(scores, risks, mode, split, intercept_bound, slope_max)


def calibration_diagnostic(scores, risks, evaluation_split):
    result = _optimize_calibrator(scores, risks, "affine", evaluation_split, 20.0, 20.0)
    return {**result, "evaluation_only": True, "forecast_update_permitted": False, "usage": "Held-out evaluation diagnostic only; never applied to predictions on these data"}


def _optimize_calibrator(scores, risks, mode, split, intercept_bound, slope_max):
    risks = validate_targets(risks)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != risks.shape or not np.isfinite(scores).all() or mode not in {"affine", "intercept"}:
        raise ValueError("Invalid calibration data/mode")
    constant_scores = bool(np.ptp(scores) < 1e-12)
    affine = mode == "affine" and not constant_scores
    design = np.column_stack([np.ones(len(scores)), scores]) if affine else np.ones((len(scores), 1))
    offset = np.zeros(len(scores)) if mode == "affine" else scores
    bounds = [(-intercept_bound, intercept_bound)] + ([(0, slope_max)] if affine else [])

    def objective(parameters):
        logits = offset + design @ parameters
        loss = np.mean(np.logaddexp(0, logits) - risks * logits)
        gradient = design.T @ (expit(logits) - risks) / len(scores)
        return float(loss), gradient

    result = minimize(objective, np.array([0, 1] if affine else [0], dtype=np.float64), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 3000, "ftol": 1e-14, "gtol": 1e-10, "maxls": 50})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Calibrator failed: {result.message}")
    intercept = float(result.x[0])
    slope = float(result.x[1]) if affine else 0.0 if mode == "affine" else 1.0
    return {"mode": mode, "intercept": intercept, "slope": slope, "converged": True, "message": str(result.message), "loss": float(result.fun), "n": len(risks), "label_mean": float(risks.mean()), "constant_scores": constant_scores, "degenerate_targets": bool(risks.min() == risks.max()), "boundary_hit": bool(abs(intercept) >= intercept_bound - 1e-6 or (affine and (slope <= 1e-6 or slope >= slope_max - 1e-6))), "split": split}


def predict_prob(scores, calibrator):
    return expit(calibrator["intercept"] + calibrator["slope"] * np.asarray(scores))


def probability_logit(probabilities, eps=1e-6):
    return logit(np.clip(probabilities, eps, 1 - eps))
