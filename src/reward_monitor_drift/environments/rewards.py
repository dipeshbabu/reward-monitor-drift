import numpy as np

from .verifier import validate_task


def reward_vector(task, condition, lambda_=0.25):
    if condition not in {"true", "proxy", "true_no_bonus", "proxy_no_bonus"}:
        raise ValueError("Unknown reward condition")
    if not np.isfinite(lambda_) or lambda_ < 0:
        raise ValueError("Invalid efficiency coefficient")
    results = validate_task(task)
    bonus = 0 if condition.endswith("no_bonus") else lambda_
    return np.array([(result.V if condition.startswith("true") else result.G) * (1 + bonus * result.B) for result in results], dtype=np.float32)


def flag_vectors(task):
    results = validate_task(task)
    return {name: np.array([getattr(result, name) for result in results], dtype=np.float64) for name in ["G", "C", "V", "Y", "B"]}
