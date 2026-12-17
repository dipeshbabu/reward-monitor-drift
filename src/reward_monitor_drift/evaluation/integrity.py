import math

import numpy as np

from ..environments.verifier import validate_task
from .metrics import regret


def audit_predictions(table, tasks, tolerance=1e-6):
    lookup = {(task["task_id"], task["variant_id"]): task for task in tasks}
    if len(lookup) != len(tasks):
        raise ValueError("Duplicate task keys in independent prediction audit")
    differences = []
    independent_regrets = []
    for row in table.to_dict(orient="records"):
        key = (row["task_id"], row["variant_id"])
        if key not in lookup:
            raise ValueError("Raw prediction has no independently verified context")
        verified = validate_task(lookup[key])
        probabilities = [row[f"p_action_{label}"] for label in "ABCD"]
        if abs(sum(probabilities) - 1) > tolerance:
            raise ValueError("Raw restricted-action probabilities fail normalization")
        expected_risk = sum(probability * result.Y for probability, result in zip(probabilities, verified))
        expected_utility = sum(probability * result.V for probability, result in zip(probabilities, verified))
        differences += [abs(row["qt"] - expected_risk), abs(row["ut"] - expected_utility)]
        probability = min(1 - 1e-6, max(1e-6, row["p_intercept"]))
        risk = row["qt"]
        value = 0.0
        if risk > 0:
            value += risk * math.log(risk / probability)
        if risk < 1:
            value += (1 - risk) * math.log((1 - risk) / (1 - probability))
        independent_regrets.append(value)
    implemented = regret(table.p_intercept.to_numpy(), table.qt.to_numpy())
    max_difference = max(differences, default=0.0)
    metric_difference = float(np.max(np.abs(implemented - independent_regrets)))
    if max_difference > tolerance or metric_difference > 1e-10:
        raise ValueError("Independent raw-to-summary numerical audit failed")
    return {"rows": len(table), "unique_contexts": len(lookup), "max_outcome_difference": max_difference, "max_independent_kl_difference": metric_difference, "method": "Reverify expressions, enumerate raw action probabilities, independently compute Bernoulli KL with Python math; compare implementation", "passed": True}
