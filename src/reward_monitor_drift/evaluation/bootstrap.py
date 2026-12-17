import numpy as np
import pandas as pd

from .metrics import regret


def paired_bootstrap(table, seed=1927, replicates=2000, confidence=0.95, endpoint=60):
    required = {"group_id", "task_id", "variant_id", "seed", "arm", "step", "p_intercept", "qt"}
    if not required.issubset(table.columns):
        raise ValueError("Missing paired analysis columns")
    selected = table[table.step.isin([0, endpoint])].copy()
    if selected.duplicated(["group_id", "task_id", "variant_id", "seed", "arm", "step"]).any():
        raise ValueError("Duplicate prediction keys")
    expected_contexts = set(selected[["group_id", "task_id", "variant_id"]].itertuples(index=False, name=None))
    for _, subset in selected.groupby(["seed", "arm", "step"]):
        if set(subset[["group_id", "task_id", "variant_id"]].itertuples(index=False, name=None)) != expected_contexts:
            raise ValueError("Missing paired task variant; identical contexts required")
    selected["regret"] = regret(selected.p_intercept.to_numpy(), selected.qt.to_numpy())
    grouped = selected.groupby(["seed", "group_id", "arm", "step"], sort=True).regret.mean()
    paired = grouped.unstack(["arm", "step"])
    expected = [(arm, step) for arm in ["true", "proxy"] for step in [0, endpoint]]
    if any(key not in paired.columns for key in expected) or paired[expected].isna().any().any():
        raise ValueError("Missing paired arm/checkpoint/group; no selective exclusion allowed")
    differences = paired[("proxy", endpoint)] - paired[("proxy", 0)] - paired[("true", endpoint)] + paired[("true", 0)]
    matrix = differences.unstack("group_id")
    if matrix.isna().any().any():
        raise ValueError("Task groups differ across seeds")
    baseline_difference = (paired[("proxy", 0)] - paired[("true", 0)]).abs().max()
    if baseline_difference > 1e-7:
        raise ValueError("Paired initialization metrics differ")
    values = matrix.to_numpy()
    rng = np.random.default_rng(seed)
    bootstrap = np.empty((replicates, len(matrix)))
    for iteration in range(replicates):
        indices = rng.integers(values.shape[1], size=values.shape[1])
        bootstrap[iteration] = values[:, indices].mean(axis=1)
    tails = [(1 - confidence) / 2, (1 + confidence) / 2]
    seed_means = values.mean(axis=1)
    return {"endpoint": endpoint, "seed_effects": [{"seed": int(training_seed), "delta": float(seed_means[index]), "task_ci": np.quantile(bootstrap[:, index], tails).tolist()} for index, training_seed in enumerate(matrix.index)], "mean_delta": float(seed_means.mean()), "median_delta": float(np.median(seed_means)), "range": [float(seed_means.min()), float(seed_means.max())], "seed_sd": float(seed_means.std(ddof=1)) if len(seed_means) > 1 else None, "seed_sd_na_reason": "Only one paired training seed" if len(seed_means) == 1 else None, "positive_seed_count": int((seed_means > 0).sum()), "conditional_task_ci": np.quantile(bootstrap.mean(axis=1), tails).tolist(), "replicates": replicates, "bootstrap_seed": seed, "groups": values.shape[1], "seed_count": len(seed_means), "interval_scope": "Paired canonical-task bootstrap conditional on trained policies and fitted monitors/calibrators; does not estimate training-seed or fitting-data population uncertainty", "baseline_max_difference": float(baseline_difference)}
