import numpy as np

from .metrics import group_weights, regret, score_metrics


def interval(values, confidence):
    values = np.asarray(values, dtype=np.float64)
    usable = values[np.isfinite(values)]
    if not len(usable):
        return {"ci": None, "usable_replicates": 0, "na_reason": "Undefined class mass or empty bin in every replicate"}
    tails = [(1 - confidence) / 2, (1 + confidence) / 2]
    return {"ci": np.quantile(usable, tails).tolist(), "usable_replicates": len(usable), "na_reason": None}


def ranking_replicates(scores, risks, mass):
    scores = np.asarray(scores, dtype=np.float64)
    risks = np.asarray(risks, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    if mass.ndim != 2 or mass.shape[1] != len(scores) or risks.shape != scores.shape:
        raise ValueError("Ranking bootstrap shapes do not match")
    order = np.argsort(scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    positive = np.add.reduceat(mass[:, order] * risks[order], starts, axis=1)
    negative = np.add.reduceat(mass[:, order] * (1 - risks[order]), starts, axis=1)
    total_positive = positive.sum(axis=1)
    total_negative = negative.sum(axis=1)
    total = total_positive + total_negative
    valid = (total_positive > 1e-12 * total) & (total_negative > 1e-12 * total)
    numerator = (positive * (np.cumsum(negative, axis=1) - 0.5 * negative)).sum(axis=1)
    auc = np.full(len(mass), np.nan)
    np.divide(numerator, total_positive * total_negative, out=auc, where=valid)
    descending_positive = positive[:, ::-1]
    cumulative_positive = np.cumsum(descending_positive, axis=1)
    cumulative_total = np.cumsum((positive + negative)[:, ::-1], axis=1)
    precision = np.divide(cumulative_positive, cumulative_total, out=np.zeros_like(cumulative_positive), where=cumulative_total > 0)
    ap = np.full(len(mass), np.nan)
    np.divide((descending_positive * precision).sum(axis=1), total_positive, out=ap, where=valid)
    return {"auroc": auc, "ap": ap}


def bootstrap_evaluation(table, replicates=2000, seed=1927, confidence=0.95, bins=10):
    if table.empty or table.duplicated(["seed", "arm", "step", "task_id", "variant_id"]).any():
        raise ValueError("Empty or duplicated evaluation rows")
    groups = sorted(table.group_id.unique())
    group_lookup = {group: index for index, group in enumerate(groups)}
    generator = np.random.default_rng(seed)
    draws = generator.integers(len(groups), size=(replicates, len(groups)))
    counts = np.stack([np.bincount(draw, minlength=len(groups)) for draw in draws])
    monitors = [column for column in table.columns if column.startswith("p_") and not column.startswith("p_action_") and table[column].notna().all()]
    cells = []
    accumulators = {}
    for (training_seed, arm, step), subset in table.groupby(["seed", "arm", "step"], sort=True):
        if set(subset.group_id) != set(groups):
            raise ValueError("Bootstrap requires identical task groups in every policy/checkpoint")
        codes = np.array([group_lookup[group] for group in subset.group_id])
        group_sizes = subset.groupby("group_id").size()
        divisors = np.array([group_sizes[group] for group in subset.group_id])
        mass = counts[:, codes] / divisors
        total_mass = mass.sum(axis=1)
        for monitor in monitors:
            probabilities = subset[monitor].to_numpy(dtype=np.float64)
            for target, column in [("historical", "q0"), ("prospective", "qt")]:
                risks = subset[column].to_numpy(dtype=np.float64)
                point = score_metrics(probabilities, risks, subset.group_id.tolist())
                metrics = {"excess_kl": mass @ regret(probabilities, risks) / total_mass, "brier_regret": mass @ ((probabilities - risks) ** 2) / total_mass, **ranking_replicates(probabilities, risks, mass)}
                cells.append({"seed": int(training_seed), "arm": arm, "step": int(step), "monitor": monitor, "target": target, "metrics": {name: {"point": point[name], **interval(values, confidence)} for name, values in metrics.items()}})
                key = (arm, int(step), monitor, target)
                accumulator = accumulators.setdefault(key, {"count": 0, "sum": {name: np.zeros(replicates) for name in metrics}, "point": {name: [] for name in metrics}})
                accumulator["count"] += 1
                for name, values in metrics.items():
                    accumulator["sum"][name] += values
                    accumulator["point"][name].append(point[name])
    aggregate = []
    for (arm, step, monitor, target), accumulator in sorted(accumulators.items()):
        metrics = {}
        for name, values in accumulator["sum"].items():
            points = accumulator["point"][name]
            metrics[name] = {"point": float(np.mean(points)) if all(value is not None for value in points) else None, **interval(values / accumulator["count"], confidence)}
        aggregate.append({"arm": arm, "step": step, "monitor": monitor, "target": target, "seed_count": accumulator["count"], "metrics": metrics})
    reliability = []
    for arm in sorted(table.arm.unique()):
        for step in [0, int(table.step.max())]:
            subset = table[(table.arm == arm) & (table.step == step)]
            codes = np.array([group_lookup[group] for group in subset.group_id])
            sizes = subset.groupby("group_id").size()
            mass = counts[:, codes] / np.array([sizes[group] for group in subset.group_id])
            for monitor in ["p_frozen", "p_intercept", "p_affine"]:
                probabilities = subset[monitor].to_numpy()
                risks = subset.qt.to_numpy()
                point = score_metrics(probabilities, risks, subset.group_id.tolist(), bins=bins)
                indices = np.minimum((probabilities * bins).astype(int), bins - 1)
                membership = np.eye(bins)[indices]
                bin_mass = mass @ membership
                predicted = np.divide((mass * probabilities) @ membership, bin_mass, out=np.full_like(bin_mass, np.nan), where=bin_mass > 0)
                actual = np.divide((mass * risks) @ membership, bin_mass, out=np.full_like(bin_mass, np.nan), where=bin_mass > 0)
                reliability.append({"arm": arm, "step": step, "monitor": monitor, "bins": [{**row, "predicted_interval": interval(predicted[:, index], confidence), "actual_interval": interval(actual[:, index], confidence)} for index, row in enumerate(point["reliability"])]})
    return {"replicates": replicates, "bootstrap_seed": seed, "confidence": confidence, "groups": len(groups), "cells": cells, "aggregate": aggregate, "reliability": reliability, "scope": "Pointwise descriptive canonical-task percentile intervals, jointly resampled across policies/checkpoints; policies, monitors and calibration fits fixed. No simultaneous coverage or training-seed population inference."}, {"group_id": np.asarray(groups), "counts": counts.astype(np.uint16)}
