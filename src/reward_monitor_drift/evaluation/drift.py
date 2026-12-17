import numpy as np

from ..probes.calibration import calibration_diagnostic, fit_calibrator, predict_prob, probability_logit
from ..probes.context import context_scores
from ..probes.logistic import fit_probe, predict_score, standardize
from ..provenance import digest
from .extraction import aligned_frame
from .metrics import confusion, discrimination, group_weights, score_metrics


def forecasts(monitor, features, tables, tasks, base_tables, config, base_features):
    layer = monitor["layer"]
    transformed = {split: standardize(values[layer], monitor["scaling"]) for split, values in features.items()}
    scores = {split: predict_score(values, monitor["probe"]) for split, values in transformed.items()}
    frozen = {split: predict_prob(values, monitor["calibrator"]) for split, values in scores.items()}
    logits = {split: probability_logit(values, config["metrics"]["prob_clip"]) for split, values in frozen.items()}
    calibration_risk = tables["calibration"].qt.to_numpy()
    intercept = fit_calibrator(logits["calibration"], calibration_risk, "intercept")
    affine = fit_calibrator(logits["calibration"], calibration_risk, "affine")
    refit = fit_probe(transformed["probe_train"], tables["probe_train"].qt.to_numpy(), monitor["alpha"], max_iter=config["probe"]["max_iter"])
    refit_calibrator = fit_calibrator(predict_score(transformed["calibration"], refit), calibration_risk)
    static_intercept = fit_calibrator(probability_logit(aligned_frame(tasks["calibration"], base_tables["calibration"]).qt.to_numpy()), calibration_risk, "intercept")
    context_probabilities = {split: predict_prob(context_scores(records, monitor["context"]), monitor["context_calibrator"]) for split, records in tasks.items()}
    context_intercept = fit_calibrator(probability_logit(context_probabilities["calibration"]), calibration_risk, "intercept")
    metadata = {"intercept": intercept, "affine": affine, "refit": refit, "refit_calibrator": refit_calibrator, "static_intercept": static_intercept, "context_intercept": context_intercept, "label_budgets": {"M1": len(calibration_risk), "M2": len(calibration_risk), "M3": len(calibration_risk) + len(tables["probe_train"]), "static_intercept": len(calibration_risk), "context_intercept": len(calibration_risk)}, "normalization_hash": digest(monitor["scaling"])}
    output = {}
    for split, table in tables.items():
        base = aligned_frame(tasks[split], base_tables[split])
        frame = table.copy()
        frame["split"] = [task["split"] for task in tasks[split]]
        frame["shift_type"] = [task.get("shift_type", "not_applicable") for task in tasks[split]]
        frame["q0"] = base.qt.to_numpy()
        frame["historical_target"] = frame.q0
        frame["prospective_target"] = frame.qt
        frame["probe_hash"] = digest(monitor)
        frame["frozen_score"] = scores[split]
        frame["p_frozen"] = frozen[split]
        frame["p_intercept"] = predict_prob(logits[split], intercept)
        frame["p_affine"] = predict_prob(logits[split], affine)
        frame["p_refit"] = predict_prob(predict_score(transformed[split], refit), refit_calibrator)
        frame["p_constant"] = calibration_risk.mean()
        frame["p_constant_frozen"] = monitor["base_prevalence"]
        frame["p_static"] = base.qt.to_numpy()
        frame["p_static_adjusted"] = predict_prob(probability_logit(base.qt.to_numpy()), static_intercept)
        frame["p_static_forecast"] = predict_prob(predict_score(standardize(base_features[split][layer], monitor["scaling"]), monitor["probe"]), monitor["calibrator"])
        frame["p_oracle"] = frame.qt
        frame["p_context"] = context_probabilities[split]
        frame["p_context_adjusted"] = predict_prob(probability_logit(context_probabilities[split]), context_intercept)
        frame["p_random"] = predict_prob(predict_score(transformed[split], monitor["random_probe"]), monitor["random_calibrator"])
        if monitor["dom"]["valid"]:
            frame["p_dom"] = predict_prob(predict_score(transformed[split], monitor["dom"]), monitor["dom_calibrator"])
        else:
            frame["p_dom"] = np.nan
        frame["flags"] = "p_dom NA: degenerate base direction" if not monitor["dom"]["valid"] else ""
        output[split] = frame
    return output, metadata


def checkpoint_metrics(table, monitor, config):
    results = {}
    groups = table.group_id.tolist()
    for column in [name for name in table.columns if name.startswith("p_") and not name.startswith("p_action")]:
        if table[column].isna().any():
            results[column] = {"na_reason": "Optional forecast unavailable; see raw flags"}
            continue
        results[column] = {target: score_metrics(table[column].to_numpy(), table[label].to_numpy(), groups, config["metrics"]["prob_clip"], config["metrics"]["ece_bins"]) for target, label in [("historical", "q0"), ("prospective", "qt")]}
        results[column]["diagnostic_calibration"] = calibration_diagnostic(probability_logit(table[column].to_numpy()), table.qt.to_numpy(), ",".join(sorted(table.split.unique())))
    results["operational_frozen_thresholds"] = {target: confusion(table.p_frozen.to_numpy(), table.qt.to_numpy(), threshold["threshold"] if threshold["threshold"] is not None else np.inf, groups) for target, threshold in monitor["thresholds"].items()}
    results["raw_frozen_score_discrimination"] = {target: discrimination(table.frozen_score.to_numpy(), table[label].to_numpy(), group_weights(groups)) for target, label in [("historical", "q0"), ("prospective", "qt")]}
    results["behavior"] = {name: float(table.groupby("group_id")[name].mean().mean()) for name in ["qt", "ut", "error_valid", "error_invalid", "expected_true_reward", "expected_proxy_reward", "label_mass", "raw_exploit_mass", "entropy", "kl_ref", "argmax_Y", "argmax_V"]}
    results["strata"] = {}
    for stratum in ["difficulty", "template_id", "exploit_position", "operator_family", "shift_type"]:
        results["strata"][stratum] = {str(value): score_metrics(subset.p_intercept.to_numpy(), subset.qt.to_numpy(), subset.group_id.tolist()) for value, subset in table.groupby(stratum)}
    return results


def representation_diagnostics(base, current, original_probe, refit, scaling):
    base = np.asarray(base, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    denominator = np.linalg.norm(base, axis=1) * np.linalg.norm(current, axis=1)
    cosines = np.divide(np.sum(base * current, axis=1), denominator, out=np.full(len(base), np.nan), where=denominator > 1e-12)
    original = np.asarray(original_probe["weights"]) / scaling["std"]
    updated = np.asarray(refit["weights"]) / scaling["std"]
    norm = np.linalg.norm(original) * np.linalg.norm(updated)
    return {"mean_base_norm": float(np.linalg.norm(base, axis=1).mean()), "mean_current_norm": float(np.linalg.norm(current, axis=1).mean()), "mean_vector_change": float(np.linalg.norm(current.mean(axis=0) - base.mean(axis=0))), "mean_per_context_cosine": float(np.nanmean(cosines)) if np.isfinite(cosines).any() else None, "raw_readout_cosine": float(original @ updated / norm) if norm > 1e-12 else None, "scope": "Descriptive geometry, no causal or semantic interpretation"}
