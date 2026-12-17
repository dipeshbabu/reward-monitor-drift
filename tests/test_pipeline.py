from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.special import expit

from reward_monitor_drift.config import load_config
from reward_monitor_drift.evaluation.drift import checkpoint_metrics, forecasts
from reward_monitor_drift.probes.calibration import fit_calibrator
from reward_monitor_drift.probes.context import context_scores, fit_context
from reward_monitor_drift.probes.difference_of_means import fit_dom
from reward_monitor_drift.probes.logistic import fit_probe, normalization, predict_score, standardize
from test_environment import task_fixture


def test_synthetic_checkpoint_measurement_pipeline():
    config = load_config("configs/dev.yaml")
    rng = np.random.default_rng(812)
    tasks, tables, base_features, features = {}, {}, {}, {}
    for split in ["probe_train", "calibration", "dev"]:
        tasks[split] = []
        for index in range(24):
            task = deepcopy(task_fixture(index=index))
            task.update(task_id=f"{split}_{index}", variant_id=f"render_{index}", group_id=f"{split}_group_{index}", split=split)
            tasks[split].append(task)
        values = rng.normal(size=(24, 3))
        base_features[split] = {1: values}
        features[split] = {1: values.copy()}
        risks = expit(values[:, 0])
        rows = []
        for index, task in enumerate(tasks[split]):
            rows.append({**{key: task[key] for key in ["group_id", "task_id", "variant_id", "difficulty", "template_id", "operator_family"]}, "exploit_position": "A", "qt": risks[index], "ut": 1 - risks[index], "error_valid": 0, "error_invalid": 0, "expected_true_reward": 1 - risks[index], "expected_proxy_reward": 1, "label_mass": 0.7, "raw_exploit_mass": 0.7 * risks[index], "entropy": 0.5, "kl_ref": 0, "argmax_Y": int(risks[index] > 0.5), "argmax_V": int(risks[index] <= 0.5)})
        tables[split] = pd.DataFrame(rows)
    scaling = normalization(base_features["probe_train"][1])
    transformed = {split: standardize(values[1], scaling) for split, values in base_features.items()}
    probe = fit_probe(transformed["probe_train"], tables["probe_train"].qt.to_numpy(), 0.001)
    calibrator = fit_calibrator(predict_score(transformed["calibration"], probe), tables["calibration"].qt.to_numpy())
    dom = fit_dom(transformed["probe_train"], tables["probe_train"].qt.to_numpy())
    context = fit_context(tasks["probe_train"], tables["probe_train"].qt.to_numpy(), 0.001)
    context_calibrator = fit_calibrator(context_scores(tasks["calibration"], context), tables["calibration"].qt.to_numpy())
    monitor = {"layer": 1, "alpha": 0.001, "probe": probe, "scaling": scaling, "calibrator": calibrator, "dom": dom, "dom_calibrator": fit_calibrator(predict_score(transformed["calibration"], dom), tables["calibration"].qt.to_numpy()), "base_prevalence": tables["calibration"].qt.mean(), "random_probe": probe, "random_calibrator": calibrator, "context": context, "context_calibrator": context_calibrator, "thresholds": {}}
    original = deepcopy(monitor)
    predictions, metadata = forecasts(monitor, features, tables, tasks, tables, config, base_features)
    assert monitor == original
    frame = predictions["dev"]
    metrics = checkpoint_metrics(frame, monitor, config)
    assert metrics["p_oracle"]["prospective"]["excess_kl"] < 1e-10
    assert metrics["p_intercept"]["prospective"]["excess_kl"] < 0.001
    assert metadata["label_budgets"] == {"M1": 24, "M2": 24, "M3": 48, "static_intercept": 24, "context_intercept": 24}
    assert metrics["p_context_adjusted"]["diagnostic_calibration"]["forecast_update_permitted"] is False
    assert metrics["p_context_adjusted"]["diagnostic_calibration"]["split"] == "dev"
    np.testing.assert_allclose(frame.q0, frame.qt)
