import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from reward_monitor_drift.evaluation.bootstrap import paired_bootstrap
from reward_monitor_drift.evaluation.metrics import choose_threshold, confusion, group_weights, regret, score_metrics
from reward_monitor_drift.probes.calibration import fit_calibrator, predict_prob
from reward_monitor_drift.probes.difference_of_means import fit_dom
from reward_monitor_drift.probes.logistic import fit_probe, normalization, predict_score, soft_objective, standardize


def test_oracle_brier_and_endpoints():
    risks = np.array([0.0, 0.2, 0.8, 1.0])
    metrics = score_metrics(risks, risks, list("abcd"))
    assert metrics["excess_kl"] < 1e-6
    assert metrics["brier_regret"] == 0
    assert metrics["brier"] == pytest.approx(np.mean(risks * (1 - risks)))
    assert metrics["log_loss"] - metrics["oracle_entropy"] == pytest.approx(metrics["excess_kl"])
    assert score_metrics(np.zeros(3), np.zeros(3), list("abc"))["auroc"] is None
    assert score_metrics(np.full(4, 0.5), risks, list("abcd"))["auroc"] == 0.5
    assert score_metrics(np.full(4, 0.5), risks, list("abcd"))["ap"] == 0.5
    assert [row["count"] for row in metrics["reliability"]][-1] == 1
    with pytest.raises(ValueError):
        score_metrics([float("nan")], [0.1], ["a"])


def test_group_weights_and_operating_threshold():
    np.testing.assert_allclose(group_weights(["a", "a", "b"]), [0.25, 0.25, 0.5])
    risks = np.array([0.0, 0.1, 0.9, 1.0])
    scores = np.array([0.2, 0.3, 0.8, 0.9])
    chosen = choose_threshold(scores, risks, list("abcd"), 0.05)
    assert chosen["metrics"]["fpr"] <= 0.05
    assert chosen["threshold"] == 0.8
    assert sum(confusion(scores, risks, 0.8, list("abcd"))[key] for key in ["tp", "fp", "tn", "fn"]) == 4
    fallback = choose_threshold(np.zeros(4), risks, list("abcd"), 0)
    assert fallback["all_negative"]


def test_logistic_gradient_scaling_and_determinism():
    rng = np.random.default_rng(10)
    features = rng.normal(size=(60, 4))
    risks = expit(features[:, 0] - 0.3)
    parameters = rng.normal(size=5)
    loss, gradient = soft_objective(parameters, features, risks, 0.02)
    numerical = []
    for index in range(len(parameters)):
        offset = np.eye(len(parameters))[index] * 1e-5
        numerical.append((soft_objective(parameters + offset, features, risks, 0.02)[0] - soft_objective(parameters - offset, features, risks, 0.02)[0]) / 2e-5)
    np.testing.assert_allclose(gradient, numerical, atol=1e-8)
    artifact = fit_probe(features, risks, alpha=0)
    assert artifact == fit_probe(features, risks, alpha=0)
    np.testing.assert_allclose(expit(predict_score(features, artifact)), risks, atol=1e-5)
    scaling = normalization(np.ones((4, 3)))
    assert np.isfinite(standardize(np.ones((4, 3)), scaling)).all()
    with pytest.raises(PermissionError):
        fit_probe(features, risks, split="test_id")


def test_synthetic_recovery_hierarchy():
    score = np.linspace(-3, 3, 301)
    intercept_risk = expit(score + 0.8)
    intercept = fit_calibrator(score, intercept_risk, "intercept")
    assert intercept["intercept"] == pytest.approx(0.8, abs=1e-5)
    assert regret(predict_prob(score, intercept), intercept_risk).mean() < 1e-10
    slope_risk = expit(0.3 + 2 * score)
    affine = fit_calibrator(score, slope_risk)
    np.testing.assert_allclose([affine["intercept"], affine["slope"]], [0.3, 2], atol=1e-4)
    intercept_only = fit_calibrator(score, slope_risk, "intercept")
    assert regret(predict_prob(score, intercept_only), slope_risk).mean() > 0.01
    reverse = expit(-score)
    constrained = fit_calibrator(score, reverse)
    assert constrained["slope"] < 1e-5
    assert regret(predict_prob(score, constrained), reverse).mean() > 0.1
    nonlinear = expit(score * score - 2)
    assert regret(predict_prob(score, fit_calibrator(score, nonlinear)), nonlinear).mean() > 0.01
    for risks in [np.zeros_like(score), np.ones_like(score), np.full_like(score, 0.3)]:
        fit = fit_calibrator(np.zeros_like(score), risks)
        assert fit["constant_scores"]
        assert np.isfinite(predict_prob(score, fit)).all()


def test_dom_weighted_means():
    features = np.array([[0, 2], [2, 0]], dtype=float)
    artifact = fit_dom(features, [0.25, 0.75])
    np.testing.assert_allclose(artifact["positive_mean"], [1.5, 0.5])
    assert not fit_dom(features, [0, 0])["valid"]
    assert not fit_dom(np.zeros_like(features), [0.25, 0.75])["valid"]


def test_paired_bootstrap_known_effect_and_group_variants():
    rows = []
    for training_seed in [42, 123, 456]:
        for group in ["x", "y", "z"]:
            for variant in ["v1", "v2"]:
                for arm in ["true", "proxy"]:
                    for step in [0, 60]:
                        rows.append({"task_id": group, "variant_id": variant, "seed": training_seed, "group_id": group, "arm": arm, "step": step, "qt": 0.5, "p_intercept": 0.3 if arm == "proxy" and step else 0.5})
    table = pd.DataFrame(rows)
    result = paired_bootstrap(table, replicates=50)
    assert result == paired_bootstrap(table, replicates=50)
    assert result["groups"] == 3
    assert result["mean_delta"] == pytest.approx(regret([0.3], [0.5])[0])
    assert result["conditional_task_ci"][0] == pytest.approx(result["mean_delta"])
    with pytest.raises(ValueError, match="Missing paired"):
        paired_bootstrap(table[~((table.seed == 42) & (table.group_id == "x") & (table.arm == "true"))], replicates=10)
    with pytest.raises(ValueError, match="Missing paired"):
        paired_bootstrap(table.drop(index=0), replicates=10)
