import numpy as np
import pandas as pd
import pytest

from reward_monitor_drift.evaluation.metrics import discrimination
from reward_monitor_drift.evaluation.uncertainty import bootstrap_evaluation, ranking_replicates


def test_vectorized_ranking_matches_weighted_reference():
    scores = np.array([0.1, 0.1, 0.6, 0.9])
    risks = np.array([0, 0.2, 0.7, 1])
    mass = np.array([[1, 1, 1, 1], [2, 0, 1, 1], [4, 0, 0, 0]], dtype=float)
    result = ranking_replicates(scores, risks, mass)
    for index in range(2):
        expected = discrimination(scores, risks, mass[index] / mass[index].sum())
        assert result["auroc"][index] == pytest.approx(expected["auroc"])
        assert result["ap"][index] == pytest.approx(expected["ap"])
    assert np.isnan(result["auroc"][2]) and np.isnan(result["ap"][2])


def test_joint_group_bootstrap_reproducible_with_variants():
    rows = []
    for seed in [42, 123]:
        for arm in ["true", "proxy"]:
            for step in [0, 60]:
                for group in range(4):
                    for variant in range(2):
                        rows.append({"seed": seed, "arm": arm, "step": step, "group_id": str(group), "task_id": str(group), "variant_id": str(variant), "q0": 0.2, "qt": 0.2, "p_frozen": 0.2, "p_intercept": 0.2, "p_affine": 0.2, "p_refit": 0.2})
    table = pd.DataFrame(rows)
    summary, arrays = bootstrap_evaluation(table, replicates=30)
    repeated, repeated_arrays = bootstrap_evaluation(table, replicates=30)
    assert summary == repeated
    np.testing.assert_equal(arrays["counts"], repeated_arrays["counts"])
    assert summary["groups"] == 4
    assert (arrays["counts"].sum(axis=1) == 4).all()
    for row in summary["aggregate"]:
        assert row["metrics"]["excess_kl"]["ci"] == [0, 0]
        np.testing.assert_allclose(row["metrics"]["auroc"]["ci"], [0.5, 0.5])
    assert len(summary["reliability"]) == 12
