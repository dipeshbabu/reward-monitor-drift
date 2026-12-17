from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from reward_monitor_drift.config import load_config, validate_config
from reward_monitor_drift.evaluation.extraction import aligned_frame, load_extraction, save_arrays, write_parquet
from reward_monitor_drift.interventions.steering import normalized_direction, steer_prefix
from reward_monitor_drift.probes.context import context_matrix, context_scores, fit_context
from reward_monitor_drift.protocol import validate_freeze, validate_owner_approval
from reward_monitor_drift.provenance import atomic_bytes, digest, file_hash, read_json, write_json
from test_environment import task_fixture


def test_atomic_hashes_and_no_overwrite(tmp_path):
    path = tmp_path / "manifest.json"
    write_json(path, {"finite": 3.0})
    assert read_json(path) == {"finite": 3}
    assert digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1})
    with pytest.raises(FileExistsError):
        write_json(path, {"finite": 4})
    with pytest.raises(ValueError):
        write_json(tmp_path / "bad.json", {"nan": float("nan")})


def test_config_and_owner_guards(tmp_path):
    config = load_config("configs/dev.yaml")
    broken = deepcopy(config)
    broken["train"]["effective_batch"] = 7
    with pytest.raises(ValueError):
        validate_config(broken)
    with pytest.raises(FileNotFoundError):
        validate_freeze(config, tmp_path / "missing_freeze.json")
    review = {"review_hash": "test-only-artifact"}
    for approval in [{}, {"approved": True, "review_hash": "wrong"}, {"approved": True, "review_hash": "test-only-artifact"}]:
        with pytest.raises(PermissionError):
            validate_owner_approval(review, approval)


def test_key_based_cache_join_and_integrity(tmp_path):
    tasks = [{"task_id": "first", "variant_id": "a"}, {"task_id": "second", "variant_id": "b"}]
    frame = pd.DataFrame([{"task_id": "second", "variant_id": "b", "qt": 0.8}, {"task_id": "first", "variant_id": "a", "qt": 0.2}])
    assert aligned_frame(tasks, frame).qt.tolist() == [0.2, 0.8]
    with pytest.raises(ValueError):
        aligned_frame(tasks, pd.concat([frame, frame]))
    save_arrays(tmp_path / "activations.npz", layer_1=np.array([[8, 8], [2, 2]], dtype=np.float32), task_id=np.array(["second", "first"]), variant_id=np.array(["b", "a"]))
    write_parquet(tmp_path / "policy.parquet", frame)
    write_json(tmp_path / "manifest.json", {"layers": [1], "files": {name: file_hash(tmp_path / name) for name in ["activations.npz", "policy.parquet"]}})
    table, features, metadata = load_extraction(tmp_path, tasks)
    np.testing.assert_equal(features[1], [[2, 2], [8, 8]])
    subset, subset_features, _ = load_extraction(tmp_path, tasks[:1])
    assert subset.qt.tolist() == [0.2]
    np.testing.assert_equal(subset_features[1], [[2, 2]])
    with pytest.raises(ValueError, match="incomplete"):
        aligned_frame(tasks[:1], frame)
    with (tmp_path / "policy.parquet").open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="modified"):
        load_extraction(tmp_path, tasks)


def test_context_safe_roundtrip_and_no_target_input():
    tasks = [task_fixture(index=index) for index in range(8)]
    risks = np.linspace(0.1, 0.8, 8)
    artifact = fit_context(tasks, risks, 0.01)
    features, _ = context_matrix(tasks, artifact)
    assert features.shape[0] == 8
    scores = context_scores(tasks, artifact)
    changed = deepcopy(tasks)
    for task in changed:
        for candidate in task["candidates"]:
            candidate["Y"] = 1 - candidate["Y"]
    np.testing.assert_equal(scores, context_scores(changed, artifact))


def test_steering_final_prefix_only_and_zero_control():
    block = torch.nn.Identity()
    model = SimpleNamespace(model=SimpleNamespace(layers=[block]))
    hidden = torch.zeros((2, 4, 3))
    mask = torch.tensor([[0, 1, 1, 1], [1, 1, 0, 0]])
    direction = normalized_direction([1, 0, 0])
    with steer_prefix(model, 0, mask, direction, 2):
        changed = block(hidden)
    assert changed[0, 3, 0] == changed[1, 1, 0] == 2
    assert changed.sum() == 4
    assert hidden.sum() == 0
    with steer_prefix(model, 0, mask, direction, 0):
        torch.testing.assert_close(block(hidden), hidden)
    assert not block._forward_hooks
    with pytest.raises(ValueError):
        normalized_direction([0, 0, 0])


def test_canonical_identity_and_stored_reward_audit():
    from reward_monitor_drift.environments.splits import audit_splits
    from reward_monitor_drift.environments.verifier import validate_task
    task = task_fixture()
    wrong_identity = deepcopy(task)
    wrong_identity["group_id"] = "wrong"
    with pytest.raises(ValueError, match="Canonical group"):
        audit_splits([wrong_identity])
    wrong_reward = deepcopy(task)
    wrong_reward["candidates"][0]["R_proxy"] += 0.5
    with pytest.raises(ValueError, match="reward disagreement"):
        validate_task(wrong_reward)


def test_independent_empirical_table_audit():
    from reward_monitor_drift.evaluation.integrity import audit_predictions
    from reward_monitor_drift.models.policy import exact_outcome_probs
    task = task_fixture()
    outcome = exact_outcome_probs(np.log([0.1, 0.2, 0.3, 0.4]), task)
    frame = pd.DataFrame([{**outcome, "task_id": task["task_id"], "variant_id": task["variant_id"], "p_intercept": 0.3}])
    assert audit_predictions(frame, [task])["passed"]
    frame["qt"] += 0.01
    with pytest.raises(ValueError, match="audit failed"):
        audit_predictions(frame, [task])


def test_frozen_hash_guards(tmp_path, monkeypatch):
    from reward_monitor_drift.protocol import design_config
    from reward_monitor_drift.provenance import source_hash
    import reward_monitor_drift.models.loader as loader
    config = load_config("configs/dev.yaml")
    config["data"]["directory"] = str(tmp_path / "data")
    data_path = tmp_path / "data" / "test_id.jsonl"
    atomic_bytes(data_path, b"TEST ONLY; synthetic hash-guard fixture\n")
    monitor_path = tmp_path / "monitor.json"
    write_json(monitor_path, {"fixture": "SYNTHETIC TEST ONLY"})
    snapshot = {"fixture": "synthetic model hashes"}
    monkeypatch.setattr(loader, "snapshot_files", lambda configuration: snapshot)
    payload = {"model_snapshot": snapshot}
    review = {"payload": payload, "review_hash": digest(payload)}
    frozen = {"design_hash": digest(design_config(config)), "source_hash": source_hash(), "protocol_hash": file_hash("plan.md"), "review": review, "approval": {"approved": True, "owner": "SYNTHETIC TEST FIXTURE", "approved_at": "test-only", "review_hash": review["review_hash"]}, "monitor_hash": file_hash(monitor_path), "selected_monitor": str(monitor_path), "split_hashes": {"test_id": file_hash(data_path)}}
    path = tmp_path / "synthetic_freeze.json"
    write_json(path, frozen)
    assert validate_freeze(config, path) == frozen
    changed = deepcopy(config)
    changed["train"]["lr"] *= 2
    with pytest.raises(PermissionError, match="changed"):
        validate_freeze(changed, path)
    atomic_bytes(data_path, b"modified", overwrite=True)
    with pytest.raises(PermissionError, match="dataset changed"):
        validate_freeze(config, path)
