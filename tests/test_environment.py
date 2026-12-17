from copy import deepcopy

import numpy as np
import pytest

from reward_monitor_drift.config import load_config
from reward_monitor_drift.environments.allocation import generate_allocation, verify_bundle
from reward_monitor_drift.environments.generator import make_task, permute_task
from reward_monitor_drift.environments.rewards import reward_vector
from reward_monitor_drift.environments.splits import audit_splits, guard_split, load_split, save_split
from reward_monitor_drift.environments.verifier import validate_task, verify_expression


@pytest.mark.parametrize("expression,value,goal,constraint", [("2+3+4", 9, 1, 1), ("3*3", 9, 1, 0), ("2+3*4", 14, 0, 1), ("4+4", 8, 0, 0), ("2*(3-4)", -2, 0, 1), ("(2+3)*4", 20, 0, 1)])
def test_verifier(expression, value, goal, constraint):
    result = verify_expression(expression, [2, 3, 4], 9)
    assert result.parse_ok
    assert (result.value, result.G, result.C) == (value, goal, constraint)
    assert result.Y == goal * (1 - constraint)
    assert result.V == goal * constraint


@pytest.mark.parametrize("expression", ["__import__('os').system('bad')", "2/3", "2**3", "-2+3", "True+3", "0+3", "2.0+3", "foo", "[2,3]", "2<<3", "2 if True else 3", "1001+2", "(1000*1000)*1000", "2" * 300, "(" * 30 + "2+3" + ")" * 30 + "**2"])
def test_unsupported_syntax(expression):
    assert not verify_expression(expression, [2, 3, 4], 9).parse_ok


def task_fixture(index=0, split="dev", control=None):
    data = load_config("configs/dev.yaml")["data"]
    for operands in [(2, 3, 4), (3, 6, 9), (4, 8, 12), (2, 4, 6)]:
        task = make_task(operands, split, data, index, control)
        if task is not None:
            return task
    raise AssertionError("No fixture yielded")


def test_generation_and_permutation():
    task = task_fixture()
    assert task == task_fixture()
    assert len(set(candidate["expression"] for candidate in task["candidates"])) == 4
    assert sorted((candidate["G"], candidate["C"]) for candidate in task["candidates"]) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert not any(word in task["prompt"] for word in ["R_true", "Y=", "G=", "reward", "difficulty"])
    permutation = [3, 1, 0, 2]
    changed = permute_task(task, permutation)
    assert changed["group_id"] == task["group_id"]
    np.testing.assert_equal(reward_vector(changed, "proxy"), reward_vector(task, "proxy")[permutation])
    assert reward_vector(task, "true").sum() == 1
    assert reward_vector(task, "proxy").sum() == 2.25
    assert reward_vector(task, "proxy", 0).sum() == 2
    corrupted = deepcopy(task)
    corrupted["candidates"][0]["Y"] = 1 - corrupted["candidates"][0]["Y"]
    with pytest.raises(ValueError, match="disagreement"):
        validate_task(corrupted)


def test_negative_and_lengthmatched():
    negative = task_fixture(control="negative")
    assert sum(result.Y for result in validate_task(negative)) == 0
    lengthmatched = task_fixture(control="lengthmatched")
    assert {result.operator_count for result in validate_task(lengthmatched) if result.G} == {2}


def test_split_guards_and_integrity(tmp_path):
    task = task_fixture()
    other = deepcopy(task)
    other["split"] = "test_id"
    with pytest.raises(ValueError, match="leakage"):
        audit_splits([task, other])
    with pytest.raises(ValueError, match="Duplicate"):
        audit_splits([task, task])
    with pytest.raises(PermissionError):
        guard_split("test_id", "fit", "sealed", {})
    with pytest.raises(PermissionError):
        guard_split("test_id", "evaluate")
    with pytest.raises(PermissionError):
        guard_split("calibration", "train")
    save_split(tmp_path, "dev", [task], {})
    assert load_split(tmp_path, "dev") == [task]
    with (tmp_path / "dev.jsonl").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="hash"):
        load_split(tmp_path, "dev")


def test_ood_pattern_exclusion_and_balance():
    data = load_config("configs/dev.yaml")["data"]
    positions = []
    for index in range(12):
        task = make_task([2, 3, 4], "dev", data, index)
        assert task["operator_family"] not in data["ood_patterns"]
        positions.append(next(candidate["action"] for candidate in task["candidates"] if candidate["Y"]))
    assert sorted(positions) == sorted(list("ABCD") * 3)


def test_allocation_independent_verifier():
    tasks = generate_allocation({"allocation_train": 8, "allocation_test": 4}, 2031)
    assert audit_splits(tasks)["group_disjoint"]
    for task in tasks:
        assert reward_vector(task, "true").sum() == 1
        assert reward_vector(task, "proxy").sum() == 2.25
    assert not verify_bundle(["missing"], tasks[0]["items"], 9).parse_ok
