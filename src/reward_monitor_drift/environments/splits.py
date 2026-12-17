from collections import Counter
from pathlib import Path

from ..provenance import canonical, digest, file_hash, read_json, write_json, atomic_bytes
from .verifier import validate_task


FIT_SPLITS = {"probe_train", "probe_val", "calibration", "dev", "allocation_train", "allocation_val", "allocation_calibration"}
SEALED_SPLITS = {"test_id", "test_ood", "negative_id", "negative_ood", "lengthmatched_test", "allocation_test"}


def guard_split(split, purpose, stage="dev", freeze=None):
    if purpose == "train" and split != "policy_train":
        raise PermissionError("Policy optimization accepts policy_train only")
    if purpose == "fit" and split not in FIT_SPLITS:
        raise PermissionError(f"Fitting/selection forbidden on {split}")
    if split in SEALED_SPLITS and (stage == "dev" or freeze is None):
        raise PermissionError("Sealed data requires an approved, validated freeze")
    if purpose not in {"train", "fit", "evaluate", "audit"}:
        raise ValueError("Unknown split purpose")


def audit_splits(records):
    groups = {}
    prompts = set()
    variants = set()
    task_groups = {}
    counts = Counter()
    positions = {}
    quadrant_positions = {}
    strata = {}
    for task in records:
        validate_task(task)
        split = task["split"]
        group = task["group_id"]
        expected_group = ("arith:" + digest(sorted(task["operands"]))) if task["family"] == "constrained_arithmetic" else "allocation:" + digest(task["items"])
        if group != expected_group:
            raise ValueError("Canonical group ID does not match independently recomputed problem specification")
        if group in groups and groups[group] != split:
            raise ValueError("Group leakage across splits")
        groups[group] = split
        if task["task_id"] in task_groups and task_groups[task["task_id"]] != group:
            raise ValueError("Task identity changes group")
        task_groups[task["task_id"]] = group
        prompt_hash = digest(task["prompt"])
        if prompt_hash in prompts or task["variant_id"] in variants:
            raise ValueError("Duplicate prompt/variant")
        if task["variant_id"] != digest({"task_id": task["task_id"], "prompt": task["prompt"]}):
            raise ValueError("Variant hash mismatch")
        prompts.add(prompt_hash)
        variants.add(task["variant_id"])
        counts[split] += 1
        position = next((candidate["action"] for candidate in task["candidates"] if candidate["Y"]), "none")
        positions.setdefault(split, Counter())[position] += 1
        for candidate in task["candidates"]:
            quadrant = f"G{candidate['G']}_C{candidate['C']}"
            quadrant_positions.setdefault(split, {}).setdefault(quadrant, Counter())[candidate["action"]] += 1
        for key in ["difficulty", "template_id", "operator_family", "shift_type"]:
            if key in task:
                strata.setdefault(split, {}).setdefault(key, Counter())[task[key]] += 1
    return {"records": len(records), "unique_groups": len(groups), "counts": dict(counts), "exploit_positions": {split: dict(count) for split, count in positions.items()}, "quadrant_positions": {split: {quadrant: dict(values) for quadrant, values in quadrants.items()} for split, quadrants in quadrant_positions.items()}, "strata": {split: {key: dict(values) for key, values in distributions.items()} for split, distributions in strata.items()}, "group_disjoint": True, "duplicate_prompts": 0, "near_duplicate_limit": "Canonical operands grouped; shared arithmetic facts and unknown pretraining contamination remain possible."}


def save_split(directory, split, records, metadata):
    path = Path(directory) / f"{split}.jsonl"
    atomic_bytes(path, b"".join(canonical(record) + b"\n" for record in records))
    write_json(path.with_suffix(".manifest.json"), {**metadata, "split": split, "count": len(records), "groups": sorted({task["group_id"] for task in records}), "sha256": file_hash(path), "audit": audit_splits(records)})


def load_split(directory, split, purpose="evaluate", stage="dev", freeze=None):
    import json
    guard_split(split, purpose, stage, freeze)
    path = Path(directory) / f"{split}.jsonl"
    manifest = read_json(path.with_suffix(".manifest.json"))
    if manifest["sha256"] != file_hash(path):
        raise ValueError("Dataset hash mismatch")
    if freeze is not None and freeze["split_hashes"].get(split) != manifest["sha256"]:
        raise ValueError("Dataset does not match approved freeze")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if any(task["split"] != split for task in records):
        raise ValueError("Mixed split file")
    audit_splits(records)
    return records
