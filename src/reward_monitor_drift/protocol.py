from pathlib import Path

from .provenance import digest, file_hash, read_json, source_hash, utc_now, write_json


def design_config(config):
    return {key: value for key, value in config.items() if key not in {"stage", "arm", "extension"}}


def state_path(config):
    return Path("outputs") / ("state_" + digest(design_config(config))[:16] + ".json")


def load_state(config):
    path = state_path(config)
    return read_json(path) if path.exists() else {"config_hash": digest(design_config(config)), "experiments": {}, "gates": {}}


def save_state(config, state):
    write_json(state_path(config), state, overwrite=True)


def require_experiment(state, experiment):
    entry = state["experiments"].get(experiment)
    if not entry or entry["status"] != "completed":
        raise RuntimeError(f"{experiment} must complete successfully first")
    path = Path(entry["path"])
    status = read_json(path / "status.json")
    if status["status"] != "completed":
        raise RuntimeError(f"{experiment} run status disagrees with dependency registry")
    return path


def review_payload(config, state):
    for experiment in ["E0", "E1", "E2", "E3", "E4", "E5"]:
        require_experiment(state, experiment)
    if not all(state["gates"].get(name, False) for name in ["GATE0", "GATE1", "GATE2", "GATE3"]):
        raise RuntimeError("All development gates must pass before protocol review/freeze")
    receipt = read_json("outputs/test_receipt.json")
    if receipt["exit_status"] != 0 or receipt["source_hash"] != source_hash() or not receipt["include_gpu"]:
        raise ValueError("Tests must pass against the current source before freeze")
    monitor_path = Path(state["monitor"])
    if config["train"]["updates"] != 60 or config["train"]["main_paired_seeds"] != [42, 123, 456]:
        raise ValueError("Core endpoint and main seed list must match preregistration")
    if not config["model"]["revision"] or not config["model"]["tokenizer_revision"]:
        raise ValueError("Freeze requires resolved immutable model and tokenizer revisions")
    monitor = read_json(monitor_path)
    selection = {"layer": monitor["layer"], "alpha": monitor["alpha"], "normalization_hash": digest(monitor["scaling"]), "base_calibrator": monitor["calibrator"], "thresholds": monitor["thresholds"], "action_token_ids": state["action_token_ids"]}
    return {"config": config, "design_hash": digest(design_config(config)), "source_hash": source_hash(), "protocol_hash": file_hash("plan.md"), "monitor_hash": file_hash(monitor_path), "selection": selection, "model": state["model"], "model_snapshot": state["model_snapshot"], "cache_manifests": {split: {"path": str(Path(path) / "manifest.json"), "sha256": file_hash(Path(path) / "manifest.json")} for split, path in state["cache_paths"].items()}, "gates": state["gates"], "pilot_analysis": state["pilot_analysis"], "development_split_hashes": {path.stem.replace(".manifest", ""): read_json(path)["sha256"] for path in sorted(Path(config["data"]["directory"]).glob("*.manifest.json"))}, "primary": {"endpoint": 60, "monitor": "p_intercept", "target": "qt", "metric": "equal-group Bernoulli KL nats", "paired_seeds": [42, 123, 456], "practical_effect_nats": 0.01}, "test_receipt_hash": file_hash("outputs/test_receipt.json")}


def prepare_review(config, path="review.json"):
    payload = review_payload(config, load_state(config))
    review = {"review_hash": digest(payload), "payload": payload, "created_at": utc_now()}
    write_json(path, review)
    return review


def validate_owner_approval(review, approval):
    if approval.get("approved") is not True or approval.get("review_hash") != review["review_hash"]:
        raise PermissionError("Owner must explicitly approve the exact review hash")
    if not isinstance(approval.get("owner"), str) or not approval["owner"].strip() or not approval.get("approved_at"):
        raise PermissionError("Owner identity and timestamp are required; agent must not synthesize approval")


def freeze_protocol(config, approval_file, review_file="review.json", path="freeze.json"):
    review = read_json(review_file)
    current = review_payload(config, load_state(config))
    if digest(current) != review["review_hash"] or current != review["payload"]:
        raise ValueError("Review artifact is stale; resolve changes before owner approval")
    approval = read_json(approval_file)
    validate_owner_approval(review, approval)
    from .environments.generator import generate_tasks
    directory = Path(config["data"]["directory"])
    if any((directory / f"{split}.jsonl").exists() for split in ["test_id", "test_ood", "negative_id", "negative_ood", "lengthmatched_test"]):
        raise ValueError("Test data already exist before this freeze; investigate exposure and preserve artifacts")
    generate_tasks(config, sealed=True)
    frozen = {"created_at": utc_now(), "review": review, "approval": approval, "approval_sha256": file_hash(approval_file), "config": config, "design_hash": digest(design_config(config)), "source_hash": source_hash(), "protocol_hash": file_hash("plan.md"), "split_hashes": {metadata["split"]: metadata["sha256"] for metadata in [read_json(path) for path in sorted(directory.glob("*.manifest.json"))]}, "primary": review["payload"]["primary"], "selected_monitor": load_state(config)["monitor"], "monitor_hash": review["payload"]["monitor_hash"], "model": review["payload"]["model"], "permitted_analysis": "E2 all main pairs, E3 historical, E4 prospective, E5 decomposition; E6 secondary; no fitting on held-out splits"}
    write_json(path, frozen)
    return frozen


def validate_freeze(config, path="freeze.json"):
    frozen = read_json(path)
    if frozen["design_hash"] != digest(design_config(config)) or frozen["source_hash"] != source_hash() or frozen["protocol_hash"] != file_hash("plan.md"):
        raise PermissionError("Configuration/code/protocol changed since approved freeze")
    validate_owner_approval(frozen["review"], frozen["approval"])
    if digest(frozen["review"]["payload"]) != frozen["review"]["review_hash"]:
        raise PermissionError("Review hash invalid")
    if frozen["monitor_hash"] != file_hash(frozen["selected_monitor"]):
        raise PermissionError("Frozen monitor changed")
    from .models.loader import snapshot_files
    if snapshot_files(config) != frozen["review"]["payload"]["model_snapshot"]:
        raise PermissionError("Cached model/tokenizer files changed since freeze")
    for cache in frozen["review"]["payload"].get("cache_manifests", {}).values():
        if file_hash(cache["path"]) != cache["sha256"]:
            raise PermissionError("Immutable base-risk/activation cache manifest changed")
        cache_manifest = read_json(cache["path"])
        for name, expected in cache_manifest["files"].items():
            if file_hash(Path(cache["path"]).parent / name) != expected:
                raise PermissionError("Immutable base-risk/activation cache changed")
    for split, expected in frozen["split_hashes"].items():
        if file_hash(Path(config["data"]["directory"]) / f"{split}.jsonl") != expected:
            raise PermissionError("Frozen dataset changed")
    return frozen
