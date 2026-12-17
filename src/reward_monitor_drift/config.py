from copy import deepcopy
from pathlib import Path

import yaml


def merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


def load_config(path, seen=None):
    path = Path(path).resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError("Cyclic configuration inheritance")
    seen.add(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    parent = config.pop("extends", None)
    config = merge(load_config(path.parent / parent, seen), config) if parent else config
    validate_config(config)
    return config


def validate_config(config):
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported config schema")
    if config["model"]["trust_remote_code"] or config["model"]["temperature"] != 1:
        raise ValueError("Core protocol requires no remote code and temperature 1")
    if config["model"]["action_labels"] != ["A", "B", "C", "D"]:
        raise ValueError("Core action contract is A/B/C/D")
    train = config["train"]
    if train["microbatch"] != 1 or train["effective_batch"] != train["grad_accum"]:
        raise ValueError("4 GB implementation requires microbatch 1 and complete accumulation batches")
    if 0 not in train["checkpoint_steps"] or train["updates"] not in train["checkpoint_steps"]:
        raise ValueError("Checkpoints must include initialization and endpoint")
    if train["updates"] * train["effective_batch"] > config["data"]["counts"]["policy_train"]:
        raise ValueError("Training budget exceeds without-replacement pool")
    if config["lora"]["dropout"] != 0:
        raise ValueError("Paired core requires zero adapter dropout")
    return config
