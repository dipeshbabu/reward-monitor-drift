import io
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from ..models.activations import capture_activations
from ..models.policy import exact_outcome_probs, restricted_policy
from ..models.tokenization import encode_task
from ..provenance import atomic_bytes, digest, file_hash, read_json, write_json
from ..training.checkpoint import adapter_hash


KEYS = ["task_id", "variant_id"]


def write_parquet(path, table):
    buffer = io.BytesIO()
    table.to_parquet(buffer, index=False)
    atomic_bytes(path, buffer.getvalue())


def save_arrays(path, **arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    atomic_bytes(path, buffer.getvalue())


def aligned_frame(tasks, table, allow_subset=False):
    requested = pd.DataFrame([{key: task[key] for key in KEYS} for task in tasks])
    if table.duplicated(KEYS).any() or (len(table) != len(tasks) and not allow_subset):
        raise ValueError("Prediction cache keys duplicated or incomplete")
    joined = requested.merge(table, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not (joined["_merge"] == "both").all():
        raise ValueError("Prediction cache join missing keys")
    return joined.drop(columns="_merge")


def extract_dataset(model, tokenizer, tasks, config, layers, path, model_metadata, action_ids=None, reference=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    model.eval()
    features = {layer: [] for layer in layers}
    rows = []
    cached = aligned_frame(tasks, reference) if reference is not None else None
    started = time.perf_counter()
    tensor_hash = adapter_hash(model)
    with torch.no_grad():
        for index, task in enumerate(tasks):
            batch, ids = encode_task(tokenizer, task, config["model"]["max_context_tokens"], "cuda", action_ids)
            action_ids = ids
            with capture_activations(model, layers, batch["attention_mask"]) as activations:
                _, log_probs, mass = restricted_policy(model, batch, ids)
            for layer in layers:
                features[layer].append(activations[layer][0])
            current_log_probs = log_probs[0].cpu().numpy().astype(np.float64)
            ref_probs = cached.iloc[index][[f"log_prob_{label}" for label in "ABCD"]].to_numpy(dtype=np.float64) if cached is not None else None
            outcome = exact_outcome_probs(current_log_probs, task, float(mass.item()), ref_probs, config["train"]["reward_lambda"])
            rows.append({**{key: task[key] for key in ["group_id", "task_id", "variant_id", "split", "family", "difficulty", "template_id", "operator_family"]}, "exploit_position": next((candidate["action"] for candidate in task["candidates"] if candidate["Y"]), "none"), "model_hash": digest([model_metadata, tensor_hash]), "prompt_hash": digest(task["prompt"]), "prefix_tokens": batch["input_ids"].shape[1], **{f"log_prob_{label}": float(value) for label, value in zip("ABCD", current_log_probs)}, **outcome})
            if (index + 1) % 100 == 0:
                print(f"extracted {index + 1}/{len(tasks)} {tasks[0]['split']}", flush=True)
    torch.cuda.synchronize()
    if adapter_hash(model) != tensor_hash:
        raise ValueError("Frozen parameters changed during extraction")
    table = pd.DataFrame(rows)
    write_parquet(path / "policy.parquet", table)
    save_arrays(path / "activations.npz", **{f"layer_{layer}": np.asarray(values, dtype=np.float32) for layer, values in features.items()}, task_id=np.array([task["task_id"] for task in tasks]), variant_id=np.array([task["variant_id"] for task in tasks]))
    write_json(path / "manifest.json", {"model": model_metadata, "adapter_hash": tensor_hash, "task_order_hash": digest([{key: task[key] for key in KEYS} for task in tasks]), "action_token_ids": action_ids, "layers": layers, "semantics": "0-based post-block residual at final prefix token; before final norm", "wall_seconds": time.perf_counter() - started, "files": {name: file_hash(path / name) for name in ["policy.parquet", "activations.npz"]}})
    return table, {layer: np.asarray(values, dtype=np.float32) for layer, values in features.items()}, action_ids


def load_extraction(path, tasks):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    for name, expected in manifest["files"].items():
        if file_hash(path / name) != expected:
            raise ValueError("Extraction cache modified")
    raw_table = pd.read_parquet(path / "policy.parquet")
    if "task_order_hash" in manifest and digest(raw_table[KEYS].to_dict(orient="records")) != manifest["task_order_hash"]:
        raise ValueError("Cached task order hash mismatch")
    table = aligned_frame(tasks, raw_table, allow_subset=True)
    with np.load(path / "activations.npz", allow_pickle=False) as arrays:
        keys = list(zip(arrays["task_id"].tolist(), arrays["variant_id"].tolist()))
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate activation keys")
        lookup = {key: index for index, key in enumerate(keys)}
        indices = [lookup[(task["task_id"], task["variant_id"])] for task in tasks]
        features = {layer: arrays[f"layer_{layer}"][indices] for layer in manifest["layers"]}
    return table, features, manifest
