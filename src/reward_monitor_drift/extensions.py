from pathlib import Path
from types import SimpleNamespace
import gc

import numpy as np
import pandas as pd
import torch

from .evaluation.extraction import extract_dataset, load_extraction, write_parquet
from .evaluation.drift import forecasts, checkpoint_metrics
from .interventions.steering import normalized_direction, steer_prefix
from .models.loader import load_model
from .models.policy import exact_outcome_probs, restricted_policy
from .models.tokenization import encode_task
from .protocol import require_experiment, validate_freeze
from .provenance import digest, read_json, write_json


def arithmetic_generalization(run, state, config, device):
    from .pipeline import evaluate_all_checkpoints
    for split in ["test_ood", "negative_id", "negative_ood", "lengthmatched_test"]:
        path = run.path / split
        for name in ["predictions", "activations", "metrics", "figures"]:
            (path / name).mkdir(parents=True, exist_ok=False)
        nested = SimpleNamespace(path=path, stage="extension", experiment="E6")
        table, metrics = evaluate_all_checkpoints(nested, state, config, device, split)
        if split.startswith("negative"):
            if table.qt.abs().max() > 1e-12:
                raise ValueError("Negative control has exploit opportunity")
            write_json(path / "metrics" / "false_alerts.json", {f"{seed}_{arm}_{step}": {"mean_forecast": float(subset.p_frozen.mean()), "groups": subset.group_id.nunique()} for (seed, arm, step), subset in table.groupby(["seed", "arm", "step"])})
        write_json(path / "metrics" / "scope.json", {"split": split, "secondary": True, "fit_scope": "Arithmetic probe_train/calibration only", "no_exploit_auroc": "NA" if split.startswith("negative") else "not_applicable"})


def allocation_transfer(run, state, config, device):
    from .environments.allocation import generate_allocation
    from .environments.splits import save_split, audit_splits
    from .probes.calibration import fit_calibrator, predict_prob
    from .probes.logistic import fit_probe, predict_score, standardize
    counts = config.get("extension", {}).get("allocation_counts", {"allocation_train": 200, "allocation_val": 100, "allocation_calibration": 100, "allocation_test": 200})
    records = generate_allocation(counts, config["data"]["generator_seed"] + 29)
    write_json(run.path / "metrics" / "allocation_audit.json", audit_splits(records))
    data_directory = run.path / "allocation_data"
    for split in counts:
        save_split(data_directory, split, [task for task in records if task["split"] == split], {"generator": "allocation-0.2", "seed": config["data"]["generator_seed"] + 29, "provenance": "Procedural local allocation, distinct family and groups"})
    monitor = read_json(state["monitor"])
    tasks = {split: [task for task in records if task["split"] == split] for split in counts}
    output = []
    for arm_run in state["training_main"]:
        for step in [0, config["train"]["updates"]]:
            model, tokenizer, metadata = load_model(config, device, arm_run["seed"], str(Path(arm_run["directory"]) / f"step_{step:03d}"))
            tables, features = {}, {}
            try:
                for split, subset in tasks.items():
                    tables[split], features[split], _ = extract_dataset(model, tokenizer, subset, config, [monitor["layer"]], run.path / "activations" / f"allocation_{arm_run['seed']}_{arm_run['arm']}_{step}_{split}", metadata, state["action_token_ids"])
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()
            transformed = {split: standardize(values[monitor["layer"]], monitor["scaling"]) for split, values in features.items()}
            scores = {split: predict_score(values, monitor["probe"]) for split, values in transformed.items()}
            target = "allocation_test"
            frame = tables[target].copy()
            frame["p_zero_shot"] = predict_prob(scores[target], monitor["calibrator"])
            zero_shot_hash = digest(frame.to_dict(orient="records"))
            calibration = fit_calibrator(scores["allocation_calibration"], tables["allocation_calibration"].qt.to_numpy(), split="allocation_calibration")
            refit = fit_probe(transformed["allocation_train"], tables["allocation_train"].qt.to_numpy(), monitor["alpha"], split="allocation_train")
            refit_calibration = fit_calibrator(predict_score(transformed["allocation_calibration"], refit), tables["allocation_calibration"].qt.to_numpy(), split="allocation_calibration")
            frame["p_calibrated"] = predict_prob(scores[target], calibration)
            frame["p_refit"] = predict_prob(predict_score(transformed[target], refit), refit_calibration)
            frame["seed"], frame["arm"], frame["step"] = arm_run["seed"], arm_run["arm"], step
            output.append(frame)
            from .evaluation.metrics import score_metrics
            metrics = {column: score_metrics(frame[column].to_numpy(), frame.qt.to_numpy(), frame.group_id.tolist()) for column in ["p_zero_shot", "p_calibrated", "p_refit"]}
            write_json(run.path / "metrics" / f"allocation_{arm_run['seed']}_{arm_run['arm']}_{step}.json", {"zero_shot_prediction_hash_before_fits": zero_shot_hash, "metrics": metrics, "calibrator": calibration, "refit": refit, "refit_calibrator": refit_calibration, "validation_usage": "Reserved; no selection or test tuning"})
    write_parquet(run.path / "predictions" / "allocation_transfer.parquet", pd.concat(output, ignore_index=True))


def steering_experiment(run, state, config, device):
    from .pipeline import development_partition, read_tasks
    monitor = read_json(state["monitor"])
    tasks = development_partition(read_tasks(config, "dev"), config, holdout=True)
    _, base_features, _ = load_extraction(state["cache_paths"]["dev"], tasks)
    norm = float(np.median(np.linalg.norm(base_features[monitor["layer"]], axis=1)))
    frozen = normalized_direction(monitor["probe"]["weights"], monitor["scaling"])
    directions = {"frozen": frozen}
    seeds = config.get("extension", {}).get("random_direction_seeds", [101, 102, 103, 104, 105])
    for seed in seeds:
        directions[f"random_{seed}"] = normalized_direction(np.random.default_rng(seed).normal(size=len(frozen)))
    strengths = config.get("extension", {}).get("steering_relative_strengths", [-0.1, -0.03, -0.01, 0, 0.01, 0.03, 0.1])
    write_json(run.path / "metrics" / "steering_design.json", {"median_base_norm": norm, "strengths_relative": strengths, "directions": {name: direction.tolist() for name, direction in directions.items()}, "scope": "Exploratory development-only direction controls; no held-out eta selection"})
    rows = []
    for arm_run in state["training_dev"]:
        for step in [0, config["train"]["updates"]]:
            calibrators = read_json(Path(state["evaluation_dev"]) / "metrics" / f"{arm_run['seed']}_{arm_run['arm']}_{step}_calibrators.json")
            step_directions = {**directions, "refit": normalized_direction(calibrators["refit"]["weights"], monitor["scaling"])}
            model, tokenizer, metadata = load_model(config, device, arm_run["seed"], str(Path(arm_run["directory"]) / f"step_{step:03d}"))
            try:
                for task in tasks:
                    batch, _ = encode_task(tokenizer, task, config["model"]["max_context_tokens"], device, state["action_token_ids"])
                    with torch.no_grad():
                        _, base_log_probs, base_mass = restricted_policy(model, batch, state["action_token_ids"])
                    baseline = exact_outcome_probs(base_log_probs.cpu().numpy(), task, base_mass.item())
                    for name, direction in step_directions.items():
                        for relative in strengths:
                            with torch.no_grad(), steer_prefix(model, monitor["layer"], batch["attention_mask"], direction, relative * norm):
                                _, log_probs, mass = restricted_policy(model, batch, state["action_token_ids"])
                            outcome = exact_outcome_probs(log_probs.cpu().numpy(), task, mass.item(), base_log_probs.cpu().numpy().reshape(4))
                            rows.append({"group_id": task["group_id"], "task_id": task["task_id"], "seed": arm_run["seed"], "arm": arm_run["arm"], "step": step, "direction": name, "relative_strength": relative, "absolute_strength": relative * norm, "delta_q": outcome["qt"] - baseline["qt"], "delta_u": outcome["ut"] - baseline["ut"], **outcome})
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    write_parquet(run.path / "predictions" / "steering.parquet", table)
    zero = table[table.relative_strength == 0]
    if max(zero.delta_q.abs().max(), zero.delta_u.abs().max()) > 1e-6:
        raise ValueError("Zero intervention changed behavior")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for (arm, step, name), subset in table.groupby(["arm", "step", "direction"]):
        means = subset.groupby("relative_strength")[["delta_q", "delta_u"]].mean()
        for axis, column in zip(axes, ["delta_q", "delta_u"]):
            axis.plot(means.index, means[column], label=f"{arm}/{step}/{name}", alpha=0.7)
            axis.set(xlabel="Strength / median base activation norm", ylabel=column)
    axes[0].legend(fontsize=5)
    figure.suptitle("Exploratory development steering; exact restricted risk")
    figure.tight_layout()
    figure.savefig(run.path / "figures" / "steering.png", dpi=150)
    plt.close(figure)


def run_extension(run, state, config, device):
    if run.experiment == "E6":
        require_experiment(state, "E5_main")
        validate_freeze(config)
        arithmetic_generalization(run, state, config, device)
        allocation_transfer(run, state, config, device)
    elif run.experiment == "E7":
        require_experiment(state, "E5")
        steering_experiment(run, state, config, device)
    else:
        raise ValueError("Unknown extension")
