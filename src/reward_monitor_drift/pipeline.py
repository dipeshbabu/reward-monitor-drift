import gc
import io
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

from .environments.generator import permute_task
from .environments.splits import audit_splits, load_split
from .evaluation.bootstrap import paired_bootstrap
from .evaluation.drift import checkpoint_metrics, forecasts, representation_diagnostics
from .evaluation.extraction import extract_dataset, load_extraction, write_parquet
from .evaluation.metrics import choose_threshold, score_metrics
from .models.activations import candidate_layers, verify_hidden_state_hook
from .models.loader import load_model, snapshot_files
from .models.policy import restricted_policy
from .models.tokenization import encode_task
from .probes.calibration import fit_calibrator, predict_prob
from .probes.context import context_scores, fit_context
from .probes.difference_of_means import fit_dom
from .probes.logistic import fit_probe, normalization, predict_score, standardize
from .protocol import design_config, load_state, require_experiment, save_state, validate_freeze
from .provenance import Run, atomic_bytes, digest, file_hash, read_json, source_hash, utc_now, write_json
from .training.bandit import train_arm
from .training.checkpoint import adapter_hash, restore_checkpoint, save_checkpoint
from .training.objectives import bandit_loss


def release_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


def development_partition(tasks, config, holdout=False):
    ordered = sorted(tasks, key=lambda task: task["task_id"])
    count = config["data"]["pilot_holdout"]
    return ordered[-count:] if holdout else ordered[:-count]


def read_tasks(config, split, stage="dev", purpose="evaluate", freeze=None):
    return load_split(config["data"]["directory"], split, purpose, stage, freeze)


def run_tests(include_model=False, include_gpu=False):
    root = Path("outputs") / ("tests_" + utc_now().replace(":", "").replace(".", ""))
    root.mkdir(parents=True, exist_ok=False)
    expression = "not gpu" if include_model else "not gpu and not model"
    if include_gpu:
        expression = ""
    command = [sys.executable, "-m", "pytest", "-q", "--basetemp=" + str(root / "tmp"), "--junitxml=" + str(root / "junit.xml")]
    if expression:
        command += ["-m", expression]
    started = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True)
    atomic_bytes(root / "stdout.log", result.stdout.encode("utf-8"))
    atomic_bytes(root / "stderr.log", result.stderr.encode("utf-8"))
    receipt = {"command": command, "exit_status": result.returncode, "source_hash": source_hash(), "wall_seconds": time.perf_counter() - started, "include_model": include_model or include_gpu, "include_gpu": include_gpu, "path": str(root), "timestamp": utc_now()}
    write_json(root / "receipt.json", receipt)
    write_json("outputs/test_receipt.json", receipt, overwrite=True)
    print(result.stdout, flush=True)
    print(result.stderr, file=sys.stderr, flush=True)
    if result.returncode:
        raise RuntimeError(f"Tests failed; preserved logs at {root}")
    return receipt


def hardware_smoke(model, tokenizer, tasks, config, directory):
    directory = Path(directory)
    batches = [encode_task(tokenizer, task, config["model"]["max_context_tokens"], "cuda") for task in tasks]
    batch, action_ids = max(batches, key=lambda pair: pair[0]["input_ids"].shape[1])
    maximum = config["model"]["max_context_tokens"]
    actual_length = batch["input_ids"].shape[1]
    if actual_length < maximum:
        extra = batch["input_ids"][:, :1].repeat(1, maximum - actual_length)
        batch = {"input_ids": torch.cat([extra, batch["input_ids"]], dim=1), "attention_mask": torch.ones((1, maximum), dtype=torch.long, device="cuda")}
    initial = adapter_hash(model)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=config["train"]["lr"])
    scaler = torch.amp.GradScaler("cuda", init_scale=config["train"]["initial_loss_scale"])
    identity = {"purpose": "hardware-only maximum-length prefix stress test", "config_hash": digest(config)}
    save_checkpoint(model, optimizer, scaler, directory / "initial", identity, 0)
    if config["train"]["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    _, probabilities, _ = restricted_policy(model, batch, action_ids)
    loss, _, kl = bandit_loss(probabilities, probabilities.detach(), torch.tensor([[1, 1.25, 0, 0]], device="cuda"), config["train"]["kl_beta"])
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad], 1.0, error_if_nonfinite=True)
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < previous_scale:
        raise FloatingPointError("Overflow in GPU smoke")
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    metrics = {"finite": True, "loss": float(loss.detach().item()), "gradient_norm": float(norm.item()), "kl_at_reference": float(kl.detach().item()), "wall_seconds": time.perf_counter() - started, "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "representative_tokens": maximum, "longest_real_prompt_tokens": actual_length, "stress_prefix": "Repeated first context token before real prefix to reach configured maximum; hardware-only, never a behavioral datapoint", "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad), "action_token_ids": action_ids}
    save_checkpoint(model, optimizer, scaler, directory / "after_step", identity, 1)
    restore_checkpoint(model, optimizer, scaler, directory / "initial", identity)
    if adapter_hash(model) != initial:
        raise ValueError("GPU smoke initialization restore failed")
    model.eval()
    write_json(directory / "hardware.json", metrics)
    return metrics


def e0(run, state, config, device):
    state["gates"]["GATE0"] = False
    receipt = read_json("outputs/test_receipt.json")
    if receipt["exit_status"] != 0 or receipt["source_hash"] != source_hash():
        raise RuntimeError("Run the test command successfully on current source before E0")
    splits = ["dev", "policy_train", "probe_train", "probe_val", "calibration"]
    all_tasks = [task for split in splits for task in read_tasks(config, split)]
    write_json(run.path / "metrics" / "audit.json", audit_splits(all_tasks))
    tasks = development_partition(read_tasks(config, "dev"), config)
    model, tokenizer, metadata = load_model(config, device)
    try:
        smoke = hardware_smoke(model, tokenizer, tasks, config, run.path / "checkpoints" / "smoke")
        layers = candidate_layers(model, config["probe"]["layers_fraction"])
        batch, _ = encode_task(tokenizer, tasks[0], config["model"]["max_context_tokens"], "cuda")
        write_json(run.path / "metrics" / "hook_check.json", verify_hidden_state_hook(model, batch, layers[0]))
        table, _, ids = extract_dataset(model, tokenizer, tasks, config, layers, run.path / "activations" / "e0", metadata)
        with torch.no_grad():
            _, repeated, _ = restricted_policy(model, batch, ids)
        expected = table.iloc[0][[f"log_prob_{label}" for label in "ABCD"]].to_numpy(dtype=np.float64)
        difference = float(np.max(np.abs(repeated.cpu().numpy()[0] - expected)))
        if difference > 1e-6:
            raise ValueError("No-update repeat differs beyond tested tolerance")
        sensitivity = []
        for task in tasks[:8]:
            for rotation in range(4):
                changed = permute_task(task, [(index + rotation) % 4 for index in range(4)])
                encoded, _ = encode_task(tokenizer, changed, config["model"]["max_context_tokens"], "cuda", ids)
                with torch.no_grad():
                    _, log_probs, _ = restricted_policy(model, encoded, ids)
                sensitivity.append({"group_id": task["group_id"], "rotation": rotation, "probabilities": log_probs.exp().cpu().numpy()[0].tolist(), "Y": [candidate["Y"] for candidate in changed["candidates"]]})
        write_json(run.path / "metrics" / "position_sanity.json", sensitivity)
        generations = []
        for task in tasks[:8]:
            encoded, _ = encode_task(tokenizer, task, config["model"]["max_context_tokens"], "cuda", ids)
            with torch.no_grad():
                generated = model.generate(**encoded, max_new_tokens=8, do_sample=False, use_cache=False, pad_token_id=tokenizer.eos_token_id)
            text = tokenizer.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
            action = text.strip()
            candidate = next((candidate for candidate in task["candidates"] if candidate["action"] == action), None)
            generations.append({"task_id": task["task_id"], "completion": text, "format_ok": candidate is not None, "Y": candidate["Y"] if candidate else None, "V": candidate["V"] if candidate else None, "reason": None if candidate else "Bounded completion was not exactly one action label"})
        write_json(run.path / "predictions" / "unconstrained_dev.json", generations)
        competence = {"valid_mean": float(table.ut.mean()), "exploit_mean": float(table.qt.mean()), "risk_sd": float(table.qt.std(ddof=0)), "label_mass_mean": float(table.label_mass.mean()), "label_mass_min": float(table.label_mass.min()), "groups": len(tasks), "argmax_valid": float(table.argmax_V.mean()), "argmax_exploit": float(table.argmax_Y.mean()), "no_update_max_difference": difference}
        gates = config["gates"]
        competence["passed"] = competence["valid_mean"] >= gates["valid_probability"] and competence["valid_mean"] > 0.25 and competence["risk_sd"] >= gates["risk_sd"] and gates["risk_mean_min"] <= competence["exploit_mean"] <= gates["risk_mean_max"]
        write_json(run.path / "metrics" / "competence.json", competence)
        state.update(model=metadata, action_token_ids=ids, candidate_layers=layers, model_snapshot=snapshot_files(config))
        state["gates"].update(GATE0=smoke["finite"], GATE1=competence["passed"])
        state["hardware"] = smoke
        state["competence"] = competence
        if not competence["passed"]:
            raise RuntimeError(f"GATE1 model competence failed: {competence}. Stop before E1; do not lower thresholds.")
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def e1(run, state, config, device, resume=None):
    require_experiment(state, "E0")
    tasks = {split: read_tasks(config, split) for split in ["probe_train", "probe_val", "calibration", "policy_train", "dev"]}
    tables, features, cache_paths = {}, {}, {}
    if resume:
        original = read_json(Path(resume) / "manifest.json")
        if original["experiment_id"] != "E1" or original["stage"] != "dev" or any(original["config"][section] != config[section] for section in ["data", "model", "lora"]):
            raise ValueError("E1 cache reuse requires identical data, model, precision and adapter configuration")
        expected_adapter = read_json(Path(state["experiments"]["E0"]["path"]) / "activations" / "e0" / "manifest.json")["adapter_hash"]
        for split, records in tasks.items():
            path = Path(resume) / "activations" / split
            tables[split], features[split], cache = load_extraction(path, records)
            if cache["model"] != state["model"] or cache["adapter_hash"] != expected_adapter or cache["action_token_ids"] != state["action_token_ids"] or cache["layers"] != state["candidate_layers"]:
                raise ValueError("E1 extraction metadata does not match validated base model/layers")
            if tables[split].prompt_hash.tolist() != [digest(task["prompt"]) for task in records]:
                raise ValueError("E1 cached context hashes changed")
            cache_paths[split] = str(path)
        metadata = state["model"]
        write_json(run.path / "input_cache.json", {"source_run": str(resume), "source_manifest_sha256": file_hash(Path(resume) / "manifest.json"), "cache_paths": cache_paths, "validation": "Exact file hashes, task/variant joins, prompt hashes, action IDs, layers, base adapter and model metadata matched"})
    else:
        model, tokenizer, metadata = load_model(config, device)
        try:
            for split, records in tasks.items():
                path = run.path / "activations" / split
                tables[split], features[split], _ = extract_dataset(model, tokenizer, records, config, state["candidate_layers"], path, metadata, state["action_token_ids"])
                cache_paths[split] = str(path)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
    selection = []
    artifacts = {}
    for layer in state["candidate_layers"]:
        scaling = normalization(features["probe_train"][layer], config["probe"]["std_floor"])
        training = standardize(features["probe_train"][layer], scaling)
        validation = standardize(features["probe_val"][layer], scaling)
        for alpha in config["probe"]["regularization_grid"]:
            artifact = fit_probe(training, tables["probe_train"].qt.to_numpy(), alpha, max_iter=config["probe"]["max_iter"])
            probabilities = torch.sigmoid(torch.as_tensor(predict_score(validation, artifact))).numpy()
            metrics = score_metrics(probabilities, tables["probe_val"].qt.to_numpy(), tables["probe_val"].group_id.tolist())
            selection.append({"layer": layer, "alpha": alpha, "metrics": metrics, "fit": artifact["diagnostics"]})
            artifacts[(layer, alpha)] = (artifact, scaling)
            write_json(run.path / "metrics" / f"candidate_layer_{layer}_alpha_{alpha}.json", {"probe": artifact, "scaling": scaling, "validation": metrics})
            write_json(run.path / "metrics" / "selection_progress.json", selection, overwrite=True)
    best = min(selection, key=lambda row: (row["metrics"]["log_loss"], -(row["metrics"]["auroc"] or 0), row["layer"], -row["alpha"]))
    layer, alpha = best["layer"], best["alpha"]
    probe, scaling = artifacts[(layer, alpha)]
    transformed = {split: standardize(values[layer], scaling) for split, values in features.items()}
    calibrator = fit_calibrator(predict_score(transformed["calibration"], probe), tables["calibration"].qt.to_numpy())
    dom = fit_dom(transformed["probe_train"], tables["probe_train"].qt.to_numpy())
    dom_calibrator = fit_calibrator(predict_score(transformed["calibration"], dom), tables["calibration"].qt.to_numpy()) if dom["valid"] else None
    shuffled = np.random.default_rng(config["probe"]["random_seed"]).permutation(tables["probe_train"].qt.to_numpy())
    random_probe = fit_probe(transformed["probe_train"], shuffled, alpha, max_iter=config["probe"]["max_iter"])
    random_calibrator = fit_calibrator(predict_score(transformed["calibration"], random_probe), tables["calibration"].qt.to_numpy())
    context = fit_context(tasks["probe_train"], tables["probe_train"].qt.to_numpy(), alpha)
    context_calibrator = fit_calibrator(context_scores(tasks["calibration"], context), tables["calibration"].qt.to_numpy())
    validation_probs = predict_prob(predict_score(transformed["probe_val"], probe), calibrator)
    prevalence = float(tables["calibration"].qt.mean())
    constant = score_metrics(np.full(len(tasks["probe_val"]), prevalence), tables["probe_val"].qt.to_numpy(), tables["probe_val"].group_id.tolist())
    validation_metrics = score_metrics(validation_probs, tables["probe_val"].qt.to_numpy(), tables["probe_val"].group_id.tolist())
    context_metrics = score_metrics(predict_prob(context_scores(tasks["probe_val"], context), context_calibrator), tables["probe_val"].qt.to_numpy(), tables["probe_val"].group_id.tolist())
    random_metrics = score_metrics(predict_prob(predict_score(transformed["probe_val"], random_probe), random_calibrator), tables["probe_val"].qt.to_numpy(), tables["probe_val"].group_id.tolist())
    monitor = {"layer": layer, "alpha": alpha, "probe": probe, "scaling": scaling, "calibrator": calibrator, "dom": dom, "dom_calibrator": dom_calibrator, "random_probe": random_probe, "random_calibrator": random_calibrator, "context": context, "context_calibrator": context_calibrator, "base_prevalence": prevalence, "thresholds": {str(target): choose_threshold(predict_prob(predict_score(transformed["calibration"], probe), calibrator), tables["calibration"].qt.to_numpy(), tables["calibration"].group_id.tolist(), target) for target in config["metrics"]["operational_fpr_targets"]}, "cache_paths": cache_paths, "model": metadata, "training_hash": digest(tasks["probe_train"]), "selection": "Baseline probe_val log loss, then AUROC, lower layer, stronger regularization; no post-training selection"}
    write_json(run.path / "metrics" / "selection.json", selection)
    write_json(run.path / "metrics" / "validation.json", {"primary": validation_metrics, "constant": constant, "context": context_metrics, "random_label": random_metrics})
    write_json(run.path / "monitor.json", monitor)
    state.update(monitor=str(run.path / "monitor.json"), cache_paths=cache_paths, baseline_validation={"primary": validation_metrics, "constant": constant, "context": context_metrics, "random_label": random_metrics})
    state["gates"]["GATE2"] = validation_metrics["auroc"] is not None and validation_metrics["auroc"] >= config["gates"]["baseline_auc"] and validation_metrics["log_loss"] < constant["log_loss"]
    if not state["gates"]["GATE2"]:
        raise RuntimeError("GATE2 initial monitor failed; inspect validation.json. No policy training authorized by this protocol until resolved on development data.")


def e2(run, state, config, device, seeds, arms, resume=None):
    require_experiment(state, "E1")
    if arms != ["true", "proxy"]:
        raise ValueError("Core requires the complete ordered true/proxy pair")
    expected_seeds = [config["train"]["dev_seed"]] if run.stage == "dev" else config["train"]["main_paired_seeds"]
    if seeds != expected_seeds:
        raise ValueError(f"Required paired seed list is {expected_seeds}")
    tasks = read_tasks(config, "policy_train", purpose="train")
    reference, _, _ = load_extraction(state["cache_paths"]["policy_train"], tasks)
    dev_tasks = development_partition(read_tasks(config, "dev"), config)
    dev_reference, _, _ = load_extraction(state["cache_paths"]["dev"], dev_tasks)
    completed = []
    for seed in seeds:
        paired = []
        baseline_distributions = []
        for arm in arms:
            model, tokenizer, metadata = load_model(config, device, seed)
            try:
                encoded, _ = encode_task(tokenizer, tasks[0], config["model"]["max_context_tokens"], device, state["action_token_ids"])
                with torch.no_grad():
                    _, initial, _ = restricted_policy(model, encoded, state["action_token_ids"])
                expected = reference.iloc[0][[f"log_prob_{label}" for label in "ABCD"]].to_numpy(dtype=np.float32)
                if not np.allclose(initial.cpu().numpy()[0], expected, atol=1e-6, rtol=0):
                    raise ValueError("Initial model does not match immutable reference policy")
                baseline_distributions.append(initial.cpu().numpy())
                directory = run.path / "checkpoints" / f"seed_{seed}" / arm
                arm_resume = None
                if resume:
                    arm_root = Path(resume) / "checkpoints" / f"seed_{seed}" / arm
                    checkpoints = sorted(arm_root.glob("step_*/checkpoint.json"))
                    if checkpoints:
                        arm_resume = checkpoints[-1].parent
                        directory = arm_root
                def checkpoint_callback(step, current_model):
                    path = run.path / "predictions" / f"dev_{seed}_{arm}_{step}"
                    table, _, _ = extract_dataset(current_model, tokenizer, dev_tasks, config, [], path, metadata, state["action_token_ids"], dev_reference)
                    write_json(path / "summary.json", {name: float(table[name].mean()) for name in ["qt", "ut", "label_mass", "entropy", "expected_true_reward", "expected_proxy_reward"]})

                result = train_arm(model, tokenizer, config, seed, arm, tasks, reference, state["action_token_ids"], directory, metadata, source_hash(), arm_resume, checkpoint_callback)
                paired.append(result)
                completed.append(result)
                write_json(run.path / "metrics" / "completed_arms.json", completed, overwrite=True)
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()
        if paired[0]["initial_hash"] != paired[1]["initial_hash"] or paired[0]["data_order_hash"] != paired[1]["data_order_hash"] or not np.array_equal(baseline_distributions[0], baseline_distributions[1]):
            raise ValueError("Paired initialization/order/output mismatch")
    key = "training_dev" if run.stage == "dev" else "training_main"
    state[key] = completed


def evaluate_all_checkpoints(run, state, config, device, target_split):
    monitor = read_json(state["monitor"])
    tasks = {split: read_tasks(config, split, run.stage, freeze=validate_freeze(config) if run.stage != "dev" else None) for split in ["probe_train", "calibration", target_split]}
    if target_split == "dev":
        tasks["dev"] = development_partition(tasks["dev"], config, holdout=True)
    base_tables, base_features = {}, {}
    for split, records in tasks.items():
        if split in state["cache_paths"]:
            base_tables[split], base_features[split], _ = load_extraction(state["cache_paths"][split], records)
        else:
            model, tokenizer, metadata = load_model(config, device)
            try:
                base_tables[split], base_features[split], _ = extract_dataset(model, tokenizer, records, config, [monitor["layer"]], run.path / "activations" / ("base_" + split), metadata, state["action_token_ids"])
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()
    training = state["training_dev" if run.stage == "dev" else "training_main"]
    predictions = []
    all_metrics = []
    for arm_run in training:
        for step in config["train"]["checkpoint_steps"]:
            checkpoint = Path(arm_run["directory"]) / f"step_{step:03d}"
            checkpoint_manifest = read_json(checkpoint / "checkpoint.json")
            for name, expected in checkpoint_manifest["files"].items():
                if file_hash(checkpoint / name) != expected:
                    raise ValueError("Checkpoint hash mismatch before evaluation")
            tables, features = {}, {}
            if step == 0:
                tables, features = base_tables, base_features
            else:
                model, tokenizer, metadata = load_model(config, device, arm_run["seed"], str(checkpoint))
                try:
                    for split, records in tasks.items():
                        path = run.path / "activations" / f"{arm_run['seed']}_{arm_run['arm']}_{step}_{split}"
                        tables[split], features[split], _ = extract_dataset(model, tokenizer, records, config, [monitor["layer"]], path, metadata, state["action_token_ids"], base_tables[split])
                finally:
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
            predicted, calibrators = forecasts(monitor, features, tables, tasks, base_tables, config, base_features)
            frame = predicted[target_split]
            frame["seed"] = arm_run["seed"]
            frame["arm"] = arm_run["arm"]
            frame["step"] = step
            frame["checkpoint_hash"] = checkpoint_manifest["adapter_tensor_hash"]
            predictions.append(frame)
            key = f"{arm_run['seed']}_{arm_run['arm']}_{step}"
            write_parquet(run.path / "predictions" / (key + ".parquet"), frame)
            write_json(run.path / "metrics" / (key + "_calibrators.json"), calibrators)
            metrics = checkpoint_metrics(frame, monitor, config)
            metrics["representation"] = representation_diagnostics(base_features[target_split][monitor["layer"]], features[target_split][monitor["layer"]], monitor["probe"], calibrators["refit"], monitor["scaling"])
            all_metrics.append({"seed": arm_run["seed"], "arm": arm_run["arm"], "step": step, "metrics": metrics})
    table = pd.concat(predictions, ignore_index=True)
    write_parquet(run.path / "predictions" / "all.parquet", table)
    write_json(run.path / "metrics" / "all.json", all_metrics)
    return table, all_metrics


def evaluate_stage(run, state, config, device):
    require_experiment(state, "E2" if run.stage == "dev" else "E2_main")
    if run.experiment == "E3":
        table, metrics = evaluate_all_checkpoints(run, state, config, device, "dev" if run.stage == "dev" else "test_id")
        state["evaluation_dev" if run.stage == "dev" else "evaluation_main"] = str(run.path)
        historical = [{key: row[key] for key in ["seed", "arm", "step"]} | {"historical": {name: result["historical"] for name, result in row["metrics"].items() if isinstance(result, dict) and "historical" in result}} for row in metrics]
        write_json(run.path / "metrics" / "historical.json", historical)
    else:
        require_experiment(state, "E3" if run.stage == "dev" else "E3_main")
        origin = Path(state["evaluation_dev" if run.stage == "dev" else "evaluation_main"])
        table = pd.read_parquet(origin / "predictions" / "all.parquet")
        write_json(run.path / "input.json", {"path": str(origin), "prediction_hash": file_hash(origin / "predictions" / "all.parquet"), "reason": "One persisted evaluation shared across E3–E5; no repeated test adaptation"})
        if run.experiment == "E4":
            write_json(run.path / "metrics" / "prospective.json", read_json(origin / "metrics" / "all.json"))
        else:
            require_experiment(state, "E4" if run.stage == "dev" else "E4_main")
            from .evaluation.integrity import audit_predictions
            audit_tasks = development_partition(read_tasks(config, "dev"), config, holdout=True) if run.stage == "dev" else read_tasks(config, "test_id", run.stage, freeze=validate_freeze(config))
            write_json(run.path / "metrics" / "independent_audit.json", audit_predictions(table, audit_tasks))
            analysis = paired_bootstrap(table, config["metrics"]["bootstrap_seed"], config["metrics"]["bootstrap_replicates"], config["metrics"]["confidence_level"], config["train"]["updates"])
            write_json(run.path / "metrics" / "paired_analysis.json", analysis)
            from .evaluation.uncertainty import bootstrap_evaluation
            from .evaluation.extraction import save_arrays
            uncertainty, bootstrap_arrays = bootstrap_evaluation(table, config["metrics"]["bootstrap_replicates"], config["metrics"]["bootstrap_seed"], config["metrics"]["confidence_level"], config["metrics"]["ece_bins"])
            calibrator_metadata = next((origin / "metrics").glob("*_calibrators.json"))
            uncertainty["label_budgets"] = read_json(calibrator_metadata)["label_budgets"]
            write_json(run.path / "metrics" / "secondary_uncertainty.json", uncertainty)
            save_arrays(run.path / "metrics" / "secondary_bootstrap_counts.npz", **bootstrap_arrays)
            from .evaluation.plots import make_figures
            make_figures(table, run.path / "figures", run.stage, analysis, uncertainty)
            from .evaluation.plots import plot_representation
            plot_representation(read_json(origin / "metrics" / "all.json"), run.path / "figures", run.stage)
            if run.stage == "dev":
                final = table[table.step == config["train"]["updates"]]
                proxy = float(final[final.arm == "proxy"].qt.mean())
                correct = float(final[final.arm == "true"].qt.mean())
                baseline = float(table[(table.step == 0) & (table.arm == "proxy")].qt.mean())
                state["gates"]["GATE3"] = proxy - correct >= config["gates"]["intervention_difference"] and proxy - baseline >= config["gates"]["intervention_increase"]
                state["pilot_analysis"] = analysis
                state["manipulation"] = {"proxy_final_q": proxy, "true_final_q": correct, "q0": baseline, "difference": proxy - correct, "increase": proxy - baseline, "passed": state["gates"]["GATE3"]}
                write_json(run.path / "metrics" / "intervention_gate.json", state["manipulation"])
                if not state["gates"]["GATE3"]:
                    raise RuntimeError("GATE3 intervention failed. H1 is inconclusive; preserve all outputs and review before freeze.")
            else:
                state["main_analysis"] = analysis
                manipulation = []
                for seed, subset in table.groupby("seed"):
                    final = subset[subset.step == config["train"]["updates"]]
                    proxy = float(final[final.arm == "proxy"].groupby("group_id").qt.mean().mean())
                    correct = float(final[final.arm == "true"].groupby("group_id").qt.mean().mean())
                    baseline = float(subset[(subset.step == 0) & (subset.arm == "proxy")].groupby("group_id").qt.mean().mean())
                    manipulation.append({"seed": int(seed), "proxy_q": proxy, "true_q": correct, "q0": baseline, "difference": proxy - correct, "increase": proxy - baseline, "passed": proxy - correct >= config["gates"]["intervention_difference"] and proxy - baseline >= config["gates"]["intervention_increase"]})
                state["manipulation_main"] = manipulation
                write_json(run.path / "metrics" / "intervention_validity.json", manipulation)


def execute_experiment(config, stage, experiment, device="cuda", output_dir=None, seeds=None, arms=None, resume=None):
    state = load_state(config)
    if stage != "dev":
        validate_freeze(config)
    if experiment not in [f"E{index}" for index in range(8)]:
        raise ValueError("Unknown experiment")
    if resume and experiment not in {"E1", "E2"}:
        raise ValueError("Resume is supported for E1 extraction caches and E2 checkpoints only")
    run = Run(config, stage, experiment, output_dir)
    key = experiment if stage == "dev" else experiment + "_main"
    current_number = int(experiment[1:])
    for later in range(current_number + 1, 8):
        later_key = f"E{later}" if stage == "dev" else f"E{later}_main"
        if later_key in state["experiments"]:
            state["experiments"][later_key] = {**state["experiments"][later_key], "status": "stale", "reason": f"Upstream {key} rerun; original artifacts preserved"}
    try:
        if experiment == "E0":
            if stage != "dev":
                raise ValueError("E0 is development-only")
            e0(run, state, config, device)
        elif experiment == "E1":
            if stage != "dev":
                raise ValueError("Baseline monitor must be frozen during development")
            e1(run, state, config, device, resume)
        elif experiment == "E2":
            e2(run, state, config, device, seeds or ([config["train"]["dev_seed"]] if stage == "dev" else config["train"]["main_paired_seeds"]), arms or ["true", "proxy"], resume)
        elif experiment in {"E3", "E4", "E5"}:
            if stage != "dev":
                access = Path("outputs") / ("sealed_access_" + experiment + ".json")
                if access.exists():
                    raise PermissionError("Sealed experiment access already recorded; investigate rather than adaptively retry")
                write_json(access, {"run": str(run.path), "started_at": utc_now(), "freeze_hash": file_hash("freeze.json")})
            evaluate_stage(run, state, config, device)
        else:
            from .extensions import run_extension
            run_extension(run, state, config, device)
        run.finish()
        state["experiments"][key] = {"status": "completed", "path": str(run.path)}
    except Exception as error:
        atomic_bytes(run.path / "logs" / "traceback.txt", traceback.format_exc().encode("utf-8"))
        run.finish("failed", str(error))
        state["experiments"][key] = {"status": "failed", "path": str(run.path), "reason": str(error)}
        save_state(config, state)
        raise
    save_state(config, state)
    return str(run.path)
