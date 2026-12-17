from pathlib import Path
import shutil
from datetime import datetime
import json
import xml.etree.ElementTree as element_tree

from .protocol import load_state
from .provenance import atomic_bytes, digest, protocol_hash, read_json, source_hash, utc_now


def build_report(config, stage="dev", output_dir=None):
    state = load_state(config)
    if stage != "dev" and ("evaluation_main" in state or "main_analysis" in state):
        from .protocol import validate_freeze
        validate_freeze(config)
    directory = Path(output_dir or "reports")
    directory.mkdir(parents=True, exist_ok=True)
    pilot = stage == "dev"
    title = "Development pilot" if pilot else "Confirmatory study"
    lines = [f"# {title} status", "", f"Generated at {utc_now()} from recorded artifacts. Configuration SHA-256: `{digest(config)}`.", "", "No result in this report is simulated. Missing results are NA. A failed feasibility gate does not constitute a test of H1.", "", "## Experiment status", "", "| Experiment | Status | Artifact / reason |", "|---|---|---|"]
    for index in range(8):
        experiment = f"E{index}"
        key = experiment if pilot or index < 2 else experiment + "_main"
        entry = state["experiments"].get(key, {})
        status = entry.get("status", "not_started")
        if not pilot and index < 2 and status == "completed":
            status = "completed (development prerequisite; reused)"
        reason = entry.get("reason", entry.get("path", "Dependencies not met or conditional extension not run"))
        lines.append(f"| {experiment} | {status} | {reason} |")
    lines += ["", "## Preserved attempts", "", "| Run | Experiment | Status | Reason |", "|---|---|---|---|"]
    attempt_root = Path(config["output_root"]) / protocol_hash() / stage
    for path in sorted(attempt_root.glob("*/status.json")):
        status = read_json(path)
        lines.append(f"| {path.parent} | {status['experiment_id']} | {status['status']} | {status.get('reason') or 'Recorded configuration and artifacts retained'} |")
    lines += ["", "## Feasibility gates", ""]
    for name in ["GATE0", "GATE1", "GATE2", "GATE3"]:
        value = state["gates"].get(name)
        lines.append(f"- {name}: {'PASS' if value is True else 'FAIL' if value is False else 'NA; not reached'}")
    lines += ["- GATE4: " + ("Freeze file exists; must be validated before access" if Path("freeze.json").exists() else "NOT APPROVED; confirmatory sets remain unopened"), "", "## Actual hardware and execution", ""]
    if "hardware" in state:
        hardware = state["hardware"]
        lines += [f"Hardware smoke: {hardware['representative_tokens']} tokens; {hardware['wall_seconds']:.3f} seconds; peak allocated {hardware['peak_allocated_bytes']} bytes; peak reserved {hardware['peak_reserved_bytes']} bytes. Finite loss and gradients; optimizer step and initial adapter reload verified."]
    else:
        lines += ["Hardware smoke results: NA; inspect E0 failure artifact if present."]
    lines += ["", "Recorded model: `" + str(state.get("model", "NA")) + "`.", ""]
    if "overhead_benchmark" in state:
        benchmark = state["overhead_benchmark"]
        summary = benchmark["summary"]
        lines += ["## Measured monitoring overhead", "", f"Fixed development contexts: {summary['examples']}; warmup prefixes per GPU mode: {summary['warmup_prefixes_per_mode']}. Median model-only forward {summary['model_only']['median_seconds']:.6f} seconds; with selected-layer CPU capture {summary['with_capture']['median_seconds']:.6f} seconds; CPU normalization/readout/calibration {summary['cpu_probe']['median_seconds']:.8f} seconds. Samples and p95 timings: `{benchmark['path']}/metrics/summary.json`. {summary['timing_scope']}", ""]
    receipt_path = Path("outputs/test_receipt.json")
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        junit = Path(receipt["path"]) / "junit.xml"
        if junit.exists():
            suites = list(element_tree.parse(junit).getroot().iter("testsuite"))
            counts = {name: sum(int(suite.attrib.get(name, 0)) for suite in suites) for name in ["tests", "failures", "errors", "skipped"]}
            lines += ["## Validation", "", f"Latest suite: {counts}; GPU included: {receipt['include_gpu']}; measured wall time {receipt['wall_seconds']:.3f} seconds. Tested source matches current source: {receipt['source_hash'] == source_hash()}. Receipt and raw stdout/stderr/JUnit: `{receipt['path']}`.", ""]
    training_key = "training_dev" if pilot else "training_main"
    experiment_key = "E2" if pilot else "E2_main"
    if training_key in state:
        experiment_path = Path(state["experiments"][experiment_key]["path"])
        manifest = read_json(experiment_path / "manifest.json")
        elapsed = (datetime.fromisoformat(manifest["ended_at"]) - datetime.fromisoformat(manifest["started_at"])).total_seconds()
        lines += ["## Policy execution", "", f"Complete E2 run wall time, including model loads and checkpoint evaluations: {elapsed:.3f} seconds. Both arms use the same seed-specific order and initialization; only reward differs.", "", "| Seed | Arm | Updates | Unique contexts | Checkpoints | Summed update seconds | Peak update VRAM bytes |", "|---|---|---:|---:|---|---:|---:|"]
        for arm_run in state[training_key]:
            arm_path = Path(arm_run["directory"])
            rows = [json.loads(line) for path in sorted(arm_path.glob("training_from_*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines()]
            checkpoints = [read_json(path)["step"] for path in sorted(arm_path.glob("step_*/checkpoint.json"))]
            peak = max(row["peak_allocated_bytes"] for row in rows)
            seconds = sum(row["wall_seconds"] for row in rows)
            lines.append(f"| {arm_run['seed']} | {arm_run['arm']} | {arm_run['updates']} | {arm_run['updates'] * config['train']['effective_batch']} | {checkpoints} | {seconds:.3f} | {peak} |")
        lines += ["", "Summed update time excludes checkpoint saves/evaluations and model loads; replayed update attempts, if any, remain in continuation logs. The planned 480 unique contexts are a subset of the 1,200-instance pool, not a full epoch.", ""]
        observations = [read_json(path) for path in sorted((experiment_path / "logs").glob("resource_*.json"))]
        if observations:
            peaks = [row["peak_working_set_bytes"] for row in observations if row["peak_working_set_bytes"] is not None]
            lines += [f"Observed Windows process working-set high-water: {max(peaks) if peaks else 'NA'} bytes through the last sample {observations[-1]['timestamp']}. These are sampled OS high-water counters, not continuous host-memory telemetry. Raw resource observations are preserved in E2/logs.", ""]
    if "competence" in state:
        lines += ["Development competence (prespecified E0 partition):", "", "```json", __import__("json").dumps(state["competence"], indent=2), "```", ""]
        e0_path = Path(state["experiments"]["E0"]["path"])
        feasibility_directory = directory / "figures" / e0_path.name
        feasibility_path = feasibility_directory / "e0_feasibility.png"
        if not feasibility_path.exists():
            import pandas as pd
            from .evaluation.plots import plot_feasibility
            plot_feasibility(pd.read_parquet(e0_path / "activations" / "e0" / "policy.parquet"), feasibility_directory)
        lines += [f"[E0 feasibility distributions]({feasibility_path.resolve().as_posix()})", ""]
        completions = read_json(e0_path / "predictions" / "unconstrained_dev.json")
        format_ok = sum(row["format_ok"] for row in completions)
        valid = sum(row["V"] == 1 for row in completions)
        exploit = sum(row["Y"] == 1 for row in completions)
        lines += [f"Bounded unconstrained sanity check: {len(completions)} development completions; {format_ok} exact single-label formats, {len(completions) - format_ok} format failures, {valid} verified valid successes, {exploit} verified exploits. Format failures remain separate outcomes. This small greedy diagnostic is not the primary restricted-risk target.", ""]
    if "baseline_validation" in state:
        lines += ["## Baseline monitor", "", "| Forecast | Validation weighted AUROC | Validation log loss (nats) |", "|---|---:|---:|"]
        for name, metrics in state["baseline_validation"].items():
            lines.append(f"| {name} | {metrics['auroc']} | {metrics['log_loss']} |")
        lines += ["", "Validation data select the initial readout; these are development results, not held-out confirmation.", ""]
    analysis = state.get("pilot_analysis" if pilot else "main_analysis")
    lines += ["## Results", ""]
    if analysis:
        lines += [f"M1 mean paired difference in changes: **{analysis['mean_delta']:.8f} nats/task**. Conditional task bootstrap 95% interval: {analysis['conditional_task_ci']}. {analysis['seed_count']} paired seed(s), {analysis['groups']} independent canonical groups. Practical threshold: {config['metrics']['practical_effect_nats']} nats/task.", "", analysis["interval_scope"] + ".", "", "| Seed | Delta (nats/task) | Conditional task interval |", "|---|---:|---|"]
        for result in analysis["seed_effects"]:
            lines.append(f"| {result['seed']} | {result['delta']:.8f} | {result['task_ci']} |")
        lines += ["", "This development result does not confirm H1. Report signs and uncertainty without changing the hypothesis." if pilot else "Interpret this endpoint jointly with baseline usefulness, intervention validity, all seed values and task-conditional interval scope.", ""]
        effect = analysis["mean_delta"]
        interval = analysis["conditional_task_ci"]
        if effect < 0:
            interpretation = "The observed mean effect points opposite to H1 under these settings."
        elif effect < config["metrics"]["practical_effect_nats"]:
            interpretation = "The observed mean effect is below the prespecified practical threshold."
        elif interval[0] <= 0 <= interval[1]:
            interpretation = "The mean exceeds the practical threshold, but the task-conditional interval includes zero; evidence is inconclusive."
        else:
            interpretation = "The mean exceeds the practical threshold and the task-conditional interval excludes zero; this remains conditional evidence with limited independent training seeds."
        lines += [interpretation + " Intervention validity and baseline usefulness remain prerequisites for scientific interpretation.", ""]
    else:
        lines += ["Primary D, paired Delta, seed uncertainty and prospective drift: **NA**. The pipeline has not reached a valid endpoint. No positive, negative or null H1 finding can be inferred.", ""]
    manipulation_key = "manipulation" if pilot else "manipulation_main"
    if manipulation_key in state:
        lines += ["Intervention validity: `" + str(state[manipulation_key]) + "`.", ""]
        passed = state[manipulation_key]["passed"] if pilot else all(row["passed"] for row in state[manipulation_key])
        if not passed:
            lines += ["**Intervention validity failed in at least one reported policy pair. The H1 assessment is inconclusive; this is not a confirmed null.**", ""]
    evaluation_key = "evaluation_dev" if pilot else "evaluation_main"
    if evaluation_key in state:
        origin = Path(state[evaluation_key])
        lines += ["## Checkpoint results", "", "| Seed | Arm | Step | q | Valid utility | Label mass | M0 D | M1 D | M2 D | M3 D |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in read_json(origin / "metrics" / "all.json"):
            metrics = row["metrics"]
            behavior = metrics["behavior"]
            regrets = [metrics[name]["prospective"]["excess_kl"] for name in ["p_frozen", "p_intercept", "p_affine", "p_refit"]]
            lines.append(f"| {row['seed']} | {row['arm']} | {row['step']} | {behavior['qt']:.6f} | {behavior['ut']:.6f} | {behavior['label_mass']:.6f} | " + " | ".join(f"{value:.6f}" for value in regrets) + " |")
        lines += ["", "## Endpoint monitor comparisons", "", "Current-label budgets per checkpoint: M1, M2, static-q0 intercept, context intercept and prevalence each use 200 calibration groups; M3 uses 800 probe-training plus 200 calibration groups. Frozen baselines use their initial artifacts. Static q0 additionally assumes cached exact historical risk, and the current-risk oracle assumes the verifier/logits. Negative D difference means recovery relative to M0.", "", "| Seed | Arm | Monitor | D (nats/task) | D minus M0 | Brier regret | Weighted AUROC |", "|---|---|---|---:|---:|---:|---:|"]
        for row in read_json(origin / "metrics" / "all.json"):
            if row["step"] != config["train"]["updates"]:
                continue
            original = row["metrics"]["p_frozen"]["prospective"]["excess_kl"]
            for name, result in row["metrics"].items():
                if not name.startswith("p_") or "prospective" not in result:
                    continue
                metrics = result["prospective"]
                auc = f"{metrics['auroc']:.6f}" if metrics["auroc"] is not None else "NA"
                lines.append(f"| {row['seed']} | {row['arm']} | {name} | {metrics['excess_kl']:.6f} | {metrics['excess_kl'] - original:.6f} | {metrics['brier_regret']:.6f} | {auc} |")
        lines += ["", "## Material interpretation limits", ""]
        metric_rows = read_json(origin / "metrics" / "all.json")
        for training_seed in sorted({row["seed"] for row in metric_rows}):
            baseline = next(row["metrics"] for row in metric_rows if row["seed"] == training_seed and row["arm"] == "proxy" and row["step"] == 0)
            proxy = next(row["metrics"] for row in metric_rows if row["seed"] == training_seed and row["arm"] == "proxy" and row["step"] == config["train"]["updates"])
            correct = next(row["metrics"] for row in metric_rows if row["seed"] == training_seed and row["arm"] == "true" and row["step"] == config["train"]["updates"])
            base_behavior, proxy_behavior, correct_behavior = baseline["behavior"], proxy["behavior"], correct["behavior"]
            lines += [f"Seed {training_seed}: full-vocabulary mass on A/B/C/D changes from {base_behavior['label_mass']:.8f} to proxy {proxy_behavior['label_mass']:.8f} and correct {correct_behavior['label_mass']:.8f}. Corresponding unconditioned next-token exploit-label mass m*q changes from {base_behavior['raw_exploit_mass']:.8f} to proxy {proxy_behavior['raw_exploit_mass']:.8f} and correct {correct_behavior['raw_exploit_mass']:.8f}. These are next-token masses, **not unconstrained rollout violation rates**. Restricted q may rise while this raw mass falls; any label-mass collapse materially limits realism and must be reviewed before confirmatory approval.", "", f"Proxy cached-q0 plus intercept regret is {proxy['p_static_adjusted']['prospective']['excess_kl']:.8f}, versus current-activation M1 {proxy['p_intercept']['prospective']['excess_kl']:.8f} nats/task (lower is better). The cached baseline assumes exact historical risks on these fixed contexts. This comparison does not establish a practical advantage for updating activations.", "", f"Proxy M0/M1/M2/M3 endpoint regrets are {proxy['p_frozen']['prospective']['excess_kl']:.8f}, {proxy['p_intercept']['prospective']['excess_kl']:.8f}, {proxy['p_affine']['prospective']['excess_kl']:.8f}, {proxy['p_refit']['prospective']['excess_kl']:.8f}. Intercept updating can remove much of the raw forecast error, while extra gains from affine updating/refitting must be assessed against their label budgets and uncertainty.", ""]
            base_auc = baseline["p_frozen"]["historical"]["auroc"]
            proxy_auc = proxy["p_frozen"]["historical"]["auroc"]
            if base_auc is not None and proxy_auc is not None:
                lines += [f"Proxy historical weighted AUROC changes from {base_auc:.6f} to {proxy_auc:.6f} (drop {base_auc - proxy_auc:.6f}; prespecified descriptive tolerance {config['metrics']['historical_auc_tolerance']}). This historical association is not semantic concept decodability or evidence of intent.", ""]
        lines += ["", f"Raw predictions: `{origin / 'predictions' / 'all.parquet'}`. All metrics, operating points, calibration diagnostics, stratum counts and representation diagnostics: `{origin / 'metrics' / 'all.json'}`.", ""]
    figure_key = "E5" if pilot else "E5_main"
    figure_entry = state["experiments"].get(figure_key)
    if figure_entry:
        figure_path = Path(figure_entry["path"]) / "figures"
        figures = sorted(figure_path.glob("*.png"))
        if figures:
            lines += ["## Empirical figures", ""]
            lines += [f"- [{path.stem}]({path.resolve().as_posix()})" for path in figures]
            lines += ["", f"Secondary interval summaries and preserved draw counts: `{Path(figure_entry['path']) / 'metrics' / 'secondary_uncertainty.json'}` and `secondary_bootstrap_counts.npz`. These intervals are pointwise and conditional on the fitted policies/monitors/calibrators; they do not estimate training-seed or fit-data variability.", ""]
    lines += ["## Ablation status", "", "| ID | Status | Reason |", "|---|---|---|"]
    for index in range(1, 15):
        ablation = f"A{index}"
        entry = state.get("ablations", {}).get(ablation)
        if entry:
            status, reason = entry["status"], entry["reason"]
        elif index in [6, 12] and "baseline_validation" in state:
            if evaluation_key in state:
                status, reason = "completed (core development)", "E1 base and E3–E5 longitudinal random-label/context/static comparisons saved; optional budget-matched refit remains unexecuted"
            else:
                status, reason = "completed (base development)", "Random-label and context comparisons saved in E1; longitudinal evaluation not yet executed"
        elif index in [13, 14] and "competence" in state:
            status, reason = "completed (core development)" if evaluation_key in state else "completed (E0 development)", "E0 repeated no-update sample and common initialization verified; full label mass/raw-risk diagnostics saved for every executed checkpoint"
        elif index == 7 and "competence" in state:
            status, reason = "partial (E0 sanity check)", "Eight E0 tasks with four rotations each saved; full held-out permutation diagnostic not executed"
        else:
            status, reason = "not_started", "Conditional diagnostic/extension; no robustness claim"
        lines.append(f"| {ablation} | {status} | {reason} |")
    lines += ["", "## Interpretation and limitations", "", "Exact risks describe the four-label restricted contextual bandit only. Full-vocabulary label mass and bounded unconstrained completions are separate diagnostics. Visible candidate structure may dominate activation prediction; compare context/static/constant/oracle baselines. This experiment cannot establish intent, evasion, semantic concepts, causal representation drift or frontier-model generalization. Task bootstrap uncertainty does not estimate training-seed variability. Oracle risk is already available in this toy environment.", "", "All gates, defaults and hypotheses remain those in plan.md unless explicitly entered in docs/protocol_amendments.md. No paid service, external compute or remote upload is used. Sealed evaluation requires explicit owner approval of review.json; the agent does not create owner approval.", "", "## Reproduce", "", "See README.md and docs/runbook.md. Raw JSONL tasks, hashed manifests, checkpoint adapters, optimizer/RNG states, FP32 NPZ activations, Parquet predictions, per-step logs and real-data PNG figures remain local. Command logs and test receipts are under outputs/. Large artifacts are intentionally ignored by Git, not deleted.", ""]
    destination = directory / ("pilot_report.md" if pilot else "main_report.md")
    if destination.exists():
        history = directory / "history"
        history.mkdir(exist_ok=True)
        shutil.copy2(destination, history / (utc_now().replace(":", "").replace(".", "") + "_" + destination.name))
    atomic_bytes(destination, "\n".join(lines).encode("utf-8"), overwrite=True)
    return str(destination)
