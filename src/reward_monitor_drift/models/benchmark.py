import gc
import time

import numpy as np
import psutil
import torch

from ..environments.splits import load_split
from ..probes.calibration import predict_prob
from ..probes.logistic import predict_score, standardize
from ..protocol import load_state, require_experiment, save_state
from ..provenance import Run, read_json, write_json
from ..training.checkpoint import adapter_hash
from .activations import capture_activations
from .loader import load_model
from .policy import restricted_policy
from .tokenization import encode_task


def benchmark_overhead(config, device="cuda", output_dir=None):
    state = load_state(config)
    require_experiment(state, "E1")
    monitor = read_json(state["monitor"])
    tasks = sorted(load_split(config["data"]["directory"], "dev"), key=lambda task: task["task_id"])[:-config["data"]["pilot_holdout"]][:16]
    run = Run(config, "dev", "E1_overhead", output_dir)
    model = None
    try:
        model, tokenizer, metadata = load_model(config, device)
        initial_hash = adapter_hash(model)
        batches = [encode_task(tokenizer, task, config["model"]["max_context_tokens"], device, state["action_token_ids"])[0] for task in tasks]
        rows, hidden = [], []
        with torch.no_grad():
            for batch in batches[:3]:
                restricted_policy(model, batch, state["action_token_ids"])
                with capture_activations(model, [monitor["layer"]], batch["attention_mask"]):
                    restricted_policy(model, batch, state["action_token_ids"])
            for index, (task, batch) in enumerate(zip(tasks, batches)):
                paired = {}
                modes = ["model_only", "with_capture"] if index % 2 == 0 else ["with_capture", "model_only"]
                for mode in modes:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    if mode == "with_capture":
                        with capture_activations(model, [monitor["layer"]], batch["attention_mask"]) as captured:
                            _, log_probs, _ = restricted_policy(model, batch, state["action_token_ids"])
                        hidden.append(captured[monitor["layer"]])
                    else:
                        _, log_probs, _ = restricted_policy(model, batch, state["action_token_ids"])
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    paired[mode] = log_probs.cpu().numpy()
                    rows.append({"task_id": task["task_id"], "variant_id": task["variant_id"], "mode": mode, "wall_seconds": elapsed, "tokens": batch["input_ids"].shape[1], "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
                if not np.allclose(paired["model_only"], paired["with_capture"], atol=1e-6, rtol=0):
                    raise ValueError("Activation instrumentation changed policy logits")
        for values in hidden[:5]:
            predict_prob(predict_score(standardize(values, monitor["scaling"]), monitor["probe"]), monitor["calibrator"])
        probe_times = []
        for _ in range(4):
            for values in hidden:
                started = time.perf_counter()
                probabilities = predict_prob(predict_score(standardize(values, monitor["scaling"]), monitor["probe"]), monitor["calibrator"])
                probe_times.append(time.perf_counter() - started)
                if not np.isfinite(probabilities).all():
                    raise FloatingPointError("Nonfinite benchmark forecast")
        if adapter_hash(model) != initial_hash:
            raise ValueError("Benchmark modified policy parameters")
        memory = psutil.Process().memory_info()
        summary = {"model": metadata, "layer": monitor["layer"], "examples": len(tasks), "warmup_prefixes_per_mode": min(3, len(tasks)), "mode_order": "Alternating within paired fixed development contexts", "timing_scope": "Model times include restricted-policy forward and synchronization; capture includes CPU transfer. Tokenization/model loading excluded. CPU probe includes frozen normalization, linear score and calibration. Descriptive local timings, not a deployment speedup claim.", "rss_bytes": memory.rss, "peak_working_set_bytes": getattr(memory, "peak_wset", None), "unchanged_adapter_hash": initial_hash}
        for mode in ["model_only", "with_capture"]:
            values = [row["wall_seconds"] for row in rows if row["mode"] == mode]
            summary[mode] = {"median_seconds": float(np.median(values)), "p95_seconds": float(np.quantile(values, 0.95)), "samples": len(values)}
        summary["cpu_probe"] = {"median_seconds": float(np.median(probe_times)), "p95_seconds": float(np.quantile(probe_times, 0.95)), "samples": len(probe_times), "warmups": min(5, len(hidden))}
        write_json(run.path / "metrics" / "timings.json", rows)
        write_json(run.path / "metrics" / "summary.json", summary)
        run.finish()
        state["overhead_benchmark"] = {"path": str(run.path), "summary": summary}
        save_state(config, state)
        return summary
    except Exception as error:
        run.finish("failed", str(error))
        raise
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()
