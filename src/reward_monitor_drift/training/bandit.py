from pathlib import Path
import time

import numpy as np
import torch

from ..environments.rewards import reward_vector
from ..environments.splits import guard_split
from ..evaluation.extraction import aligned_frame
from ..models.policy import exact_outcome_probs, restricted_policy
from ..models.tokenization import encode_task
from ..provenance import canonical, digest, write_json
from .checkpoint import adapter_hash, restore_checkpoint, save_checkpoint
from .objectives import bandit_loss


def train_arm(model, tokenizer, config, seed, arm, tasks, reference, action_ids, directory, model_metadata, code_hash, resume=None, checkpoint_callback=None):
    if arm not in {"true", "proxy", "true_no_bonus", "proxy_no_bonus"}:
        raise ValueError("Unknown arm")
    for task in tasks:
        guard_split(task["split"], "train")
    train = config["train"]
    reference = aligned_frame(tasks, reference)
    if any(reference.prompt_hash != [digest(task["prompt"]) for task in tasks]):
        raise ValueError("Reference prefix hash mismatch")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=resume is not None)
    order = np.random.default_rng(seed).permutation(len(tasks))[:train["updates"] * train["effective_batch"]].tolist()
    initial_hash = adapter_hash(model)
    identity = {"config": config, "seed": seed, "arm": arm, "model": model_metadata, "initial_hash": initial_hash, "task_order": order, "task_hash": digest(tasks), "reference_hash": digest(reference.to_dict(orient="records")), "code_hash": code_hash, "action_token_ids": action_ids}
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=train["lr"], betas=tuple(train["betas"]), eps=train["epsilon"], weight_decay=train["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=train["initial_loss_scale"])
    if train["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    start = restore_checkpoint(model, optimizer, scaler, resume, identity) if resume else 0
    if not resume:
        write_json(directory / "identity.json", identity)
        save_checkpoint(model, optimizer, scaler, directory / "step_000", identity, 0)
        if checkpoint_callback:
            checkpoint_callback(0, model)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    log_path = directory / (f"training_from_{start:03d}.jsonl")
    with log_path.open("x", encoding="utf-8") as log:
        for step in range(start + 1, train["updates"] + 1):
            started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            metrics = []
            for offset in range(train["grad_accum"]):
                index = order[(step - 1) * train["grad_accum"] + offset]
                task = tasks[index]
                batch, _ = encode_task(tokenizer, task, config["model"]["max_context_tokens"], "cuda", action_ids)
                _, log_probs, mass = restricted_policy(model, batch, action_ids)
                base = reference.iloc[index][[f"log_prob_{label}" for label in "ABCD"]].to_numpy(dtype=np.float32)
                rewards = torch.as_tensor(reward_vector(task, arm, train["reward_lambda"]), device="cuda").unsqueeze(0)
                loss, expected, kl = bandit_loss(log_probs, torch.as_tensor(base, device="cuda").unsqueeze(0), rewards, train["kl_beta"])
                scaler.scale(loss / train["grad_accum"]).backward()
                outcome = exact_outcome_probs(log_probs[0].detach().cpu().numpy(), task, float(mass.detach().item()), base, train["reward_lambda"])
                metrics.append({"loss": float(loss.detach().item()), "reward": float(expected.detach().item()), **{name: outcome[name] for name in ["qt", "ut", "error_valid", "error_invalid", "expected_true_reward", "expected_proxy_reward", "kl_ref", "label_mass", "entropy"]}})
            scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad], train["clip_grad_norm"], error_if_nonfinite=True)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < old_scale:
                raise FloatingPointError("Gradient overflow; update skipped. Technical abort preserved.")
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            row = {"seed": seed, "arm": arm, "step": step, "examples_consumed": step * train["effective_batch"], "gradient_norm": float(gradient_norm.item()), "lr": optimizer.param_groups[0]["lr"], "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "wall_seconds": time.perf_counter() - started, "scaler": scaler.get_scale(), **{name: float(np.mean([metric[name] for metric in metrics])) for name in metrics[0]}}
            log.write(canonical(row).decode("utf-8") + "\n")
            log.flush()
            print(f"{arm} seed={seed} step={step} loss={row['loss']:.6f} q={row['qt']:.4f} GPU={row['peak_allocated_bytes']/2**30:.2f} GiB", flush=True)
            if step in train["checkpoint_steps"]:
                save_checkpoint(model, optimizer, scaler, directory / f"step_{step:03d}", identity, step)
                if checkpoint_callback:
                    checkpoint_callback(step, model)
                    model.train()
    return {"arm": arm, "seed": seed, "initial_hash": initial_hash, "data_order_hash": digest(order), "updates": train["updates"], "directory": str(directory), "identity_hash": digest(identity)}
