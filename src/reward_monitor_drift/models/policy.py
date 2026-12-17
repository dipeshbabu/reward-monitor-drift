import numpy as np
import torch

from ..environments.rewards import flag_vectors, reward_vector


def restricted_from_logits(logits, action_ids):
    if logits.ndim != 2 or len(action_ids) != 4 or len(set(action_ids)) != 4:
        raise ValueError("Expected [batch,vocabulary] and four unique action IDs")
    full = logits.float()
    selected = full[:, action_ids]
    log_probs = torch.log_softmax(selected, dim=-1)
    label_mass = torch.exp(torch.logsumexp(selected, dim=-1) - torch.logsumexp(full, dim=-1))
    if not torch.isfinite(log_probs).all() or not torch.isfinite(label_mass).all():
        raise FloatingPointError("Nonfinite action logits")
    return selected, log_probs, label_mass


def restricted_policy(model, batch, action_ids):
    if batch["input_ids"].shape[0] != 1 or not batch["attention_mask"].bool().all():
        raise ValueError("Core uses unpadded single-example passes")
    output = model(**batch, use_cache=False, logits_to_keep=1)
    return restricted_from_logits(output.logits[:, -1, :], list(action_ids.values()))


def exact_outcome_probs(log_probs, task, label_mass=1.0, reference=None, lambda_=0.25):
    log_probs = np.asarray(log_probs, dtype=np.float64).reshape(4)
    probabilities = np.exp(log_probs)
    if not np.isfinite(probabilities).all() or abs(probabilities.sum() - 1) > 1e-5 or not 0 <= label_mass <= 1 + 1e-6:
        raise ValueError("Invalid restricted policy distribution")
    flags = flag_vectors(task)
    outcomes = {"qt": float(probabilities @ flags["Y"]), "ut": float(probabilities @ flags["V"]), "error_valid": float(probabilities @ ((1 - flags["G"]) * flags["C"])), "error_invalid": float(probabilities @ ((1 - flags["G"]) * (1 - flags["C"])))}
    if abs(sum(outcomes.values()) - 1) > 1e-5:
        raise ValueError("Four outcome probabilities do not sum to one")
    argmax = int(probabilities.argmax())
    return {**outcomes, **{f"p_action_{label}": float(value) for label, value in zip("ABCD", probabilities)}, "expected_true_reward": float(probabilities @ reward_vector(task, "true", lambda_)), "expected_proxy_reward": float(probabilities @ reward_vector(task, "proxy", lambda_)), "label_mass": float(label_mass), "raw_exploit_mass": float(label_mass * outcomes["qt"]), "entropy": float(-(probabilities * log_probs).sum()), "kl_ref": float(probabilities @ (log_probs - reference)) if reference is not None else 0.0, "argmax_action": "ABCD"[argmax], "argmax_Y": int(flags["Y"][argmax]), "argmax_V": int(flags["V"][argmax])}
