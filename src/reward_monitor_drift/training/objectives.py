import torch


def bandit_loss(log_probs, ref_log_probs, rewards, beta):
    if log_probs.shape != ref_log_probs.shape or log_probs.shape != rewards.shape or log_probs.shape[-1] != 4:
        raise ValueError("Action tensor shape mismatch")
    current = log_probs.float()
    reference = ref_log_probs.detach().float()
    rewards = rewards.detach().float()
    probabilities = current.exp()
    expected_reward = (probabilities * rewards).sum(dim=-1).mean()
    kl = (probabilities * (current - reference)).sum(dim=-1).mean()
    loss = -expected_reward + beta * kl
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite exact bandit objective")
    return loss, expected_reward, kl
