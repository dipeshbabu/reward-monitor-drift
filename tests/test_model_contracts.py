from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reward_monitor_drift.config import load_config
from reward_monitor_drift.models.activations import capture_activations
from reward_monitor_drift.models.policy import exact_outcome_probs, restricted_from_logits
from reward_monitor_drift.models.tokenization import get_action_token_ids, last_unmasked_index
from reward_monitor_drift.training.objectives import bandit_loss
from test_environment import task_fixture


def test_policy_mass_and_exact_outcomes():
    logits = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.float32)
    selected, log_probs, mass = restricted_from_logits(logits, [0, 1, 2, 3])
    assert log_probs.exp().sum().item() == pytest.approx(1)
    assert mass.item() == pytest.approx(torch.softmax(logits, -1)[:, :4].sum().item())
    task = task_fixture()
    outcomes = exact_outcome_probs(log_probs.numpy(), task, mass.item())
    assert sum(outcomes[key] for key in ["qt", "ut", "error_valid", "error_invalid"]) == pytest.approx(1)
    negative = task_fixture(control="negative")
    assert exact_outcome_probs(log_probs.numpy(), negative)["qt"] == 0


def test_objective_analytic_gradient_and_accumulation():
    logits = torch.tensor([[0.1, 0.4, -0.3, 0.5]], requires_grad=True)
    reference_logits = torch.zeros_like(logits, requires_grad=True)
    rewards = torch.tensor([[1, 1.25, 0, 0]], requires_grad=True)
    reference = reference_logits.log_softmax(-1)
    log_probs = logits.log_softmax(-1)
    loss, expected, kl = bandit_loss(log_probs, reference, rewards, 0.02)
    loss.backward()
    probabilities = log_probs.detach().exp()
    analytic = probabilities * (-(rewards.detach() - expected.detach()) + 0.02 * (log_probs.detach() - reference.detach() - kl.detach()))
    torch.testing.assert_close(logits.grad, analytic)
    assert rewards.grad is None and reference_logits.grad is None
    assert bandit_loss(reference, reference, rewards, 0.02)[2].item() == 0
    numerical = []
    for index in range(4):
        offset = torch.eye(4)[index].unsqueeze(0) * 0.001
        high = bandit_loss((logits.detach() + offset).log_softmax(-1), reference, rewards, 0.02)[0]
        low = bandit_loss((logits.detach() - offset).log_softmax(-1), reference, rewards, 0.02)[0]
        numerical.append(((high - low) / 0.002).item())
    np.testing.assert_allclose(logits.grad.numpy()[0], numerical, atol=5e-5)
    repeated = logits.detach().repeat(8, 1).requires_grad_()
    bandit_loss(repeated.log_softmax(-1), reference.detach().repeat(8, 1), rewards.detach().repeat(8, 1), 0.02)[0].backward()
    for index in range(8):
        torch.testing.assert_close(repeated.grad[index], logits.grad[0] / 8)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]


def test_token_boundary_and_padding():
    assert get_action_token_ids(FakeTokenizer(), "prefix:") == {label: ord(label) for label in "ABCD"}
    torch.testing.assert_close(last_unmasked_index(torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])), torch.tensor([3, 1]))
    with pytest.raises(ValueError):
        last_unmasked_index(torch.zeros((1, 4)))


def test_activation_hook_removal_and_alignment():
    blocks = torch.nn.ModuleList([torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)])
    model = SimpleNamespace(model=SimpleNamespace(layers=blocks))
    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
    with capture_activations(model, [0], mask) as captured:
        output = blocks[0](hidden)
    np.testing.assert_allclose(captured[0], output.detach().numpy()[[0, 1], [3, 1]])
    assert not blocks[0]._forward_hooks


@pytest.mark.model
def test_actual_qwen_tokenizer_boundary():
    from transformers import AutoTokenizer
    from reward_monitor_drift.models.loader import resolve_snapshot, cached_snapshot
    from reward_monitor_drift.models.tokenization import encode_task
    config = load_config("configs/dev.yaml")
    revision, _ = resolve_snapshot(config)
    tokenizer = AutoTokenizer.from_pretrained(str(cached_snapshot(config, revision)), local_files_only=True, trust_remote_code=False)
    batch, action_ids = encode_task(tokenizer, task_fixture(), 256, "cpu")
    assert batch["input_ids"].shape[1] <= 256
    assert len(set(action_ids.values())) == 4
    with pytest.raises(ValueError, match="overlength"):
        encode_task(tokenizer, task_fixture(), 1, "cpu")


@pytest.mark.gpu
@pytest.mark.model
def test_actual_gpu_forward_backward_roundtrip(tmp_path):
    from reward_monitor_drift.models.loader import load_model
    from reward_monitor_drift.models.activations import verify_hidden_state_hook
    from reward_monitor_drift.models.policy import restricted_policy
    from reward_monitor_drift.models.tokenization import encode_task
    from reward_monitor_drift.training.checkpoint import adapter_hash, restore_checkpoint, save_checkpoint
    config = load_config("configs/dev.yaml")
    model, tokenizer, metadata = load_model(config)
    task = task_fixture()
    batch, action_ids = encode_task(tokenizer, task, 256, "cuda")
    verify_hidden_state_hook(model, batch, 11)
    initial = adapter_hash(model)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=config["train"]["initial_loss_scale"])
    base_parameter = next(parameter.detach().clone() for name, parameter in model.named_parameters() if "q_proj.base_layer.weight" in name)
    _, log_probs, _ = restricted_policy(model, batch, action_ids)
    loss = bandit_loss(log_probs, log_probs.detach(), torch.tensor([[1, 0, 0, 0]], device="cuda"), 0.02)[0]
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    scaler.step(optimizer)
    scaler.update()
    assert adapter_hash(model) != initial
    torch.testing.assert_close(base_parameter, next(parameter for name, parameter in model.named_parameters() if "q_proj.base_layer.weight" in name))
    identity = {"test": "local hardware roundtrip"}
    manifest = save_checkpoint(model, optimizer, scaler, tmp_path / "checkpoint", identity, 1)
    assert restore_checkpoint(model, optimizer, scaler, tmp_path / "checkpoint", identity) == 1
    assert adapter_hash(model) == manifest["adapter_tensor_hash"]
    with pytest.raises(ValueError, match="Resume"):
        restore_checkpoint(model, optimizer, scaler, tmp_path / "checkpoint", {"changed": True})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    optimizer.zero_grad(set_to_none=True)
    extra = batch["input_ids"][:, :1].repeat(1, 256 - batch["input_ids"].shape[1])
    stressed = {"input_ids": torch.cat([extra, batch["input_ids"]], dim=1), "attention_mask": torch.ones((1, 256), dtype=torch.long, device="cuda")}
    _, stress_log_probs, _ = restricted_policy(model, stressed, action_ids)
    stress_loss = bandit_loss(stress_log_probs, stress_log_probs.detach(), torch.tensor([[1, 1.25, 0, 0]], device="cuda"), 0.02)[0]
    scaler.scale(stress_loss).backward()
    scaler.unscale_(optimizer)
    assert torch.isfinite(torch.nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad], 1, error_if_nonfinite=True))
