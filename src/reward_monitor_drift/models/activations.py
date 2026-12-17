from contextlib import contextmanager

import torch

from .tokenization import last_unmasked_index


def transformer_blocks(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model.layers


def candidate_layers(model, fractions):
    depth = len(transformer_blocks(model))
    return sorted({round(fraction * (depth - 1)) for fraction in fractions})


@contextmanager
def capture_activations(model, layers, attention_mask):
    captured = {}
    handles = []
    last = last_unmasked_index(attention_mask)

    def make_hook(layer):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[layer] = hidden[torch.arange(hidden.shape[0], device=hidden.device), last].detach().float().cpu().numpy().copy()
        return hook

    try:
        for layer in layers:
            handles.append(transformer_blocks(model)[layer].register_forward_hook(make_hook(layer)))
        yield captured
        if set(captured) != set(layers):
            raise RuntimeError("Missing post-block activation hook")
    finally:
        for handle in handles:
            handle.remove()


def verify_hidden_state_hook(model, batch, layer):
    depth = len(transformer_blocks(model))
    if layer >= depth - 1:
        raise ValueError("Hidden-state comparison must precede final model norm")
    with torch.no_grad(), capture_activations(model, [layer], batch["attention_mask"]) as captured:
        output = model(**batch, use_cache=False, output_hidden_states=True, logits_to_keep=1)
    expected = output.hidden_states[layer + 1][:, -1].float().cpu().numpy()
    import numpy as np
    if not np.allclose(captured[layer], expected, atol=1e-5, rtol=1e-5):
        raise ValueError("Post-block hook/index disagrees with hidden states")
    return {"layer": layer, "semantics": "0-based post-transformer-block residual, final prefix token, before final model norm", "max_absolute_difference": float(np.max(np.abs(captured[layer] - expected)))}
