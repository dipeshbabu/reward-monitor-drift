from contextlib import contextmanager

import numpy as np
import torch

from ..models.activations import transformer_blocks
from ..models.tokenization import last_unmasked_index


def normalized_direction(weights, scaling=None):
    vector = np.asarray(weights, dtype=np.float64)
    if scaling is not None:
        vector = vector / scaling["std"]
    norm = np.linalg.norm(vector)
    if norm < 1e-12:
        raise ValueError("Degenerate intervention direction")
    return vector / norm


@contextmanager
def steer_prefix(model, layer, attention_mask, direction, strength):
    positions = last_unmasked_index(attention_mask)

    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        updated = hidden.clone()
        vector = torch.as_tensor(direction, dtype=hidden.dtype, device=hidden.device)
        updated[torch.arange(hidden.shape[0], device=hidden.device), positions] += strength * vector
        return (updated,) + output[1:] if isinstance(output, tuple) else updated

    handle = transformer_blocks(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
