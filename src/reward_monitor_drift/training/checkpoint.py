import hashlib
import io
from pathlib import Path

import torch

from ..provenance import atomic_bytes, digest, file_hash, read_json, write_json


def tensor_state_hash(state):
    hasher = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        hasher.update(name.encode("utf-8"))
        hasher.update(str(tuple(tensor.shape)).encode("ascii"))
        hasher.update(str(tensor.dtype).encode("ascii"))
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def adapter_hash(model):
    return tensor_state_hash({name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad})


def save_checkpoint(model, optimizer, scaler, path, identity, step):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(temporary, safe_serialization=True)
    state = {"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "step": step, "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    buffer = io.BytesIO()
    torch.save(state, buffer)
    atomic_bytes(temporary / "training.pt", buffer.getvalue())
    write_json(temporary / "checkpoint.json", {"identity": identity, "identity_hash": digest(identity), "step": step, "adapter_tensor_hash": adapter_hash(model), "files": {file.name: file_hash(file) for file in sorted(temporary.iterdir()) if file.is_file()}})
    temporary.rename(path)
    return read_json(path / "checkpoint.json")


def restore_checkpoint(model, optimizer, scaler, path, identity):
    from peft import load_peft_weights, set_peft_model_state_dict
    path = Path(path)
    manifest = read_json(path / "checkpoint.json")
    if manifest["identity_hash"] != digest(identity) or manifest["identity"] != identity:
        raise ValueError("Resume configuration, dataset, initialization, or code mismatch")
    for name, expected in manifest["files"].items():
        if file_hash(path / name) != expected:
            raise ValueError("Checkpoint file hash mismatch")
    weights = load_peft_weights(str(path), device="cpu")
    set_peft_model_state_dict(model, weights)
    if adapter_hash(model) != manifest["adapter_tensor_hash"]:
        raise ValueError("Adapter checkpoint round trip mismatch")
    state = torch.load(path / "training.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"]
