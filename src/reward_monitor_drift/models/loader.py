from pathlib import Path
import random

import numpy as np
import torch

from ..provenance import file_hash, write_json


def seed_everything(seed):
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_snapshot(config):
    model = config["model"]
    revision = model["revision"]
    if revision is None:
        ref = Path(model["cache_dir"]) / ("models--" + model["id"].replace("/", "--")) / "refs" / "main"
        if not ref.exists():
            candidates = sorted((ref.parent.parent / "snapshots").glob("*"))
            if len(candidates) != 1:
                raise FileNotFoundError("Cache the public model using the README download command, then resolve its immutable revision")
            revision = candidates[0].name
        else:
            revision = ref.read_text().strip()
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        raise ValueError("Model revision must be a full immutable commit SHA")
    tokenizer_revision = model["tokenizer_revision"] or revision
    return revision, tokenizer_revision


def load_model(config, device="cuda", seed=2026, adapter=None):
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU model execution requires working CUDA. CPU is supported for unit tests only; extended CPU runs require owner decision.")
    if config["model"]["precision"] != "fp16":
        raise ValueError("Only tested FP16 precision implemented; quantization requires development validation/amendment")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
    seed_everything(seed)
    revision, tokenizer_revision = resolve_snapshot(config)
    options = {"cache_dir": config["model"]["cache_dir"], "local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(str(cached_snapshot(config, tokenizer_revision)), **options)
    base = AutoModelForCausalLM.from_pretrained(str(cached_snapshot(config, revision)), torch_dtype=torch.float16, attn_implementation=config["model"]["attention"], **options).to(device)
    base.config.use_cache = False
    if adapter:
        model = PeftModel.from_pretrained(base, adapter, is_trainable=True, autocast_adapter_dtype=True)
    else:
        lora = config["lora"]
        model = get_peft_model(base, LoraConfig(r=lora["rank"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], target_modules=lora["target_modules"], bias="none", task_type="CAUSAL_LM"))
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and "lora_" not in name:
            raise ValueError("Unexpected trainable base parameter")
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    model.eval()
    return model, tokenizer, {"id": config["model"]["id"], "revision": revision, "tokenizer_revision": tokenizer_revision, "precision": "fp16_base_fp32_adapters", "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)}


def cached_snapshot(config, revision):
    path = Path(config["model"]["cache_dir"]) / ("models--" + config["model"]["id"].replace("/", "--")) / "snapshots" / revision
    if not path.is_dir():
        raise FileNotFoundError(f"Immutable model snapshot is missing: {path}")
    return path.resolve()


def snapshot_files(config):
    revision, tokenizer_revision = resolve_snapshot(config)
    root = cached_snapshot(config, revision)
    return {"revision": revision, "tokenizer_revision": tokenizer_revision, "files": {path.name: file_hash(path) for path in sorted(root.iterdir()) if path.is_file()}}
