import hashlib
import io
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_bytes(path, payload, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite preserved artifact: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value, overwrite=False):
    atomic_bytes(path, canonical(value) + b"\n", overwrite)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_files(root="."):
    root = Path(root)
    paths = [root / "pyproject.toml", root / "plan.md"]
    paths += sorted((root / "src").rglob("*.py")) + sorted((root / "tests").rglob("*.py"))
    paths += sorted((root / "configs").glob("*.yaml")) + sorted((root / "docs").glob("*.md"))
    paths += [root / "requirements.lock"]
    return [path for path in paths if path.is_file()]


def source_hash(root="."):
    root = Path(root)
    return digest({str(path.relative_to(root)).replace("\\", "/"): file_hash(path) for path in source_files(root)})


def archive_source(path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in source_files():
            archive.write(source, str(source).replace("\\", "/"))
    atomic_bytes(path, buffer.getvalue())


def system_info():
    names = ["torch", "transformers", "peft", "numpy", "scipy", "scikit-learn", "pandas", "pyarrow", "matplotlib", "PyYAML", "pytest", "huggingface-hub", "safetensors"]
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    info = {"python": sys.version, "executable": sys.executable, "os": platform.platform(), "packages": versions, "numerical_environment": {name: os.environ.get(name) for name in ["CUBLAS_WORKSPACE_CONFIG", "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS"]}}
    try:
        import psutil
        info.update(ram_bytes=psutil.virtual_memory().total, cpu=platform.processor())
    except ImportError:
        info["ram_bytes"] = None
    try:
        import torch
        info.update(cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            info.update(gpu=properties.name, vram_bytes=properties.total_memory, capability=list(torch.cuda.get_device_capability(0)))
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
        info["nvidia_smi"] = result.stdout.strip()
    except (ImportError, OSError, subprocess.TimeoutExpired) as error:
        info["hardware_error"] = str(error)
    return info


def git_info():
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return {"commit": result.stdout.strip() if result.returncode == 0 else "unborn", "source_hash": source_hash()}


def protocol_hash():
    return file_hash("plan.md")


class Run:
    def __init__(self, config, stage, experiment, output_dir=None):
        self.config = config
        self.stage = stage
        self.experiment = experiment
        self.path = Path(output_dir) if output_dir else Path(config["output_root"]) / protocol_hash() / stage / (utc_now().replace(":", "").replace(".", "") + "_" + experiment)
        self.path.mkdir(parents=True, exist_ok=False)
        for name in ["logs", "metrics", "activations", "predictions", "checkpoints", "figures"]:
            (self.path / name).mkdir()
        self.manifest = {"schema_version": 1, "run_id": self.path.name, "experiment_id": experiment, "stage": stage, "protocol_hash": protocol_hash(), "config_hash": digest(config), "config": config, "code": git_info(), "system": system_info(), "started_at": utc_now(), "command": subprocess.list2cmdline(sys.argv), "outputs": [], "errors": []}
        write_json(self.path / "manifest.json", self.manifest)
        archive_source(self.path / "source_snapshot.zip")
        self.status("running")
        self.stdout = sys.stdout
        self.stderr = sys.stderr
        self.stdout_log = (self.path / "logs" / "stdout.log").open("x", encoding="utf-8")
        self.stderr_log = (self.path / "logs" / "stderr.log").open("x", encoding="utf-8")
        sys.stdout = StreamTee(self.stdout, self.stdout_log)
        sys.stderr = StreamTee(self.stderr, self.stderr_log)

    def status(self, status, reason=None, exit_status=None):
        write_json(self.path / "status.json", {"status": status, "reason": reason, "exit_status": exit_status, "timestamp": utc_now(), "experiment_id": self.experiment, "stage": self.stage}, overwrite=True)

    def finish(self, status="completed", reason=None):
        sys.stdout = self.stdout
        sys.stderr = self.stderr
        self.stdout_log.close()
        self.stderr_log.close()
        self.manifest["ended_at"] = utc_now()
        self.manifest["outputs"] = [{"path": str(path.relative_to(self.path)), "sha256": file_hash(path)} for path in sorted(self.path.rglob("*")) if path.is_file() and path.name not in {"manifest.json", "status.json"}]
        if reason:
            self.manifest["errors"].append(reason)
        write_json(self.path / "manifest.json", self.manifest, overwrite=True)
        self.status(status, reason, 0 if status == "completed" else 1)


class StreamTee:
    def __init__(self, original, stream):
        self.original = original
        self.stream = stream

    def write(self, value):
        self.original.write(value)
        self.stream.write(value)
        self.stream.flush()
        return len(value)

    def flush(self):
        self.original.flush()
        self.stream.flush()

    def isatty(self):
        return False
