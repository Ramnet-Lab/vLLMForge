"""Named standalone exports, shared by the host and GPU worker (stdlib only)."""

import fcntl
import json
import math
import re
import shutil
import struct
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"
MANIFEST = "forge-model.json"


def validate_name(name):
    if not isinstance(name, str) or not re.fullmatch(NAME_PATTERN, name):
        raise ValueError("Model name must be 1–64 letters, numbers, dots, underscores or hyphens, starting with a letter or number")
    return name


def check_destination(root, name):
    name = validate_name(name)
    root = Path(root)
    target = root / name
    if target.exists() or target.is_symlink():
        raise ValueError(f"A saved model named '{name}' already exists; choose a new name")
    lock = root / ".locks" / (name + ".lock")
    if lock.exists():
        with lock.open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"Model name '{name}' is reserved by another export") from None
    return target


@contextmanager
def reserve_destination(root, name):
    """A killed worker releases its lock; only complete exports become visible."""
    root = Path(root)
    name = validate_name(name)
    (root / ".locks").mkdir(parents=True, exist_ok=True)
    (root / ".staging").mkdir(parents=True, exist_ok=True)
    target = root / name
    staging = root / ".staging" / (name + "-" + uuid.uuid4().hex)
    with (root / ".locks" / (name + ".lock")).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Model name '{name}' is reserved by another export") from None
        try:
            if target.exists() or target.is_symlink():
                raise ValueError(f"A saved model named '{name}' already exists; choose a new name")
            staging.mkdir()
            yield staging, target
        finally:
            if staging.exists():
                shutil.rmtree(staging)


def validate_model(directory):
    """Check all shard headers without reading tens of GB of tensor data."""
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    if not isinstance(config, dict) or not (config.get("model_type") or config.get("architectures")):
        raise ValueError("Merged model has no model architecture")
    if config.get("quantization_config") or (directory / "adapter_config.json").exists():
        raise ValueError("Expected a standalone 16-bit model, not quantized weights or an adapter")
    if not (directory / "tokenizer_config.json").is_file():
        raise ValueError("Merged model has no tokenizer configuration")
    if not any((directory / n).is_file() for n in ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json")):
        raise ValueError("Merged model has no tokenizer vocabulary")
    weights = sorted(directory.glob("*.safetensors"))
    if not weights:
        raise ValueError("Merged model has no safetensors weights")
    tensors = {}
    for path in weights:
        if path.is_symlink():
            raise ValueError("Merged weights must be stored in the model directory")
        with path.open("rb") as stream:
            raw = stream.read(8)
            if len(raw) != 8:
                raise ValueError(f"Incomplete weight shard: {path.name}")
            length = struct.unpack("<Q", raw)[0]
            if not 0 < length <= 100_000_000:
                raise ValueError(f"Invalid weight shard header: {path.name}")
            header = json.loads(stream.read(length))
        payload = path.stat().st_size - 8 - length
        for key, value in header.items():
            if key == "__metadata__":
                continue
            start, end = value["data_offsets"]
            width = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8, "I64": 8,
                     "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}.get(value["dtype"])
            if (width is None or not 0 <= start <= end <= payload
                    or end - start != math.prod(value["shape"]) * width):
                raise ValueError(f"Incomplete or unsupported tensor: {key}")
            if key in tensors or ".lora_" in key or "quant_state" in key:
                raise ValueError(f"Unmerged or duplicate tensor: {key}")
            tensors[key] = path.name
    if not tensors:
        raise ValueError("Merged model contains no tensors")
    index_path = directory / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())["weight_map"]
        if index != tensors:
            raise ValueError("Merged model index does not match its weight shards")
    elif len(weights) > 1:
        raise ValueError("Sharded model is missing its weight index")
    files = [p for p in directory.iterdir() if p.is_file()]
    return {"size_bytes": sum(p.stat().st_size for p in files), "file_count": len(files),
            "tensor_count": len(tensors)}


def publish(destination, cfg, metrics):
    staging, target = destination
    info = validate_model(staging)
    metadata = {"name": target.name, "format": "merged_16bit", "source_model": cfg["model"],
                "run_name": cfg.get("name", ""), "created_at": datetime.now(timezone.utc).isoformat(),
                "validation": metrics, **info}
    (staging / MANIFEST).write_text(json.dumps(metadata, indent=2) + "\n")
    if target.exists() or target.is_symlink():
        raise ValueError(f"A saved model named '{target.name}' already exists")
    staging.rename(target)
    return {**metadata, "path": "/outputs/models/" + target.name}


def list_models(root):
    root = Path(root)
    found = []
    if not root.is_dir():
        return found
    for directory in sorted(root.iterdir()):
        if directory.is_symlink() or not directory.is_dir() or directory.name.startswith("."):
            continue
        try:
            data = json.loads((directory / MANIFEST).read_text())
            if validate_name(data["name"]) != directory.name:
                continue
            validate_model(directory)
            found.append({**data, "path": "/outputs/models/" + directory.name})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return found
