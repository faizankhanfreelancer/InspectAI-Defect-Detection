"""Shared release settings, integrity checks and atomic storage."""
from pathlib import Path
import hashlib
import json
import os
import tempfile

VERSION = "dpgs-c-reconstructed-v1"
TILE = (256, 512)
OVERLAP = 64
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)
CLASSES = (1, 2, 3, 4)
PIN = "eb5511ff309aebf0875d01d233be178757c844f9"
WEIGHTS = {
    "A": ("resnet34", "ef5570f2e66084a1a5ad2a37c41a3f9d0ad7f2d50f93661c3e3d26842622f566"),
    "C": ("efficientnet-b3", "6166389bbafc605246d679dac369348b54fb1b6e31a84392654c222665f81743"),
}
ARMS = ("A_original", "C_original", "C_standard", "C_balanced", "C_gate", "C_glare_loss", "DPGS_C")
LIGHTS = ("clean", "glare_mild", "glare", "low", "high", "gradient", "shadow")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent)
    os.close(handle)
    stage = Path(temp)
    try:
        writer(stage)
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    atomic(path, lambda stage: stage.write_text(json.dumps(value, indent=2, allow_nan=False)))


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Immutable study input changed at {path}. Use a new versioned study.")
    else:
        write(path, value)


def locate_weights(folders):
    paths = {}
    for member, (_, expected) in WEIGHTS.items():
        candidates = [folder / f"{member}.pt" for folder in folders if (folder / f"{member}.pt").is_file()]
        match = next((path for path in candidates if sha(path) == expected), None)
        if match is None:
            raise ValueError(f"No SHA-256 verified {member}.pt in {folders}. Expected {expected}.")
        paths[member] = match
    return paths
