"""Adapter around the released inference code and inspection artifact creation."""
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import logging
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
import torch

from .adaptive import predict_adaptive
from .imaging import DecodedImage, HEIGHT, WIDTH
from .schemas import ClassResult, Component, Condition, Inspection, ModelInfo, ModelName

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from inference import create_overlay, load_model, predict_image

DEFAULT_MODEL = ModelName.HR
COMPONENT_DETAIL_LIMIT = 1000
INTENSITY = {Condition.CLEAN: 0.0, Condition.MILD: 0.25, Condition.MODERATE: 0.50, Condition.SEVERE: 0.80}
logger = logging.getLogger(__name__)


def simulate_glare(image: np.ndarray, condition: Condition) -> np.ndarray:
    if condition == Condition.CLEAN:
        return image
    height, width = image.shape[:2]
    if (width, height) == (WIDTH, HEIGHT):
        y, x = np.mgrid[0:1:complex(HEIGHT), 0:1:complex(WIDTH)].astype(np.float32)
    else:
        y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
        x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    # A fixed, elongated highlight keeps comparisons reproducible across models and severities.
    field = np.exp(-0.5 * (((x - 0.57) / 0.19) ** 2 + ((y - 0.46) / 0.34) ** 2))
    return np.rint(np.clip(image.astype(np.float32) + 255 * INTENSITY[condition] * field[..., None], 0, 255)).astype(np.uint8)


def png(image: np.ndarray) -> bytes:
    if image.ndim == 3:
        conversion = cv2.COLOR_RGBA2BGRA if image.shape[2] == 4 else cv2.COLOR_RGB2BGR
        image = cv2.cvtColor(image, conversion)
    ok, result = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Could not encode the inspection image.")
    return result.tobytes()


def measure_masks(masks: np.ndarray) -> tuple[list[ClassResult], list[Component]]:
    classes = []
    components = []
    for index, mask in enumerate(masks, start=1):
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        pixels = int(mask.sum())
        classes.append(ClassResult(class_id=index, pixels=pixels, affected_percent=100 * pixels / mask.size, components=count - 1))
        regions = stats[1:]
        if len(regions) > COMPONENT_DETAIL_LIMIT:
            largest = np.argpartition(regions[:, 4], -COMPONENT_DETAIL_LIMIT)[-COMPONENT_DETAIL_LIMIT:]
            regions = regions[largest]
        for x, y, w, h, area in regions.tolist():
            components.append(Component(class_id=index, x=x, y=y, width=w, height=h, pixels=area))
    components.sort(key=lambda component: component.pixels, reverse=True)
    return classes, components[:COMPONENT_DETAIL_LIMIT]


@dataclass
class Completed:
    inspection: Inspection
    artifacts: dict[str, bytes]


class ModelService:
    def __init__(self):
        registry = json.loads((ROOT / "configuration" / "model_registry.json").read_text(encoding="utf-8"))
        import csv
        with (ROOT / "file_integrity_manifest.csv").open(encoding="utf-8", newline="") as stream:
            hashes = {row["file"]: row["sha256"] for row in csv.DictReader(stream)}
        self.models = {
            ModelName(item["model"]): ModelInfo(
                id=item["model"], file=item["file"], architecture=item["architecture"], thresholds=item["thresholds"],
                parameters=item["parameters"], sha256=hashes[item["file"]],
            )
            for item in registry
        }
        self.device = torch.device("cpu")
        self.lock = Lock()
        self.ready = False
        self.cached = None
        self.cached_name = None

    def warm_up(self):
        try:
            self.get_model(DEFAULT_MODEL)
            self.ready = True
        except Exception:
            logger.exception("Could not load the default inspection model.")

    def get_model(self, name: ModelName):
        if self.cached_name == name:
            return self.cached
        info = self.models[name]
        path = ROOT / info.file
        with path.open("rb") as stream:
            actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_hash != info.sha256:
            raise RuntimeError(f"Checkpoint integrity check failed for {name.value}.")
        self.cached = None
        self.cached_name = None
        model, checkpoint = load_model(path, self.device)
        if checkpoint["model_name"] != name.value or checkpoint["thresholds"] != info.thresholds:
            raise RuntimeError(f"Unexpected checkpoint metadata for {name.value}.")
        if sum(parameter.numel() for parameter in model.parameters()) != info.parameters:
            raise RuntimeError(f"Unexpected parameter count for {name.value}.")
        self.cached = (model, checkpoint)
        self.cached_name = name
        return self.cached

    def run(self, name: ModelName, condition: Condition, image: DecodedImage, filename: str, original: bytes,
            on_patches: Callable[[int], None]) -> Completed:
        model, checkpoint = self.get_model(name)
        altered = simulate_glare(image.rgb, condition)
        start = perf_counter()
        if image.info.inference_mode == "native":
            probabilities, masks = predict_image(model, altered, checkpoint, self.device)
            on_patches(image.info.patches)
        else:
            probabilities, masks = predict_adaptive(model, altered, checkpoint, self.device, lambda: on_patches(1))
        time_ms = 1000 * (perf_counter() - start)
        classes, components = measure_masks(masks)
        union = int(masks.any(axis=0).sum())
        maps = BytesIO()
        np.save(maps, probabilities, allow_pickle=False)
        artifacts = {
            "source": original,
            "original": png(image.rgb),
            "input": png(altered),
            "overlay": png(create_overlay(altered, masks)),
            "probabilities": maps.getvalue(),
        }
        artifacts.update({f"mask-{i}": png(mask.astype(np.uint8) * 255) for i, mask in enumerate(masks, 1)})
        result = Inspection(
            id=uuid4().hex, filename=filename, created_at=datetime.now(timezone.utc), model=name, condition=condition,
            checkpoint_sha256=self.models[name].sha256, thresholds=checkpoint["thresholds"], inference_ms=time_ms,
            defect_pixels=union, affected_percent=100 * union / (image.info.height * image.info.width),
            classes=classes, components=components, image=image.info,
        )
        return Completed(result, artifacts)
