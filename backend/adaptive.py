"""Stitch released model predictions at full resolution for non-native inputs."""
from collections.abc import Callable

import numpy as np
import torch

from .imaging import PATCH_HEIGHT, PATCH_WIDTH, STRIDE_X, STRIDE_Y, starts


@torch.inference_mode()
def predict_adaptive(model, image, checkpoint, device, on_patch: Callable[[], None]):
    height, width = image.shape[:2]
    rows = starts(height, PATCH_HEIGHT, STRIDE_Y)
    columns = starts(width, PATCH_WIDTH, STRIDE_X)
    mean = np.asarray(checkpoint["normalization_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["normalization_std"], dtype=np.float32)
    probabilities = np.zeros((4, height, width), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.uint8)
    for y in rows:
        for x in columns:
            patch = image[y:y + PATCH_HEIGHT, x:x + PATCH_WIDTH]
            h, w = patch.shape[:2]
            if h != PATCH_HEIGHT or w != PATCH_WIDTH:
                patch = np.pad(patch, ((0, PATCH_HEIGHT - h), (0, PATCH_WIDTH - w), (0, 0)), mode="edge")
            patch = (patch.astype(np.float32) / 255.0 - mean) / std
            tensor = torch.from_numpy(patch.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
            probability = torch.sigmoid(model(tensor))[0].cpu().numpy()
            probabilities[:, y:y + h, x:x + w] += probability[:, :h, :w]
            coverage[y:y + h, x:x + w] += 1
            on_patch()
    probabilities /= coverage
    thresholds = np.asarray(checkpoint["thresholds"], dtype=np.float32).reshape(4, 1, 1)
    return probabilities, probabilities >= thresholds
