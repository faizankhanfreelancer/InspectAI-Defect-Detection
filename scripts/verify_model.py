"""Verify that the released HR-DPGS-C checkpoint runs on the local CPU."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from inference import load_model, predict_image


def main():
    device = torch.device("cpu")
    torch.set_num_threads(2)
    model, checkpoint = load_model(ROOT / "models" / "HR_DPGS_E3.pt", device)
    rng = np.random.default_rng(42)
    image = rng.integers(100, 156, size=(256, 1600, 3), dtype=np.uint8)
    start = perf_counter()
    probabilities, masks = predict_image(model, image, checkpoint, device)
    latency = perf_counter() - start
    assert probabilities.shape == masks.shape == (4, 256, 1600)
    assert probabilities.dtype == np.float32 and masks.dtype == np.bool_
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all() and (probabilities <= 1).all()
    print(f"Strict load and CPU prediction passed for {checkpoint['model_name']}.")
    print(f"Shape {probabilities.shape}. Inference time {latency:.3f} seconds.")


if __name__ == "__main__":
    main()
