
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from dpgs.model import Segmenter
from high_resolution_architecture import HighResolutionDPGS


def load_model(checkpoint_path, device):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model = Segmenter(
        member=checkpoint["member"],
        gate=checkpoint["gate"],
        imagenet=False
    )

    if checkpoint["architecture"] == "high_resolution":

        model = HighResolutionDPGS(model)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device).eval()

    return model, checkpoint


@torch.inference_mode()
def predict_image(model, image, checkpoint, device):

    if image.shape != (256, 1600, 3):

        raise ValueError(
            "Expected native Severstal RGB image "
            "with shape (256, 1600, 3)."
        )

    mean = np.asarray(
        checkpoint["normalization_mean"],
        dtype=np.float32
    )

    std = np.asarray(
        checkpoint["normalization_std"],
        dtype=np.float32
    )

    probabilities = np.zeros(
        (4, 256, 1600),
        dtype=np.float32
    )

    coverage = np.zeros(
        (1, 256, 1600),
        dtype=np.float32
    )

    for x in checkpoint["patch_positions"]:

        patch = image[:, x:x + 512]

        patch = patch.astype(np.float32) / 255.0

        patch = (patch - mean) / std

        tensor = torch.from_numpy(
            patch.transpose(2, 0, 1).copy()
        ).unsqueeze(0).to(device)

        logits = model(tensor)

        probability = torch.sigmoid(
            logits
        )[0].cpu().numpy()

        probabilities[:, :, x:x + 512] += probability

        coverage[:, :, x:x + 512] += 1

    probabilities /= np.maximum(coverage, 1)

    thresholds = np.asarray(
        checkpoint["thresholds"],
        dtype=np.float32
    ).reshape(4, 1, 1)

    masks = probabilities >= thresholds

    return probabilities, masks


def create_overlay(image, masks):

    colors = np.array([
        [255, 70, 70],
        [70, 220, 70],
        [70, 140, 255],
        [255, 210, 40]
    ], dtype=np.float32)

    overlay = image.astype(np.float32).copy()

    for c in range(4):

        selected = masks[c]

        overlay[selected] = (
            0.45 * overlay[selected]
            + 0.55 * colors[c]
        )

    return np.clip(
        overlay, 0, 255
    ).astype(np.uint8)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)

    parser.add_argument("--checkpoint", required=True)

    parser.add_argument(
        "--output",
        default="prediction_output"
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    image = cv2.imread(args.image)

    if image is None:

        raise FileNotFoundError(args.image)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    model, checkpoint = load_model(
        args.checkpoint,
        device
    )

    probabilities, masks = predict_image(
        model,
        image,
        checkpoint,
        device
    )

    output = Path(args.output)

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    overlay = create_overlay(image, masks)

    cv2.imwrite(
        str(output / "prediction_overlay.png"),
        cv2.cvtColor(
            overlay,
            cv2.COLOR_RGB2BGR
        )
    )

    for c in range(4):

        cv2.imwrite(
            str(output / f"class_{c + 1}_mask.png"),
            masks[c].astype(np.uint8) * 255
        )

    np.save(
        output / "probabilities.npy",
        probabilities
    )

    print("Model:", checkpoint["model_name"])

    print("Device:", device)

    for c in range(4):

        print(
            f"Class {c + 1}:",
            int(masks[c].sum()),
            "predicted defect pixels"
        )

    print("Results saved:", output)


if __name__ == "__main__":

    main()
