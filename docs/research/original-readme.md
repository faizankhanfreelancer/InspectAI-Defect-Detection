# HR-DPGS-C

## Research Topic

Illumination-Invariant Micro-Defect Detection
in Industrial Products Using Deep Learning

## Proposed Architecture

High-Resolution Detail-Protected
Glare Suppression Network (HR-DPGS-C)

## Models

- Original C: EfficientNet-B3 U-Net baseline
- Progressive E3: Detail-aware progressive training
- End-to-End E1: End-to-end fine-tuned model
- HR-DPGS E3: High-resolution residual architecture

## Dataset

Severstal Steel Defect Detection.

Local group-aware split:

- Training: 8,795 images
- Validation: 1,886 images
- Testing: 1,887 images

Four illumination conditions:

- Clean
- Mild synthetic glare
- Moderate synthetic glare
- Severe synthetic glare

## Final Test Results

HR-DPGS E3 compared with Original C:

- Pixel accuracy: 99.5419%
- Precision: 56.2595%
- Recall: 56.3421%
- Macro F1/Dice: 55.6462%
- Macro IoU: 40.1987%
- Micro-defect recall: 63.4615%
- Severe micro-defect recall: 53.8462%
- New glare false-positive reduction: 46.7900%
- Total glare false-positive reduction: 28.7724%

## Statistical Evidence

5,000 paired group-bootstrap repetitions.

F1/Dice improvement:
+5.4255 percentage points.
95% CI: [4.3221, 6.5178].

New glare false-positive reduction:
46.7900%.
95% CI: [38.3557, 55.0903].

Micro-defect recall improvement:
+3.8462 percentage points.
95% CI: [0.0000, 12.0000].

## Limitations

- Micro-defect improvement is statistically inconclusive.
- Only 26 unique micro-defect components were tested.
- Thin-defect recall decreased numerically.
- Illumination perturbations were synthetic.
- Real-world illumination invariance remains unverified.
- Original pretrained checkpoint training-data independence
  could not be established.
- Baseline and proposed models use different calibrated
  operating thresholds.
- HR-DPGS did not satisfy all validation acceptance criteria.
- Held-out comparisons are exploratory and not an
  independent confirmatory replication.
- Confidence intervals are not multiplicity-adjusted.
- Physical defect class names have not been verified.

## Inference

Install the required dependencies using requirements.txt.

Install a PyTorch build compatible with your hardware.

Run from the project root:

python source/inference.py --image sample.jpg --checkpoint models/HR_DPGS_E3.pt --output predictions

Expected image dimensions: 256 x 1600 pixels.

Outputs:

- Prediction overlay
- Four class-specific binary masks
- Pixel-level probability maps

## Package Scope

This package contains inference checkpoints, model source,
evaluation results, research figures and configuration files.

The original datasets are not redistributed.

This is a research prototype, not a certified industrial
inspection system.