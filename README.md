# InspectAI

**Steel-surface defect segmentation and glare suppression with HR-DPGS-C**

![React](https://img.shields.io/badge/React-19-087EA4)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6)
![FastAPI](https://img.shields.io/badge/FastAPI-Python-009688)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D4)

InspectAI is a local workstation application for reviewing predicted surface defects on steel images. It runs four-class pixel segmentation, compares trained checkpoints on the same image, and records predictions and exports in SQLite. The work explores how to suppress glare-related false positives while retaining fine defects. It is a research prototype for operator review and offline experiments.

![InspectAI dashboard running locally with an empty test database](docs/assets/dashboard.png)

[Application guide](INSPECTAI.md) · [Research methodology](docs/research/methodology.md) · [Architecture and workflows](docs/architecture.md) · [Checkpoint setup](models/README.md)

## Problem, literature, and research gap

Scratches, thin marks, micro-defects, and low-contrast defects can differ from the background by only a few pixels or a small intensity change. Specular reflections and rolling textures can produce similar signals. Industrial inspection research identifies small targets, imbalance, lighting, and cross-scenario evaluation as persistent challenges. The gap addressed here is the trade-off between suppressing glare in smooth, bright regions and preserving genuine defect features nearby. [Industrial surface-defect review](https://www.mdpi.com/2076-3417/11/16/7657) · [Steel inspection review](https://www.mdpi.com/2227-7080/14/10/644)

### Research objectives

The research question was whether a model could reduce new false positives under synthetic glare while retaining or improving segmentation of micro, thin, and low-contrast defects. The study compared a pretrained baseline, progressive fine-tuning, end-to-end fine-tuning, and an added full-resolution detail path. It evaluated results with a group-aware held-out split, per-class pixel metrics, component recall, and paired uncertainty intervals.

## Model and data

HR-DPGS-C stands for **High-Resolution Detail-Protected Glare Suppression**. An EfficientNet-B3 encoder and U-Net decoder predict four independent logit maps. The glare gate uses broad luminance to identify bright regions and local luminance variation to protect detail. The high-resolution branch extracts full-resolution detail features and learns a four-channel residual on top of the frozen, gated model. The backbone and decoder follow published architectures. [EfficientNet, Tan and Le](https://proceedings.mlr.press/v97/tan19a.html) · [U-Net, Ronneberger et al.](https://arxiv.org/abs/1505.04597) · [Architecture and training details](docs/research/methodology.md)

The study uses **12,568 labeled images** from the Severstal Steel Defect Detection competition. Images are **1,600 × 256**, with run-length encoded masks for **Class 1–4**. The split keeps each image group together and uses **8,795 training**, **1,886 validation**, and **1,887 held-out test** images. Training patches are **512 × 256**. Locked test conditions are clean, mild, moderate, and severe synthetic glare, with strengths 0.00, 0.25, 0.50, and 0.80. The research guide documents RGB normalization, crop extraction, sampling, paired losses, checkpoint selection, and the released inference path. [Competition data](https://www.kaggle.com/competitions/severstal-steel-defect-detection/data) · [Research methodology](docs/research/methodology.md)

### System architecture

```mermaid
flowchart LR
  User["Browser operator"] --> UI["React and TypeScript workspace"]
  UI --> API["FastAPI image and inspection endpoints"]
  API --> CPU["PyTorch CPU inference"]
  Weights["Local hash-verified checkpoints"] --> CPU
  CPU --> API
  API --> DB[("SQLite inspection history and artifacts")]
  CSV["Locked aggregate research CSVs"] --> API
```

See [architecture and workflows](docs/architecture.md) for the model, dataset, training, API, prediction, and export diagrams.

## Held-out test results

Percentages come from the [locked comparison CSV](results/final_evaluation/final_model_comparison.csv). Glare reductions are relative to Original C. A negative reduction indicates an increase.

| Model | Accuracy | Precision | Recall | F1/Dice | IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original C | 99.50% | 47.86% | 57.12% | 50.22% | 35.36% |
| Progressive E3 | 99.52% | 50.33% | 60.04% | 53.52% | 38.40% |
| End-to-End E1 | 99.54% | 56.07% | 56.27% | 55.54% | 40.44% |
| HR-DPGS E3 | 99.54% | 56.26% | 56.34% | **55.65%** | 40.20% |

| Model | Micro recall | Severe micro recall | Small recall | Thin recall | Low-contrast Dice | New glare FP reduction | Total glare FP reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original C | 59.62% | 50.00% | 62.31% | 60.58% | 53.23% | Reference | Reference |
| Progressive E3 | 59.62% | 50.00% | 60.04% | 63.78% | 57.19% | 1.51% | −4.45% |
| End-to-End E1 | 59.62% | 50.00% | 60.42% | 62.82% | 58.79% | 20.27% | 7.30% |
| HR-DPGS E3 | **63.46%** | **53.85%** | 60.98% | 58.65% | 58.69% | **46.79%** | **28.77%** |

Background dominates the pixel counts, so accuracy can remain near 99.5% while the model misses defects or produces false positives. Dice and IoU measure overlap, and component recall shows whether annotated regions were detected. In the locked evaluation, a component is detected when its predicted mask covers at least half its annotated area. [Component results](results/final_evaluation/final_component_detection.csv)

### Illumination comparison

| Model | Clean Dice | Mild glare Dice | Moderate glare Dice | Severe glare Dice |
| --- | ---: | ---: | ---: | ---: |
| Original C | 51.80% | 51.13% | 49.60% | 48.36% |
| Progressive E3 | 55.27% | 54.50% | 52.92% | 51.38% |
| End-to-End E1 | 57.61% | 56.47% | 54.79% | 53.29% |
| HR-DPGS E3 | 57.82% | 56.69% | 54.90% | 53.17% |

![Macro F1 and Dice by synthetic glare severity for the four evaluated models](figures/02_illumination_robustness.png)

The four models lost Dice as synthetic glare increased. HR-DPGS E3 reduced new glare false-positive pixels from 247,025 to 131,442 relative to Original C. [Illumination CSV](results/final_evaluation/final_illumination_comparison.csv) · [False-positive figure](figures/04_glare_false_positives.png)

### Statistical analysis

| HR-DPGS E3 versus Original C | Observed change | 95% paired group-bootstrap interval |
| --- | ---: | ---: |
| F1/Dice | +5.43 pp | +4.32 to +6.52 pp |
| New glare false positives | 46.79% reduction | 38.36% to 55.09% reduction |
| Total glare false positives | 28.77% reduction | 23.66% to 34.54% reduction |
| Micro-defect recall | +3.85 pp | 0.00 to +12.00 pp |
| Thin-defect recall | −1.92 pp | −7.46 to +2.98 pp |

The original report used 5,000 paired group-bootstrap repetitions. The micro-defect comparison has 26 unique components across 19 groups, and its interval includes zero. The thin-defect estimate declined numerically. Intervals are unadjusted for multiple comparisons. [Pixel bootstrap CSV](results/final_evaluation/statistical_analysis/pixel_bootstrap_confidence_intervals.csv) · [Component bootstrap CSV](results/final_evaluation/statistical_analysis/component_bootstrap_confidence_intervals.csv)

[Confusion matrices and condition-specific results](docs/research/methodology.md#confusion-matrices) include the underlying TP, FP, FN and TN counts. [Training loss](results/hr_training_history.csv) and [validation-era comparisons](results/hr_matched_parent_comparison.csv) describe earlier development stages and have a different scope from the locked test.

## Application

| View | Function |
| --- | --- |
| Dashboard | Model readiness, local inspection statistics, per-class pixel distribution, and recent inspections |
| Surface Inspection | Original and predicted surfaces with mask layers, opacity, zoom, panning, and component boxes |
| Model Comparison | Real predictions from selected checkpoints on the same upload |
| Illumination Lab | Deterministic synthetic glare with clean, mild, moderate, and severe settings |
| Inspection History | Search, filtering, reopening saved artifacts, and CSV export |
| Research Analytics and Model Information | Recorded research metrics, bootstrap intervals, confusion counts, model identity, and thresholds |

The API accepts JPEG/JPG, PNG, WebP, BMP, TIFF, GIF, HEIC, and HEIF up to **50 MB** by default, subject to decoded-pixel, patch-count, and memory limits. It applies orientation metadata and uses the first frame or page of a sequence. Native geometry follows the released inference code. Other shapes use experimental overlapping 512 × 256 patches, edge padding, and uniform overlap averaging. Output resolution follows the oriented input. Inspection ZIPs contain original bytes, decoded images, an overlay, four masks, float32 NumPy probability maps, and metadata. [Upload settings and exports](INSPECTAI.md)

![Real adaptive HR-DPGS-C prediction in InspectAI on a generated portrait test fixture](docs/assets/surface-inspection.png)

The screenshots show the running application and an actual prediction on a generated smoke-test image. The fixture checks application behavior and carries no ground-truth accuracy claim.

## Windows setup

Install Git, Node.js **24 or 26** with npm, and 64-bit Python **3.13**. The setup script can also bootstrap a portable Python 3.13.17 using the existing Python command and the official NuGet package. The app uses React, TypeScript, Vite, Tailwind CSS, Lucide and Recharts with FastAPI, Uvicorn, Pydantic, SQLite, NumPy, OpenCV, Pillow, pillow-heif, PyTorch and segmentation-models-pytorch.

```powershell
git clone https://github.com/faizankhanfreelancer/InspectAI-Defect-Detection.git
cd InspectAI-Defect-Detection
```

Copy the authorized original `.pt` files into `models/` and verify their hashes as described in the [checkpoint guide](models/README.md). HR-DPGS E3 is required for readiness. The other three files enable their corresponding comparison options and the full model test suite.

```powershell
.\scripts\setup-windows.cmd
.\start-inspectai.cmd
```

Setup creates `.venv`, installs the pinned CPU PyTorch and backend requirements, verifies the default checkpoint, installs frontend dependencies with `npm.cmd ci`, and builds the frontend. Start the backend and frontend separately with `scripts/start-backend.cmd` and `scripts/start-frontend.cmd` for development.

- [Application](http://127.0.0.1:8000/)
- [OpenAPI documentation](http://127.0.0.1:8000/docs)
- [Readiness endpoint](http://127.0.0.1:8000/api/ready)

Run standalone native inference and automated checks from the repository root. Substitute a local 1,600 × 256 image that you are authorized to use.

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
.\.venv\Scripts\python.exe source\inference.py --image C:\path\to\surface.png --checkpoint models\HR_DPGS_E3.pt --output predictions
.\.venv\Scripts\python.exe scripts\verify_model.py
.\.venv\Scripts\python.exe -m pytest -q -s tests
npm.cmd --prefix frontend run build
```

The [browser integration procedure](INSPECTAI.md#verification) uses a separate database and a generated test image. Deployment and tests use the existing weights and require no dataset download.

## Repository layout

| Path | Contents |
| --- | --- |
| `frontend/`, `backend/` | UI, HTTP API, adaptive patching, and SQLite persistence |
| `source/` | Released native inference, model architecture, and reconstructed research source |
| `models/`, `configuration/` | Checkpoint instructions, registry, and selected research settings |
| `results/` | Original aggregate training, validation-era, and held-out CSVs |
| `docs/`, `figures/` | Technical documentation, application screenshots, and selected aggregate research figures |
| `scripts/`, `tests/` | Windows setup, model verification, automated API and browser coverage |

## Limitations and future work

The gain in micro-defect recall is inconclusive, thin-defect recall declined numerically, and the matched-parent validation comparison showed weaker micro and thin recall. Synthetic glare cannot establish robustness under real production lighting. Class imbalance, limited micro-component counts, checkpoint-specific thresholds, and uncertain training-data independence for the baseline limit interpretation. Expanding the validation set with independent steel batches, real illumination changes, and unfamiliar surfaces would help establish where the system can be used. Adaptive inference is an application feature with unestablished accuracy outside the validated geometry and dataset.

The publication includes selected aggregate research outputs. Dataset files, sample-derived visuals, image-level research records, and weight binaries require separate rights review. The project has no declared public software license. [Data and artifact provenance](docs/research/provenance.md)

## Author

Maintained by **Faizan Khan**. [GitHub profile](https://github.com/faizankhanfreelancer)
