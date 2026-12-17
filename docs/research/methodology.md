# Research methodology

**Research title:** Illumination-Invariant Micro-Defect Detection in Industrial Products Using Deep Learning

Illumination invariance is the research objective. The evaluation measures response to synthetic glare on Severstal.

## Dataset and preprocessing

The [Severstal competition](https://www.kaggle.com/competitions/severstal-steel-defect-detection/data) provides RGB steel surface images and run-length encoded defect masks. InspectAI keeps the supplied numeric labels 1–4. The group-aware split uses 8,795 training, 1,886 validation, and 1,887 held-out images. Duplicate and near-duplicate auditing informed image grouping. The [data code](../../source/dpgs/data.py) includes RLE decoding, group allocation, component profiling, and paired image/mask crops. The archival audit also includes other datasets. The comparison tables here apply to Severstal.

The runtime converts RGB values to float32 in [0, 1] and uses ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225). Native inference uses four 512 × 256 patches starting at x = 0, 384, 768, and 1,088. It averages sigmoid probabilities in overlapping columns, then applies each checkpoint's thresholds independently. The [released inference entry point](../../source/inference.py) governs native application behavior. The reconstructed pilot predictor uses a separate Hann-weighted stitcher with 64-pixel overlap. The application's experimental adaptive implementation uses 384-pixel horizontal and 192-pixel vertical strides, adds an edge-aligned patch when needed, and averages overlaps uniformly.

## Architecture

| Component | Role |
| --- | --- |
| EfficientNet-B3 encoder | Produces semantic features at multiple spatial scales from a normalized RGB patch |
| U-Net decoder and skip connections | Combine encoder features with upsampling using decoder channels 256, 128, 64, 32, and 16, then produce four full-resolution logits |
| Luminance support map | Reconstructs RGB, computes weighted luminance and a 17 × 17 local brightness estimate, and favors bright regions |
| Detail protection map | Measures deviation from a 3 × 3 local mean and pools it over 5 × 5 pixels, reducing suppression near local detail |
| Learned glare gate | Takes four clamped logits and three luminance/detail features, projects them through a zero-initialized 7-to-4 pointwise layer, and subtracts a nonnegative correction capped at 0.75 logit units |
| Full-resolution detail branch | Uses a 3 × 3 stem, depthwise and dilated convolutions, 1 × 1 channel projections, GroupNorm, and SiLU to produce 16 detail channels |
| Residual fusion | Concatenates 16 detail channels with four frozen gated logits, projects 20 → 16 → 4 with pointwise convolutions, and adds the residual to the gated logits. The final projection starts at zero. |

The high-resolution checkpoint contains 13,161,704 parameters. Original C has 13,159,468 and the two standard gated exports have 13,159,500 each. The corrected forward method assigned at module import is authoritative. [Model source](../../source/dpgs/model.py) · [High-resolution wrapper](../../source/high_resolution_architecture.py) · [Registry](../../configuration/model_registry.json)

## Training phases and experiments

The reconstructed [pilot protocol](../../source/dpgs/study.py) starts the baseline and transfer arms from vetted pretrained weights and includes an optional ImageNet initialization control. It defines A (ResNet-34) and C (EfficientNet-B3) frozen controls, standard C fine-tuning, balanced C, gate-only and glare-loss ablations, and the joint DPGS-C configuration. Focal-plus-Dice and Dice-only controls are defined in code. This is evidence of implementation, while the four locked exported models have the reported held-out metrics.

Component-aware sampling increases exposure to difficult crops using pools derived from component size, faintness, class support, and hard/normal examples. Clean and synthetically distorted crops share geometric transforms and masks. The loss code combines masked binary cross-entropy and soft Dice, with class weighting and background hard-negative mining in the improved arms. Paired configurations add probability consistency on visible regions and penalize glare-induced probability increases on background. The network combines multiscale semantic features with a full-resolution residual. No separate multiscale training schedule is established by the available artifacts.

The archived [staged configuration](../../configuration/dpgs_results/staged_fine_tuning_configuration.csv) records a head-and-gate stage, followed by decoder updates and then encoder updates at lower learning rates. The [optimizer configuration](../../configuration/dpgs_results/training_configuration.json) records AdamW, weight decay 0.0001, clipping at 1.0, batch size 4, and seed 42. The pilot code selects on clean validation macro Dice, then calibrates per-class thresholds on validation before scoring locked data. The package preserves the exported operating thresholds in the checkpoint registry. The original notebook and every historical variant's full training pipeline are absent.

The four exports are the ungated **Original C** baseline, **Progressive E3**, **End-to-End E1**, and **HR-DPGS E3**, whose frozen gated parent is augmented with the full-resolution branch. The [training history](../../results/hr_training_history.csv) records three high-resolution epochs with 512 updates each and loss decreasing from 0.4747 to 0.4552. In the [matched-parent comparison](../../results/hr_matched_parent_comparison.csv), E3 reduced new false-positive pixels by 15,365 and differed by −0.19 pp Dice, −3.57 pp micro recall, and −4.26 pp thin recall. This is prior validation-era evidence. The [locked held-out comparison](../../results/final_evaluation/final_model_comparison.csv) is a separate evaluation against the packaged baselines.

## Confusion matrices

![Four binary confusion matrices for HR-DPGS E3 under severe synthetic glare](../../figures/07_confusion_matrix_HR_DPGS_E3.png)

The original figure shows the severe condition. Rows are actual labels and columns are predicted labels. Each panel includes pixel counts and percentages within its actual-label row.

Clean-condition pixel counts for the baseline and high-resolution model are shown below. Each row defines a binary confusion matrix for a single class. Consult the complete [confusion CSV](../../results/final_evaluation/final_confusion_matrices.csv) for all checkpoints and lighting conditions. [Condition metrics](../../results/final_evaluation/final_illumination_comparison.csv) and [per-class metrics](../../results/final_evaluation/final_classwise_performance.csv) provide complementary views.

| Model | Class | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original C | 1 | 289,736 | 603,140 | 330,810 | 771,691,514 |
| Original C | 2 | 69,280 | 265,824 | 48,627 | 772,531,469 |
| Original C | 3 | 12,511,527 | 3,724,828 | 7,126,437 | 749,552,408 |
| Original C | 4 | 3,108,994 | 1,757,169 | 1,094,800 | 766,954,237 |
| HR-DPGS E3 | 1 | 280,103 | 334,051 | 340,443 | 771,960,603 |
| HR-DPGS E3 | 2 | 63,879 | 133,704 | 54,028 | 772,663,589 |
| HR-DPGS E3 | 3 | 13,123,629 | 3,973,052 | 6,514,335 | 749,304,184 |
| HR-DPGS E3 | 4 | 3,220,140 | 1,282,756 | 983,654 | 767,428,650 |

The [original research README](original-readme.md) records limitations and statistical scope. Results are exploratory, and the high-resolution model did not meet all validation acceptance criteria. HR-DPGS E3 led the exported models in aggregate held-out Dice and glare false-positive reduction, while End-to-End E1 had a higher IoU and severe-glare Dice. No verified EfficientAD implementation or results were present in the project archive.
