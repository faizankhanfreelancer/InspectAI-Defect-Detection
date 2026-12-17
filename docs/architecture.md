# InspectAI architecture and workflows

The [README system diagram](../README.md#model-and-data) shows the five runtime pieces. The diagrams below follow the current implementation.

## HR-DPGS-C model

```mermaid
flowchart LR
  RGB["Normalized RGB patch"] --> Encoder["EfficientNet-B3 multiscale encoder"]
  Encoder --> Decoder["U-Net decoder with encoder skip connections"]
  Decoder --> Logits["Four base logits"]
  RGB --> Luma["RGB reconstruction and luminance statistics"]
  Luma --> Gate["Bright-region support and local detail protection"]
  Logits --> Gate
  Gate --> Gated["Subtract bounded logit correction"]
  Logits --> Gated
  RGB --> Detail["Full-resolution RGB convolutional branch, 16 channels"]
  Gated --> Fusion["Concatenate 20 channels and apply pointwise fusion"]
  Detail --> Fusion
  Gated --> Sum["Add residual to frozen gated logits"]
  Fusion --> Sum
  Sum --> Output["Four independent output logits"]
```

The [effective forward pass](../source/high_resolution_architecture.py) wraps the already-gated backbone. The application applies sigmoid, stitches overlapping probabilities, then thresholds each class.

## Dataset preprocessing

```mermaid
flowchart LR
  A["Labeled Severstal image and RLE masks"] --> B["Decode RGB and four binary mask channels"]
  B --> C["Audit geometry, class and component support, duplicate groups"]
  C --> D["Allocate groups to train, validation and held-out test"]
  D --> E["Sample aligned RGB and mask crops"]
  E --> F["Create clean and distorted pairs with visibility masks"]
  F --> G["Convert HWC RGB to CHW and apply ImageNet normalization"]
```

The research crop sampler and the runtime stitcher have separate implementations. The exact native deployment offsets are documented in the [methodology](research/methodology.md#dataset-and-preprocessing).

## Training and evaluation

```mermaid
flowchart TD
  A["Start from audited pretrained checkpoints"] --> B["Pilot controls and ablations"]
  B --> C["Staged progressive and end-to-end fine-tuning"]
  C --> D["Frozen gated parent and trained high-resolution residual"]
  B --> E["Validation Dice, class thresholds, acceptance checks"]
  D --> E
  E --> F["Lock selected checkpoints and thresholds"]
  F --> G["Score held-out groups under four illumination conditions"]
  G --> H["Pixel and component metrics, confusion counts, paired bootstrap"]
```

The surviving pilot source and the historical training artifacts document related phases. The repository does not contain the full original training notebook or raw data.

## Frontend-to-backend communication

```mermaid
sequenceDiagram
  participant U as Operator
  participant R as React UI
  participant F as FastAPI
  participant M as CPU model service
  U->>R: Choose local image
  R->>F: POST /api/image-preview
  F-->>R: Oriented dimensions, format and preview
  U->>R: Run inspection
  R->>F: POST /api/inspections with selections and progress ID
  F->>M: Decode and run selected predictions
  loop While inference runs
    R->>F: GET /api/inspection-progress/{progress_id}
    F-->>R: Completed patches and phase
  end
  M-->>F: Masks, probabilities, measurements and artifacts
  F-->>R: Saved inspection IDs and result metadata
```

## Upload to prediction

```mermaid
flowchart TD
  A["Multipart image upload"] --> B["Check byte, pixel, memory and patch limits"]
  B --> C["Decode first frame or page and orient RGB"]
  C --> D["Apply selected synthetic glare condition if requested"]
  D --> E{"Native 1600 by 256 geometry"}
  E -->|Yes| F["Released source/inference.py and fixed patch offsets"]
  E -->|No| G["Adaptive 512 by 256 windows and edge padding"]
  F --> H["Average overlapping sigmoid probabilities"]
  G --> H
  H --> I["Apply the checkpoint's four thresholds"]
  I --> J["Measure pixels and connected components"]
  J --> K["Save source, preview, overlay, masks and NumPy maps"]
```

## History and export

```mermaid
flowchart LR
  Predictions["Completed model predictions"] --> Transaction["Atomic SQLite write"]
  Transaction --> DB[("Inspection JSON, component details and artifact BLOBs")]
  DB --> History["Filter and reopen inspection history"]
  History --> CSV["Export filtered history CSV"]
  History --> Detail["Open one saved inspection"]
  Detail --> Images["Download individual artifacts"]
  Detail --> Bundle["Export inspection ZIP and JSON"]
```
