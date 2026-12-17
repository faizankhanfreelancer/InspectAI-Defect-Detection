# InspectAI — Industrial Surface Intelligence

InspectAI runs the packaged HR-DPGS-C surface-segmentation model on a local CPU. It stores inspections and their downloadable artifacts in SQLite. The dashboard starts empty and reports measurements from saved predictions.

## Windows setup

Run the following commands from the repository root, where `models` and `source` are located. For a fresh clone, first place the [authorized checkpoints](models/README.md) in `models/`.

```powershell
.\scripts\setup-windows.cmd
.\start-inspectai.cmd
```

Setup uses Python 3.13 and Node.js 24 or 26. It uses an existing Python 3.13 when available. Otherwise, it downloads the official x64 CPython 3.13.17 NuGet distribution into `.runtime` and uses the existing `python` command to extract it. Packages are installed into `.venv`, and frontend packages are installed locally from `frontend/package-lock.json` with `npm.cmd`. The script verifies CPU inference before building the frontend. Start InspectAI again with just `.\start-inspectai.cmd`. Press Ctrl+C to stop it.

- Application at [http://127.0.0.1:8000/](http://127.0.0.1:8000/).
- Interactive API documentation at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
- Readiness at [http://127.0.0.1:8000/api/ready](http://127.0.0.1:8000/api/ready).

For frontend development, run `.\scripts\start-backend.cmd` and `.\scripts\start-frontend.cmd` in separate terminals. Vite serves [http://127.0.0.1:5173/](http://127.0.0.1:5173/) and proxies `/api` to port 8000.

## Inspection workflow

Upload a JPEG/JPG, PNG, WebP, BMP, TIFF, GIF, HEIC, or HEIF in portrait, landscape, or square orientation. Uploads are limited to 50 MB by default. InspectAI shows the oriented pixel dimensions and uses the first frame or page of animated and multi-page files. Adaptive uploads with transparency are composited over neutral gray. The server generates a small preview so the browser can display the same oriented input even for formats the browser cannot open directly.

The default checkpoint is `HR_DPGS_E3.pt`. At 1,600 × 256 pixels the service uses the released inference path. Other dimensions use experimental adaptive inference with overlapping 512 × 256 patches. It pads short edges by repeating edge pixels, averages patch probabilities, and returns masks at the oriented input resolution. The viewer supports fit, original-pixel zoom, panning, adjustable mask opacity, and component boxes. Exports contain the unchanged source bytes, decoded input, overlay, four binary masks, float32 probability maps shaped `(4, height, width)`, and a JSON inspection record.

Before starting the backend, set `INSPECTAI_MAX_UPLOAD_MB` to change the upload limit, `INSPECTAI_MAX_DECODED_PIXELS` to change the 8-million-pixel ceiling, or `INSPECTAI_MAX_WORKING_MB` to change the 768 MB estimated image-work budget. The budget reserves 128 bytes per decoded pixel and three times the encoded file size. Images are also limited to 16,384 pixels per side and 128 patches per prediction. Large accepted uploads display patch progress as the model runs.

Model Comparison submits the same source to the selected packaged models. Illumination Lab adds a fixed synthetic glare field at the selected strengths and reruns inference for each condition. Reported elapsed time measures the released patch inference and thresholding path. Model loading, synthetic glare generation, postprocessing, and file storage are outside that timing.

Area coverage is based on the union of all predicted masks. Per-class coverage can overlap. Components use eight-neighbor connectivity within each class. Counts include all components, with bounding-box details retained for the 1,000 largest. Class IDs retain the original dataset labels.

## Verification

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
.\.venv\Scripts\python.exe scripts\verify_model.py
.\.venv\Scripts\python.exe -m pytest -q -s tests
```

The tests use generated images to check runtime behavior. They cover strict checkpoint loading, native CLI/API parity, adaptive output dimensions across supported formats, orientation, transparency, corrupt uploads, safety limits, model comparison, synthetic illumination, history, and exports.

To repeat the browser test, start a separate API instance with `INSPECTAI_DATA_DIR` set to `.runtime/browser-smoke-data` and Uvicorn listening on port 8001. Run `node tests/browser-smoke.mjs` from a second terminal. The test uses a generated image and saves its screenshots under `.runtime`.

## Scope and data

The service is intended for one trusted workstation. It binds to loopback and runs one inference request at a time. Keep the database on local disk. Images and probability maps are retained in `app_data/inspections.sqlite3` so exports and saved inspections can be reopened later.

Research Analytics reads the locked CSV results in `results/final_evaluation`. Those metrics describe the original Severstal test split. Accuracy outside the validated dataset and image geometry is unestablished. Uploaded images are unannotated, so their predicted areas and inference times do not measure live accuracy. The reported micro-defect improvement is statistically inconclusive, thin-defect recall declined numerically, and real-world illumination invariance remains unverified. InspectAI is a research prototype and has no industrial inspection certification.
