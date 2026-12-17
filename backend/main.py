"""InspectAI HTTP API and optional same-origin frontend hosting."""
from contextlib import asynccontextmanager
import csv
from functools import lru_cache
from io import BytesIO, StringIO
import logging
import os
from pathlib import Path
from typing import Annotated
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
import torch

from .imaging import CONTENT_TYPES, EXTENSIONS, HEIGHT, WIDTH, InvalidImage, Limits, decode_upload, thumbnail
from .models import DEFAULT_MODEL, ROOT, ModelService
from .schemas import Condition, History, Inspection, ModelInfo, ModelName, Statistics
from .storage import Store

logger = logging.getLogger(__name__)
REPORTS = {
    "models": "final_model_comparison.csv",
    "illumination": "final_illumination_comparison.csv",
    "components": "final_component_detection.csv",
    "confusion": "final_confusion_matrices.csv",
    "pixel_intervals": "statistical_analysis/pixel_bootstrap_confidence_intervals.csv",
    "component_intervals": "statistical_analysis/component_bootstrap_confidence_intervals.csv",
}
ARTIFACTS = {
    "source": "source",
    "original": "original.png",
    "input": "inspection-input.png",
    "overlay": "prediction-overlay.png",
    "probabilities": "probabilities.npy",
    **{f"mask-{number}": f"class-{number}-mask.png" for number in range(1, 5)},
}


class UploadBoundary:
    """Bound multipart bodies before or during parsing, including chunked uploads."""
    def __init__(self, app, limits):
        self.app = app
        self.limits = limits
        self.active = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in ("/api/inspections", "/api/image-preview"):
            return await self.app(scope, receive, send)
        maximum = self.limits.upload_bytes + 65_536
        detail = f"Image exceeds the {self.limits.upload_bytes // (1024 * 1024)} MB upload limit."
        headers = dict(scope["headers"])
        length = headers.get(b"content-length")
        if length and length.isdigit() and int(length) > maximum:
            return await JSONResponse({"detail": detail}, 413)(scope, receive, send)
        if not headers.get(b"content-type", b"").lower().startswith(b"multipart/form-data"):
            return await JSONResponse({"detail": "Upload an image using multipart form data."}, 415)(scope, receive, send)
        if self.active >= 2:
            return await JSONResponse({"detail": "The server is handling other image uploads. Try again shortly."},
                                      429, headers={"Retry-After": "2"})(scope, receive, send)
        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > maximum:
                raise HTTPException(413, detail)
            return message

        self.active += 1
        try:
            await self.app(scope, bounded_receive, send)
        finally:
            self.active -= 1


def scalar(value: str):
    if value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


@lru_cache
def research():
    directory = ROOT / "results" / "final_evaluation"
    output = {}
    for key, relative in REPORTS.items():
        with (directory / relative).open(encoding="utf-8", newline="") as stream:
            output[key] = [{name: scalar(value) for name, value in row.items()} for row in csv.DictReader(stream)]
    return output


def create_app(data_dir: Path | None = None, serve_frontend: bool = True) -> FastAPI:
    limits = Limits.from_environment()
    storage_dir = data_dir if data_dir is not None else Path(os.environ.get("INSPECTAI_DATA_DIR", "app_data"))
    if not storage_dir.is_absolute():
        storage_dir = ROOT / storage_dir

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(max(1, int(os.environ.get("INSPECTAI_TORCH_THREADS", "2"))))
        cv2.setNumThreads(1)
        app.state.store = Store(storage_dir / "inspections.sqlite3")
        app.state.models = ModelService()
        app.state.progress = None
        await run_in_threadpool(app.state.models.warm_up)
        yield

    app = FastAPI(title="InspectAI", version="1.0.0", lifespan=lifespan)
    app.add_middleware(UploadBoundary, limits=limits)

    def read_image(image: UploadFile):
        data = image.file.read(limits.upload_bytes + 1)
        try:
            return data, decode_upload(data, limits)
        except InvalidImage as exc:
            raise HTTPException(exc.status, str(exc)) from exc

    def acquire_cpu():
        lock = app.state.models.lock
        if not lock.acquire(blocking=False):
            raise HTTPException(429, "The CPU is processing another upload or inspection. Try again shortly.",
                                headers={"Retry-After": "2"})
        return lock

    def find_inspection(inspection_id: str) -> Inspection:
        result = app.state.store.detail(inspection_id)
        if result is None:
            raise HTTPException(404, "Inspection not found.")
        return result

    def find_artifact(inspection_id: str, kind: str) -> bytes:
        content = app.state.store.artifact(inspection_id, kind)
        if content is None:
            raise HTTPException(404, "Inspection artifact not found.")
        return content

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/ready")
    def ready():
        service = app.state.models
        return JSONResponse(
            status_code=200 if service.ready else 503,
            content={"ready": service.ready, "model": DEFAULT_MODEL, "device": service.device.type,
                     "width": WIDTH, "height": HEIGHT, "upload_bytes": limits.upload_bytes},
        )

    @app.get("/api/models", response_model=list[ModelInfo])
    def model_catalog():
        return list(app.state.models.models.values())

    @app.get("/api/dashboard", response_model=Statistics)
    def dashboard():
        return app.state.store.statistics()

    @app.get("/api/research")
    def research_results():
        return research()

    @app.post("/api/image-preview")
    def image_preview(image: Annotated[UploadFile, File()]):
        lock = acquire_cpu()
        try:
            _, decoded = read_image(image)
            return {"image": decoded.info, "thumbnail": thumbnail(decoded)}
        finally:
            lock.release()

    @app.get("/api/inspection-progress/{progress_id}")
    def inspection_progress(progress_id: UUID):
        current = app.state.progress
        if current is None or current[0] != progress_id:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        _, phase, done, total = current
        return JSONResponse({"phase": phase, "done": done, "total": total}, headers={"Cache-Control": "no-store"})

    @app.post("/api/inspections", response_model=list[Inspection], status_code=201)
    def inspect(
        image: Annotated[UploadFile, File()],
        models: Annotated[list[ModelName] | None, Form()] = None,
        conditions: Annotated[list[Condition] | None, Form()] = None,
        progress_id: UUID | None = None,
    ):
        names = list(dict.fromkeys(models or [DEFAULT_MODEL]))
        lighting = list(dict.fromkeys(conditions or [Condition.CLEAN]))
        if len(names) * len(lighting) > 4:
            raise HTTPException(422, "Choose at most four predictions per request.")
        service = app.state.models
        if not service.ready:
            raise HTTPException(503, "The inspection model is unavailable.")
        lock = acquire_cpu()
        try:
            app.state.progress = (progress_id, "decoding", 0, 0)
            data, decoded = read_image(image)
            filename = (image.filename or "image").replace("\\", "/").rsplit("/", 1)[-1][:180]
            total = decoded.info.patches * len(names) * len(lighting)
            done = 0
            app.state.progress = (progress_id, "predicting", done, total)

            def advance(count):
                nonlocal done
                done += count
                phase = "finalizing" if done == total else "predicting"
                app.state.progress = (progress_id, phase, done, total)

            records = (service.run(name, condition, decoded, filename, data, advance)
                       for name in names for condition in lighting)
            return app.state.store.save(records)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Inspection failed.")
            raise HTTPException(500, "Inspection failed. Check the backend log for details.") from exc
        finally:
            app.state.progress = None
            lock.release()

    @app.get("/api/inspections", response_model=History)
    def history(
        search: Annotated[str, Query(max_length=180)] = "", model: ModelName | None = None,
        condition: Condition | None = None, class_id: Annotated[int | None, Query(ge=1, le=4)] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20, offset: Annotated[int, Query(ge=0)] = 0,
    ):
        return app.state.store.history(search.strip(), model, condition, class_id, limit, offset)

    @app.get("/api/inspections/export")
    def history_export(
        search: Annotated[str, Query(max_length=180)] = "", model: ModelName | None = None,
        condition: Condition | None = None, class_id: Annotated[int | None, Query(ge=1, le=4)] = None,
    ):
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(["id", "filename", "created_at_utc", "model", "condition", "inference_ms", "defect_pixels",
                         "affected_percent", "class_1_pixels", "class_2_pixels", "class_3_pixels", "class_4_pixels",
                         "image_width", "image_height", "image_format", "inference_mode"])
        series = app.state.store.history(search.strip(), model, condition, class_id, limit=-1)
        for item in series.items:
            filename = item.filename
            if filename.lstrip().startswith(("=", "+", "-", "@")) or filename.startswith(("\t", "\r", "\n")):
                filename = "'" + filename
            info = item.image
            writer.writerow([item.id, filename, item.created_at.isoformat(), item.model, item.condition, item.inference_ms,
                             item.defect_pixels, item.affected_percent, *(entry.pixels for entry in item.classes),
                             *([info.width, info.height, info.format, info.inference_mode] if info else [WIDTH, HEIGHT, "", "native"])])
        return Response(output.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="inspection-history.csv"'})

    @app.get("/api/inspections/{inspection_id}", response_model=Inspection)
    def inspection(inspection_id: str):
        return find_inspection(inspection_id)

    def artifact_file(kind: str, data: bytes, result: Inspection | None = None) -> tuple[str, str]:
        if kind == "source":
            if result and result.image:
                encoding = result.image.format
                return "source." + EXTENSIONS.get(encoding, encoding.lower()), CONTENT_TYPES[encoding]
            return ("source.jpg", "image/jpeg") if data.startswith(b"\xff\xd8") else ("source.png", "image/png")
        return ARTIFACTS[kind], "image/png" if kind != "probabilities" else "application/octet-stream"

    @app.get("/api/inspections/{inspection_id}/artifacts/{kind}")
    def artifact(inspection_id: str, kind: str, download: bool = False):
        if kind not in ARTIFACTS:
            raise HTTPException(404, "Inspection artifact not found.")
        data = find_artifact(inspection_id, kind)
        filename, media_type = artifact_file(kind, data, find_inspection(inspection_id) if kind == "source" else None)
        disposition = "attachment" if download or kind == "probabilities" else "inline"
        return Response(data, media_type=media_type, headers={
            "Content-Disposition": f'{disposition}; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/inspections/{inspection_id}/export")
    def inspection_export(inspection_id: str):
        result = find_inspection(inspection_id)
        stream = BytesIO()
        with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
            archive.writestr("inspection.json", result.model_dump_json(indent=2))
            for kind in ARTIFACTS:
                data = find_artifact(inspection_id, kind)
                filename, _ = artifact_file(kind, data, result)
                archive.writestr(filename, data, compress_type=ZIP_DEFLATED if kind == "probabilities" else ZIP_STORED)
        return Response(stream.getvalue(), media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="inspectai-{result.id[:12]}.zip"'
        })

    dist = ROOT / "frontend" / "dist"
    if serve_frontend and (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
