from io import BytesIO
import os
import subprocess
import sys
from zipfile import ZipFile

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener
import pytest

from backend.imaging import InvalidImage, Limits, decode_upload
from backend.main import create_app
from backend.models import ROOT, simulate_glare
from backend.schemas import Condition

register_heif_opener()


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    return tmp_path_factory.mktemp("inspectai")


@pytest.fixture(scope="module")
def sample():
    """Generated native-size RGB image for runtime checks."""
    y, x = np.mgrid[:256, :1600]
    base = (85 + ((3 * y + x) % 163) // 2).astype(np.uint8)
    pixels = np.stack([base, np.roll(base, 3, axis=1), np.roll(base, 5, axis=0)], axis=-1)
    pixels[113:116, 640:1070] = [45, 41, 38]
    assert cv2.imencode(".png", pixels)[0]
    return cv2.imencode(".png", pixels)[1].tobytes()


@pytest.fixture(scope="module")
def client(workspace):
    with TestClient(create_app(workspace / "data", serve_frontend=False)) as session:
        assert session.get("/api/health").json() == {"status": "ok"}
        readiness = session.get("/api/ready")
        assert readiness.status_code == 200, readiness.text
        assert readiness.json()["device"] == "cpu"
        yield session


def upload(client, data, filename="surface.png", **form):
    return client.post("/api/inspections", data=form, files={"image": (filename, data)})


def test_invalid_uploads(client):
    assert upload(client, b"broken").status_code == 415
    assert upload(client, b"<svg/>", filename="unsupported.svg").status_code == 415
    encoded = image_bytes(75, 45, "PNG")
    corrupted = upload(client, encoded[:40])
    assert corrupted.status_code in (415, 422)
    assert "corrupted" in corrupted.json()["detail"]
    assert upload(client, encoded, models="invalid").status_code == 422
    response = client.post("/api/inspections", headers={"Content-Length": str(51 * 1024 * 1024)})
    assert response.status_code == 413 and "50 MB" in response.json()["detail"]


def image_bytes(width, height, encoding, mode="RGB", multi=False, orientation=None):
    y, x = np.mgrid[:height, :width]
    base = (80 + (x + 2 * y) % 120).astype(np.uint8)
    picture = Image.fromarray(base).convert(mode)
    if mode == "RGBA":
        picture.putalpha(Image.fromarray(np.where(x < width // 2, 0, 255).astype(np.uint8)))
    kwargs = {}
    if multi:
        kwargs.update(save_all=True, append_images=[Image.new(mode, (width, height), 220)])
    if orientation:
        exif = Image.Exif()
        exif[274] = orientation
        kwargs["exif"] = exif
    output = BytesIO()
    picture.save(output, format=encoding, **kwargs)
    return output.getvalue()


@pytest.mark.parametrize(("filename", "encoding", "width", "height", "mode", "multi"), [
    ("portrait.jpeg", "JPEG", 480, 640, "RGB", False),
    ("landscape.bmp", "BMP", 640, 480, "RGB", False),
    ("square.webp", "WEBP", 1024, 1024, "RGB", False),
    ("full-hd.png", "PNG", 1920, 1080, "RGB", False),
    ("gray.jpg", "JPEG", 75, 45, "L", False),
    ("alpha.png", "PNG", 96, 56, "RGBA", False),
    ("pages.tiff", "TIFF", 96, 56, "RGB", True),
    ("animation.gif", "GIF", 96, 56, "RGB", True),
    ("photo.heic", "HEIF", 96, 56, "RGB", False),
    ("photo.heif", "HEIF", 96, 56, "RGB", True),
])
def test_adaptive_shapes_and_formats(client, filename, encoding, width, height, mode, multi):
    data = image_bytes(width, height, encoding, mode, multi)
    if filename.endswith(".heif"):
        # Generic HEIF container brand with HEVC listed among compatible brands.
        data = data[:8] + b"mif1" + data[12:]
    preview = client.post("/api/image-preview", files={"image": (filename, data)})
    assert preview.status_code == 200, preview.text
    info = preview.json()["image"]
    assert info["first_frame_only"] is multi
    assert info["format"] == ("HEIC" if filename.endswith(".heic") else encoding)
    assert info["inference_mode"] == "adaptive"
    assert preview.json()["thumbnail"].startswith("data:image/jpeg;base64,")

    response = upload(client, data, filename)
    assert response.status_code == 201, response.text
    entry = response.json()[0]
    assert entry["image"] == info
    assert (info["width"], info["height"]) == (width, height)
    path = "/api/inspections/" + entry["id"] + "/artifacts/"
    probabilities = np.load(BytesIO(client.get(path + "probabilities").content))
    assert probabilities.shape == (4, height, width)
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    for index, threshold in enumerate(entry["thresholds"], 1):
        raw = client.get(path + f"mask-{index}").content
        mask = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        np.testing.assert_array_equal(mask, (probabilities[index - 1] >= np.float32(threshold)).astype(np.uint8) * 255)
    for kind in ("overlay", "input", "original"):
        raw = client.get(path + kind).content
        assert cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR).shape == (height, width, 3)
    source = client.get(path + "source", params={"download": True})
    assert source.content == data
    assert source.headers["content-type"].startswith("image/")
    if mode == "RGBA":
        np.testing.assert_array_equal(decode_upload(data).rgb[:, :width // 2], 127)
    if multi:
        assert decode_upload(data).rgb.mean() < 190


def test_exif_orientation_and_decode_limits():
    decoded = decode_upload(image_bytes(80, 50, "JPEG", orientation=6))
    assert decoded.rgb.shape == (80, 50, 3)
    image = image_bytes(80, 50, "PNG")
    for limits in (Limits(decoded_pixels=3999), Limits(working_bytes=100_000), Limits(upload_bytes=8)):
        with pytest.raises(InvalidImage) as error:
            decode_upload(image, limits)
        assert error.value.status == 413


def test_16_bit_grayscale_and_chunked_limits(monkeypatch):
    output = BytesIO()
    Image.fromarray(np.array([[0, 16_384, 32_768, 65_535]], dtype=np.uint16)).save(output, format="PNG")
    decoded = decode_upload(output.getvalue())
    np.testing.assert_array_equal(decoded.rgb[0, :, 0], [0, 64, 128, 255])
    np.testing.assert_array_equal(decoded.rgb[:, :, 0], decoded.rgb[:, :, 1])
    monkeypatch.setenv("INSPECTAI_MAX_UPLOAD_MB", "1")
    session = TestClient(create_app(serve_frontend=False))
    body = iter([b"--limit\r\nContent-Disposition: form-data; name=\"image\"; filename=\"large.png\"\r\n\r\n",
                 b"x" * (2 * 1024 * 1024), b"\r\n--limit--\r\n"])
    response = session.post("/api/image-preview", content=body, headers={"Content-Type": "multipart/form-data; boundary=limit"})
    assert response.status_code == 413 and "1 MB" in response.json()["detail"]


def test_cpu_inference_matches_original_cli(client, sample, workspace):
    input_path = workspace / "surface.png"
    input_path.write_bytes(sample)
    cli_output = workspace / "cli"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    process = subprocess.run(
        [sys.executable, str(ROOT / "source" / "inference.py"), "--image", str(input_path),
         "--checkpoint", str(ROOT / "models" / "HR_DPGS_E3.pt"), "--output", str(cli_output)],
        cwd=workspace, env=env, text=True, capture_output=True, check=True, timeout=240,
    )
    assert "Device: cpu" in process.stdout
    response = upload(client, sample)
    assert response.status_code == 201, response.text
    result = response.json()[0]
    assert result["model"] == "HR_DPGS_E3" and result["inference_ms"] > 0
    assert result["image"]["inference_mode"] == "native"
    prefix = "/api/inspections/" + result["id"]
    live = np.load(BytesIO(client.get(prefix + "/artifacts/probabilities").content))
    expected = np.load(cli_output / "probabilities.npy")
    assert live.shape == (4, 256, 1600) and live.dtype == np.float32
    maximum = float(np.abs(live - expected).max())
    assert maximum <= 1e-6
    for index in range(1, 5):
        data = client.get(prefix + f"/artifacts/mask-{index}").content
        mask = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        reference = cv2.imread(str(cli_output / f"class_{index}_mask.png"), cv2.IMREAD_GRAYSCALE)
        np.testing.assert_array_equal(mask, reference)
        assert result["classes"][index - 1]["pixels"] == np.count_nonzero(mask)
    stored_overlay = client.get(prefix + "/artifacts/overlay").content
    np.testing.assert_array_equal(
        cv2.imdecode(np.frombuffer(stored_overlay, np.uint8), cv2.IMREAD_COLOR),
        cv2.imread(str(cli_output / "prediction_overlay.png")),
    )
    assert result["defect_pixels"] == np.count_nonzero((live >= np.asarray(result["thresholds"], dtype=np.float32)[:, None, None]).any(axis=0))
    print(f"CLI/API probability delta: {maximum:g}. Mask agreement: 100%. CPU: {result['inference_ms']:.1f} ms.")
    assert client.get(prefix).json() == result
    assert any(item["id"] == result["id"] for item in client.get("/api/inspections?search=surface.png").json()["items"])
    assert client.get("/api/inspections?search=missing").json()["total"] == 0
    assert "surface.png" in client.get("/api/inspections/export?model=HR_DPGS_E3").text
    with ZipFile(BytesIO(client.get(prefix + "/export").content)) as archive:
        assert "class-4-mask.png" in archive.namelist()
        assert "probabilities.npy" in archive.namelist()
        assert archive.read("source.png") == sample


def test_all_packaged_checkpoints_and_busy_handling(client, sample):
    names = ["Original_C", "HR_DPGS_E3", "Progressive_E3", "End_to_End_E1"]
    with client.app.state.models.lock:
        assert upload(client, sample).status_code == 429
    response = upload(client, sample, models=names)
    assert response.status_code == 201, response.text
    results = response.json()
    assert [item["model"] for item in results] == names
    assert len({item["checkpoint_sha256"] for item in results}) == 4
    assert all(item["inference_ms"] > 0 for item in results)
    assert client.app.state.models.cached_name.value == names[-1]
    assert upload(client, sample, models=names, conditions=["clean", "mild"]).status_code == 422


def test_synthetic_conditions_use_real_inference(client, sample):
    rgb = decode_upload(sample).rgb
    lighting = [Condition.CLEAN, Condition.MILD, Condition.MODERATE, Condition.SEVERE]
    transformed = [simulate_glare(rgb, condition) for condition in lighting]
    np.testing.assert_array_equal(transformed[0], rgb)
    np.testing.assert_array_equal(transformed[-1], simulate_glare(rgb, Condition.SEVERE))
    assert all(new.mean() > previous.mean() for previous, new in zip(transformed, transformed[1:]))
    response = upload(client, sample, conditions=[condition.value for condition in lighting])
    assert response.status_code == 201, response.text
    results = response.json()
    for expected, result in zip(transformed, results, strict=True):
        url = "/api/inspections/" + result["id"] + "/artifacts/"
        artifact = client.get(url + "input").content
        actual = cv2.cvtColor(cv2.imdecode(np.frombuffer(artifact, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(expected, actual)
        probabilities = np.load(BytesIO(client.get(url + "probabilities").content))
        assert np.isfinite(probabilities).all()
    assert client.get("/api/dashboard").json()["inspections"] >= 4


def test_research_reads_packaged_results(client):
    data = client.get("/api/research").json()
    hr = next(row for row in data["models"] if row["model"] == "HR_DPGS_E3")
    assert hr["f1_dice"] == pytest.approx(55.646166168835165)
    assert len(data["confusion"]) == 64
    assert len(data["illumination"]) == 16
    assert data["component_intervals"][0]["CI_excludes_zero"] is False


def test_jpeg_upload_decodes_as_cli(sample):
    rgb = decode_upload(sample).rgb
    jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1]
    expected = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(decode_upload(jpeg.tobytes()).rgb, expected)
