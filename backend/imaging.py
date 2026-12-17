"""Decode and bound image uploads before allocating inference buffers."""
import base64
from dataclasses import dataclass
from io import BytesIO
import os

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import get_file_mimetype, open_heif, options

from .schemas import ImageInfo

WIDTH, HEIGHT = 1600, 256
PATCH_WIDTH, PATCH_HEIGHT = 512, 256
STRIDE_X, STRIDE_Y = 384, 192
MIB = 1024 * 1024
FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF")
CONTENT_TYPES = {
    "JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp", "BMP": "image/bmp",
    "TIFF": "image/tiff", "GIF": "image/gif", "HEIC": "image/heic", "HEIF": "image/heif",
}
EXTENSIONS = {"JPEG": "jpg", "TIFF": "tiff"}
options.THUMBNAILS = False
options.DEPTH_IMAGES = False
options.AUX_IMAGES = False


class InvalidImage(ValueError):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


def starts(length: int, patch: int, stride: int) -> list[int]:
    end = max(0, length - patch)
    positions = list(range(0, end + 1, stride))
    if positions[-1] != end:
        positions.append(end)
    return positions


@dataclass(frozen=True)
class Limits:
    upload_bytes: int = 50 * MIB
    decoded_pixels: int = 8_000_000
    working_bytes: int = 768 * MIB
    max_side: int = 16_384
    max_patches: int = 128

    @classmethod
    def from_environment(cls):
        def positive(name, default):
            value = int(os.environ.get(name, default))
            if value < 1:
                raise ValueError(f"{name} must be a positive integer.")
            return value

        return cls(
            upload_bytes=MIB * positive("INSPECTAI_MAX_UPLOAD_MB", 50),
            decoded_pixels=positive("INSPECTAI_MAX_DECODED_PIXELS", 8_000_000),
            working_bytes=MIB * positive("INSPECTAI_MAX_WORKING_MB", 768),
        )

    def check_upload(self, size):
        if size > self.upload_bytes:
            raise InvalidImage(f"Image exceeds the {self.upload_bytes // MIB} MB upload limit.", 413)

    def check_pixels(self, width, height, size):
        pixels = width * height
        if min(width, height) < 1 or max(width, height) > self.max_side or pixels > self.decoded_pixels:
            raise InvalidImage(
                f"Decoded image is {width:,} × {height:,}. The limits are {self.decoded_pixels:,} pixels and "
                f"{self.max_side:,} pixels per side.", 413
            )
        # Covers float32 probabilities, masks, component labeling, decoding and encoded artifacts.
        # The model and its fixed-size patch workspace are independent of the uploaded dimensions.
        if 128 * pixels + 3 * size > self.working_bytes:
            raise InvalidImage("This image exceeds the configured image memory budget.", 413)

    def check_dimensions(self, width, height, size):
        self.check_pixels(width, height, size)
        tiles = 4 if (width, height) == (WIDTH, HEIGHT) else (
            len(starts(width, PATCH_WIDTH, STRIDE_X)) * len(starts(height, PATCH_HEIGHT, STRIDE_Y))
        )
        if tiles > self.max_patches:
            raise InvalidImage(f"This image needs {tiles} patches. The processing limit is {self.max_patches}.", 413)
        return tiles


@dataclass
class DecodedImage:
    rgb: np.ndarray
    info: ImageInfo


def _rgb(image):
    if image.mode.startswith("I;16"):
        gray = (np.asarray(image, dtype=np.uint16) >> 8).astype(np.uint8)
        return np.repeat(gray[..., None], 3, axis=2)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, (127, 127, 127, 255)), rgba)
    return np.asarray(image.convert("RGB"))


def _decode_pillow(data, limits):
    with Image.open(BytesIO(data), formats=FORMATS) as header:
        limits.check_pixels(*header.size, len(data))
        multi = getattr(header, "is_animated", False)
        if header.format == "PNG" and header.info.get("default_image"):
            header.seek(1)
            multi = True
        orientation = header.getexif().get(274)
        width, height = header.size[::-1] if orientation in (5, 6, 7, 8) else header.size
        limits.check_dimensions(width, height, len(data))
        if (width, height) == (WIDTH, HEIGHT) and header.format in ("JPEG", "PNG") and not multi:
            decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                raise InvalidImage("This image is corrupted or incomplete.")
            if decoded.shape[:2] == (height, width):
                return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), header.format, multi
        ImageOps.exif_transpose(header, in_place=True)
        return _rgb(header), header.format, multi


def decode_upload(data: bytes, limits: Limits = Limits()) -> DecodedImage:
    limits.check_upload(len(data))
    try:
        heif_type = get_file_mimetype(data[:12]) if data[4:8] == b"ftyp" else ""
        if heif_type.startswith(("image/heic", "image/heif")):
            sequence = open_heif(data)
            frame = sequence[0]
            limits.check_dimensions(*frame.size, len(data))
            rgb = _rgb(frame.to_pillow())
            name = "HEIC" if heif_type.startswith("image/heic") else "HEIF"
            multi = len(sequence) > 1
        else:
            rgb, name, multi = _decode_pillow(data, limits)
    except InvalidImage:
        raise
    except Image.DecompressionBombError as exc:
        raise InvalidImage("Decoded image dimensions exceed the safe processing limit.", 413) from exc
    except UnidentifiedImageError as exc:
        raise InvalidImage("Unsupported or corrupted image. Choose JPEG, PNG, WebP, BMP, TIFF, GIF, HEIC, or HEIF.", 415) from exc
    except (OSError, EOFError, SyntaxError, ValueError, TypeError, RuntimeError, IndexError, cv2.error) as exc:
        raise InvalidImage("This image is corrupted, incomplete, or uses an unsupported encoding.") from exc

    height, width = rgb.shape[:2]
    tiles = limits.check_dimensions(width, height, len(data))
    return DecodedImage(rgb, ImageInfo(
        width=width, height=height, format=name, size_bytes=len(data), first_frame_only=multi,
        inference_mode="native" if (width, height) == (WIDTH, HEIGHT) else "adaptive", patches=tiles,
    ))


def thumbnail(image: DecodedImage) -> str:
    preview = Image.fromarray(image.rgb)
    preview.thumbnail((1100, 600))
    buffer = BytesIO()
    preview.save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
