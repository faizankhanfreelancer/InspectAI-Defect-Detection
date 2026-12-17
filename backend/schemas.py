from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel


class ModelName(StrEnum):
    HR = "HR_DPGS_E3"
    ORIGINAL = "Original_C"
    PROGRESSIVE = "Progressive_E3"
    END_TO_END = "End_to_End_E1"


class Condition(StrEnum):
    CLEAN = "clean"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


class ModelInfo(BaseModel):
    id: ModelName
    file: str
    architecture: str
    thresholds: list[float]
    parameters: int
    sha256: str


class ClassResult(BaseModel):
    class_id: int
    pixels: int
    affected_percent: float
    components: int


class Component(BaseModel):
    class_id: int
    x: int
    y: int
    width: int
    height: int
    pixels: int


class ImageInfo(BaseModel):
    width: int
    height: int
    format: str
    size_bytes: int
    first_frame_only: bool
    inference_mode: Literal["native", "adaptive"]
    patches: int


class Summary(BaseModel):
    id: str
    filename: str
    created_at: datetime
    model: ModelName
    condition: Condition
    checkpoint_sha256: str
    thresholds: list[float]
    inference_ms: float
    defect_pixels: int
    affected_percent: float
    classes: list[ClassResult]
    image: ImageInfo | None = None


class Inspection(Summary):
    components: list[Component]


class History(BaseModel):
    total: int
    items: list[Summary]


class Statistics(BaseModel):
    inspections: int
    with_defects: int
    average_ms: float | None
    distribution: list[int]
    recent: list[Summary]
