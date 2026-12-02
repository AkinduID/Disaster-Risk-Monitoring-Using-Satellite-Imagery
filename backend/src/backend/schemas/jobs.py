from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, model_validator

from backend.core.config import DEFAULT_THRESHOLD


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class JobRequest(BaseModel):
    west: float = Field(ge=-180, le=180)
    south: float = Field(ge=-90, le=90)
    east: float = Field(ge=-180, le=180)
    north: float = Field(ge=-90, le=90)
    acquisition: datetime  # one of the times returned by /acquisitions (UTC)
    threshold: float = Field(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_box(self) -> "JobRequest":
        if self.west >= self.east or self.south >= self.north:
            raise ValueError("Bounding box must satisfy west < east and south < north")
        return self


class JobResult(BaseModel):
    width: int
    height: int
    crs: str
    valid_fraction: float
    flooded_fraction: float
    flooded_area_km2: float
    download_s: float
    inference_s: float


class Job(BaseModel):
    id: str
    status: JobStatus
    created_at: datetime
    request: JobRequest
    result: JobResult | None = None
    error: str | None = None