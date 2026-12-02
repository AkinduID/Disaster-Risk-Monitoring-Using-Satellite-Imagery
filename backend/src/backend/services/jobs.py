import logging
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from backend.core.config import JOBS_DIR
from backend.ml.composite import build_composite
from backend.schemas.jobs import Job, JobRequest, JobResult, JobStatus
from backend.services.flood import FloodResult, flood_extent_for_area

logger = logging.getLogger(__name__)

_run_lock = threading.Semaphore(1)  # one analysis at a time on this machine
_ID_PATTERN = re.compile(r"[0-9a-f]{32}")


def job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def _save(job: Job) -> None:
    directory = job_dir(job.id)
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / "job.json.tmp"
    tmp.write_text(job.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(directory / "job.json")  # atomic swap, so readers never see half a file


def create_job(request: JobRequest) -> Job:
    job = Job(
        id=uuid.uuid4().hex,
        status=JobStatus.queued,
        created_at=datetime.now(timezone.utc),
        request=request,
    )
    _save(job)
    return job


def load_job(job_id: str) -> Job | None:
    if not _ID_PATTERN.fullmatch(job_id):
        return None
    path = job_dir(job_id) / "job.json"
    if not path.exists():
        return None
    return Job.model_validate_json(path.read_text(encoding="utf-8"))


def _write_outputs(job_id: str, result: FloodResult) -> None:
    directory = job_dir(job_id)
    scene = result.scene
    height, width = result.mask.shape

    with rasterio.open(
        directory / "mask.tif", "w", driver="GTiff", height=height, width=width,
        count=1, dtype="uint8", crs=scene.crs, transform=scene.transform, compress="lzw",
    ) as dst:
        dst.write(result.mask, 1)
        dst.write_colormap(1, {0: (0, 0, 0, 0), 1: (0, 200, 0, 255)})  # dry transparent, water green

    overlay = build_composite(scene.vv, scene.vh)
    water = result.mask == 1
    overlay[water] = (0.4 * overlay[water] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
    preview = Image.fromarray(overlay)
    preview.thumbnail((1600, 1600))  # keep the preview light; mask.tif has full resolution
    preview.save(directory / "preview.png")


def run_job(job_id: str, client, model) -> None:
    """Run one analysis. Called in a background thread; never raises."""
    job = load_job(job_id)
    if job is None:
        return
    with _run_lock:
        job.status = JobStatus.running
        _save(job)
        try:
            req = job.request
            acquisition = req.acquisition
            if acquisition.tzinfo is None:
                acquisition = acquisition.replace(tzinfo=timezone.utc)

            result = flood_extent_for_area(
                client, model, (req.west, req.south, req.east, req.north), acquisition, req.threshold
            )
            _write_outputs(job_id, result)

            valid = result.valid
            job.result = JobResult(
                width=result.mask.shape[1],
                height=result.mask.shape[0],
                crs=result.scene.crs,
                valid_fraction=float(valid.mean()),
                flooded_fraction=float(result.mask[valid].mean()) if valid.any() else 0.0,
                flooded_area_km2=result.flooded_area_km2,
                download_s=result.timings.get("download_s", 0.0),
                inference_s=result.timings.get("inference_s", 0.0),
            )
            job.status = JobStatus.done
        except Exception as exc:  # a failed job must be recorded, not crash the worker thread
            logger.exception("Job %s failed", job_id)
            job.status = JobStatus.failed
            job.error = f"{type(exc).__name__}: {exc}"
        _save(job)

def recover_interrupted_jobs() -> int:
    """Mark jobs that were queued or running when the server stopped as failed."""
    if not JOBS_DIR.exists():
        return 0
    count = 0
    for path in JOBS_DIR.glob("*/job.json"):
        job = Job.model_validate_json(path.read_text(encoding="utf-8"))
        if job.status in (JobStatus.queued, JobStatus.running):
            job.status = JobStatus.failed
            job.error = "The server restarted before this job finished. Please run it again."
            _save(job)
            count += 1
    return count