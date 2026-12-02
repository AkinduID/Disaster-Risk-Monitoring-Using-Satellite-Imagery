from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, HTTPException, Path, Request
from fastapi.responses import FileResponse

from backend.schemas.jobs import Job, JobRequest
from backend.services import jobs as job_service
from backend.sources.cdse import MAX_AREA_PIXELS, grid_for_bbox

router = APIRouter(prefix="/jobs", tags=["jobs"])

JobId = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]


@router.post("", status_code=202, response_model=Job)
def create_analysis(payload: JobRequest, background: BackgroundTasks, request: Request) -> Job:
    _, _, _, width, height = grid_for_bbox((payload.west, payload.south, payload.east, payload.north))
    if width * height > MAX_AREA_PIXELS:
        raise HTTPException(
            status_code=422,
            detail=f"Area is {width}x{height} pixels at 10 m; the limit is {MAX_AREA_PIXELS} pixels in total",
        )
    client = getattr(request.app.state, "cdse", None)
    if client is None:
        raise HTTPException(status_code=503, detail="CDSE credentials are not configured on the server")

    job = job_service.create_job(payload)
    background.add_task(job_service.run_job, job.id, client, request.app.state.model)
    return job


@router.get("/{job_id}", response_model=Job)
def get_analysis(job_id: JobId) -> Job:
    job = job_service.load_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def _file(job_id: str, name: str, media_type: str) -> FileResponse:
    path = job_service.job_dir(job_id) / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not available (is the job finished?)")
    return FileResponse(path, media_type=media_type)


@router.get("/{job_id}/preview.png")
def get_preview(job_id: JobId) -> FileResponse:
    return _file(job_id, "preview.png", "image/png")


@router.get("/{job_id}/mask.tif")
def get_mask(job_id: JobId) -> FileResponse:
    return _file(job_id, "mask.tif", "image/tiff")