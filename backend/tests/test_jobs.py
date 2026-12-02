from datetime import datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from backend.main import app
from backend.schemas.jobs import JobRequest, JobStatus
from backend.services import jobs
from backend.services.flood import FloodResult
from backend.sources.cdse import SceneData


def make_request() -> JobRequest:
    return JobRequest(
        west=-64.75, south=-12.23, east=-64.65, north=-12.13,
        acquisition=datetime(2018, 2, 15, 9, 57, 20, tzinfo=timezone.utc),
    )


def fake_result() -> FloodResult:
    vv = np.full((20, 30), -10.0, dtype=np.float32)
    vh = np.full((20, 30), -15.0, dtype=np.float32)
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[5:10, 5:10] = 1  # 25 water pixels
    scene = SceneData(vv, vh, "EPSG:32720", from_origin(300000, 8650000, 10, 10),
                      datetime(2018, 2, 15, tzinfo=timezone.utc))
    return FloodResult(mask=mask, valid=np.ones(mask.shape, dtype=bool), scene=scene,
                       timings={"download_s": 1.0, "inference_s": 0.5})


def test_successful_job_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(jobs, "flood_extent_for_area", lambda *args, **kwargs: fake_result())

    job = jobs.create_job(make_request())
    assert jobs.load_job(job.id).status == JobStatus.queued

    jobs.run_job(job.id, client=None, model=None)
    done = jobs.load_job(job.id)
    assert done.status == JobStatus.done
    assert done.result.flooded_area_km2 == pytest.approx(25 * 100 / 1e6)
    assert (tmp_path / job.id / "mask.tif").exists()
    assert (tmp_path / job.id / "preview.png").exists()


def test_failed_job_records_the_error(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(jobs, "flood_extent_for_area", boom)

    job = jobs.create_job(make_request())
    jobs.run_job(job.id, client=None, model=None)
    failed = jobs.load_job(job.id)
    assert failed.status == JobStatus.failed
    assert "boom" in failed.error


def test_load_job_rejects_bad_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path)
    assert jobs.load_job("../../etc/passwd") is None


def test_api_rejects_bad_boxes():
    client = TestClient(app)  # no "with": startup is not triggered
    flipped = {"west": 1, "south": 0, "east": 0, "north": 1, "acquisition": "2018-02-15T09:57:20Z"}
    assert client.post("/jobs", json=flipped).status_code == 422

    huge = {"west": -65, "south": -13, "east": -64, "north": -12, "acquisition": "2018-02-15T09:57:20Z"}
    assert client.post("/jobs", json=huge).status_code == 422

def test_interrupted_jobs_are_marked_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path)
    interrupted = jobs.create_job(make_request())  # stays "queued", as if the server died
    finished = jobs.create_job(make_request())
    finished.status = JobStatus.done
    jobs._save(finished)

    assert jobs.recover_interrupted_jobs() == 1
    assert jobs.load_job(interrupted.id).status == JobStatus.failed
    assert jobs.load_job(finished.id).status == JobStatus.done