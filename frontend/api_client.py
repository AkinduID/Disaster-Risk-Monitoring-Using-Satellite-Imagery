import os

import httpx

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")


def predict(filename: str, data: bytes, content_type: str, threshold: float) -> dict:
    response = httpx.post(
        f"{BACKEND_URL}/predict",
        params={"threshold": threshold},
        files={"file": (filename, data, content_type)},
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()


def list_acquisitions(west: float, south: float, east: float, north: float, start: str, end: str) -> list[str]:
    response = httpx.get(
        f"{BACKEND_URL}/acquisitions",
        params={"west": west, "south": south, "east": east, "north": north, "start": start, "end": end},
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()


def create_job(payload: dict) -> dict:
    response = httpx.post(f"{BACKEND_URL}/jobs", json=payload, timeout=30.0)
    response.raise_for_status()
    return response.json()


def get_job(job_id: str) -> dict:
    response = httpx.get(f"{BACKEND_URL}/jobs/{job_id}", timeout=30.0)
    response.raise_for_status()
    return response.json()


def get_job_file(job_id: str, name: str) -> bytes:
    response = httpx.get(f"{BACKEND_URL}/jobs/{job_id}/{name}", timeout=120.0)
    response.raise_for_status()
    return response.content