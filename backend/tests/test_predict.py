import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.core.config import MODEL_PATH
from backend.main import app


def make_png(size=(512, 512), color=0) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_rejects_non_png():
    client = TestClient(app)  # no "with": startup (model loading) is not triggered
    response = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def test_rejects_wrong_size():
    client = TestClient(app)
    response = client.post("/predict", files={"file": ("small.png", make_png((32, 32)), "image/png")})
    assert response.status_code == 422


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model file not present")
def test_predict_with_real_model():
    with TestClient(app) as client:  # "with" runs startup, which loads the model
        response = client.post("/predict", files={"file": ("tile.png", make_png(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"]) == (512, 512)
    assert 0.0 <= body["flooded_fraction"] <= 1.0

def test_rejects_invalid_threshold():
    client = TestClient(app)
    response = client.post(
        "/predict?threshold=1.5", files={"file": ("tile.png", make_png(), "image/png")}
    )
    assert response.status_code == 422


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model file not present")
def test_lower_threshold_never_finds_less_flood():
    files = {"file": ("tile.png", make_png(color=40), "image/png")}
    with TestClient(app) as client:
        strict = client.post("/predict?threshold=0.9", files=files).json()
        sensitive = client.post("/predict?threshold=0.1", files=files).json()
    assert sensitive["flooded_fraction"] >= strict["flooded_fraction"]