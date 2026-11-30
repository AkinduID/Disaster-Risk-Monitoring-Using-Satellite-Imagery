from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.api import health, predict
from backend.core.config import MODEL_PATH
from backend.ml.model import FloodModel


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. "
            "Place resnet18.onnx in backend/models/ and run scripts/add_logits_output.py, "
            "or set MODEL_PATH."
        )
    app.state.model = FloodModel(MODEL_PATH)
    yield


app = FastAPI(title="Disaster Risk Monitoring API", version="0.1.0", lifespan=lifespan)
app.include_router(health.router)
app.include_router(predict.router)