from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.api import acquisitions, health, jobs, predict
from backend.core.config import MODEL_PATH, settings
from backend.ml.model import FloodModel
from backend.sources.cdse import CDSEClient
from backend.services.jobs import recover_interrupted_jobs


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. "
            "Place resnet18.onnx in backend/models/ and run scripts/add_logits_output.py, "
            "or set MODEL_PATH."
        )
    app.state.model = FloodModel(MODEL_PATH)
    has_credentials = bool(settings.cdse_client_id and settings.cdse_client_secret)
    app.state.cdse = (
        CDSEClient(settings.cdse_client_id, settings.cdse_client_secret) if has_credentials else None
    )
    recover_interrupted_jobs()
    yield


app = FastAPI(title="Disaster Risk Monitoring API", version="0.1.0", lifespan=lifespan)
app.include_router(health.router)
app.include_router(predict.router)
app.include_router(acquisitions.router)
app.include_router(jobs.router)