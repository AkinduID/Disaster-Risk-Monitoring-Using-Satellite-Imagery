import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/src/backend/core/config.py -> parents[3] is the backend/ project folder
PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_DIR / "models" / "resnet18_logits.onnx"))
DEFAULT_THRESHOLD = float(os.getenv("FLOOD_THRESHOLD", "0.3"))
JOBS_DIR = Path(os.getenv("JOBS_DIR", PROJECT_DIR / "data" / "jobs"))

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_DIR / ".env", extra="ignore")

    cdse_client_id: str = ""
    cdse_client_secret: str = ""


settings = Settings()