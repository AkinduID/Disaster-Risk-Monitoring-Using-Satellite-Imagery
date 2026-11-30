import os
from pathlib import Path

# backend/src/backend/core/config.py -> parents[3] is the backend/ project folder
PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_DIR / "models" / "resnet18_logits.onnx"))
DEFAULT_THRESHOLD = float(os.getenv("FLOOD_THRESHOLD", "0.3"))