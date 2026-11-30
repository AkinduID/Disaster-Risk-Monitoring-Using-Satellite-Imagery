import base64
import io

import numpy as np
from PIL import Image

from backend.ml.model import FloodModel
from backend.ml.preprocess import preprocess


def segment(model: FloodModel, image: Image.Image, threshold: float) -> np.ndarray:
    """Run the flood model on one 512x512 tile. Returns (512, 512) uint8, 1 = flood."""
    return model.predict(preprocess(image), threshold)[0]


def mask_to_png_base64(mask: np.ndarray) -> str:
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")