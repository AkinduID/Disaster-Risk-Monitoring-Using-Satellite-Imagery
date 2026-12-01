import numpy as np
from PIL import Image

TILE_SIZE = 512


def preprocess_batch(tiles: list[np.ndarray]) -> np.ndarray:
    """List of (512, 512, 3) uint8 RGB tiles -> float32 batch of shape (N, 3, 512, 512).

    Same steps as the course notebooks: scale to roughly [-1, 1],
    swap to BGR, move channels first.
    """
    rgb = np.stack(tiles).astype(np.float32)  # (N, H, W, 3)
    scaled = (rgb - 127.5) * 0.00784313725490196
    bgr = scaled[..., ::-1]
    return np.ascontiguousarray(np.transpose(bgr, (0, 3, 1, 2)))


def preprocess(image: Image.Image) -> np.ndarray:
    """One 512x512 PIL image -> float32 array of shape (1, 3, 512, 512)."""
    return preprocess_batch([np.asarray(image.convert("RGB"))])