import numpy as np

from backend.ml.model import FloodModel
from backend.ml.preprocess import TILE_SIZE, preprocess_batch
from backend.ml.tiling import extract_tile, tile_grid


def segment_scene(
    model: FloodModel,
    composite: np.ndarray,
    threshold: float,
    batch_size: int = 4,
) -> np.ndarray:
    """(H, W, 3) uint8 composite of any size -> (H, W) uint8 mask, 1 = flood."""
    height, width = composite.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    positions = tile_grid(height, width)

    for start in range(0, len(positions), batch_size):
        chunk = positions[start : start + batch_size]
        batch = preprocess_batch([extract_tile(composite, top, left) for top, left in chunk])
        predictions = model.predict(batch, threshold)
        for (top, left), pred in zip(chunk, predictions):
            h = min(TILE_SIZE, height - top)  # crop away the padding
            w = min(TILE_SIZE, width - left)
            mask[top : top + h, left : left + w] = pred[:h, :w]
    return mask