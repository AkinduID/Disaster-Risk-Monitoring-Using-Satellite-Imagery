import numpy as np

from backend.ml.preprocess import TILE_SIZE


def tile_grid(height: int, width: int, tile: int = TILE_SIZE) -> list[tuple[int, int]]:
    """Top-left corners of non-overlapping tiles that cover the whole image."""
    return [(top, left) for top in range(0, height, tile) for left in range(0, width, tile)]


def extract_tile(image: np.ndarray, top: int, left: int, tile: int = TILE_SIZE) -> np.ndarray:
    """Cut a (tile, tile, C) patch; edge tiles are mirror-padded to full size."""
    patch = image[top : top + tile, left : left + tile]
    pad_h = tile - patch.shape[0]
    pad_w = tile - patch.shape[1]
    if pad_h or pad_w:
        # Mirror instead of zero-fill: black padding looks like water to a SAR model.
        patch = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return patch