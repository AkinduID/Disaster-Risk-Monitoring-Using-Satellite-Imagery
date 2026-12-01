"""Segment a full scene; save the mask and an overlay in reports/.

Usage:
  uv run python scripts/segment_scene.py <composite.png>
  uv run python scripts/segment_scene.py <two-band VV/VH chip.tif>
"""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from backend.core.config import DEFAULT_THRESHOLD, MODEL_PATH
from backend.ml.composite import build_composite, read_s1_chip
from backend.ml.model import FloodModel
from backend.ml.tiling import tile_grid
from backend.services.scene import segment_scene


def load_composite(path: str) -> np.ndarray:
    if path.lower().endswith((".tif", ".tiff")):
        vv, vh = read_s1_chip(path)
        return build_composite(vv, vh)
    return np.asarray(Image.open(path).convert("RGB"))


def main(path: str) -> None:
    composite = load_composite(path)
    height, width = composite.shape[:2]
    n_tiles = len(tile_grid(height, width))
    print(f"scene: {width}x{height} px, {n_tiles} tiles")

    model = FloodModel(MODEL_PATH)
    start = time.perf_counter()
    mask = segment_scene(model, composite, DEFAULT_THRESHOLD)
    elapsed = time.perf_counter() - start
    print(f"inference: {elapsed:.1f} s ({elapsed / n_tiles:.2f} s per tile)")
    print(f"flooded fraction: {mask.mean():.1%}")

    out = Path("reports")
    out.mkdir(exist_ok=True)
    Image.fromarray(mask * 255).save(out / "scene_mask.png")
    overlay = composite.copy()
    flood = mask == 1
    overlay[flood] = (0.4 * overlay[flood] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
    Image.fromarray(overlay).save(out / "scene_overlay.png")
    print("saved reports/scene_mask.png and reports/scene_overlay.png")


if __name__ == "__main__":
    main(sys.argv[1])