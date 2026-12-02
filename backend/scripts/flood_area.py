"""Flood extent for an area and an acquisition: CDSE download -> composite -> model -> files.

Usage: uv run python scripts/flood_area.py <west> <south> <east> <north> <acquisition YYYY-MM-DDTHH:MM:SS>
Example: uv run python scripts/flood_area.py -64.80 -12.28 -64.60 -12.08 2018-02-15T09:57:20
"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from backend.core.config import MODEL_PATH, settings
from backend.ml.composite import build_composite
from backend.ml.model import FloodModel
from backend.services.flood import flood_extent_for_area
from backend.sources.cdse import CDSEClient


def main(west: float, south: float, east: float, north: float, acquisition: str) -> None:
    t = datetime.strptime(acquisition, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    client = CDSEClient(settings.cdse_client_id, settings.cdse_client_secret)
    model = FloodModel(MODEL_PATH)

    start = time.perf_counter()
    result = flood_extent_for_area(client, model, (west, south, east, north), t)
    elapsed = time.perf_counter() - start

    scene = result.scene
    height, width = result.mask.shape
    print(f"area: {width}x{height} px ({width * 10 / 1000:.1f} x {height * 10 / 1000:.1f} km), {scene.crs}")
    print(f"valid pixels: {result.valid.mean():.1%}")
    print(f"flooded: {result.mask[result.valid].mean():.1%} of valid pixels, {result.flooded_area_km2:.2f} km2")
    print(f"total time: {elapsed:.0f} s")

    out = Path("reports")
    out.mkdir(exist_ok=True)
    with rasterio.open(
        out / "flood_mask.tif", "w", driver="GTiff", height=height, width=width,
        count=1, dtype="uint8", crs=scene.crs, transform=scene.transform, compress="lzw",
    ) as dst:
        dst.write(result.mask, 1)

    overlay = build_composite(scene.vv, scene.vh)
    flood = result.mask == 1
    overlay[flood] = (0.4 * overlay[flood] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
    Image.fromarray(overlay).save(out / "flood_overlay.png")
    print("saved reports/flood_mask.tif and reports/flood_overlay.png")


if __name__ == "__main__":
    main(*(float(v) for v in sys.argv[1:5]), sys.argv[5])