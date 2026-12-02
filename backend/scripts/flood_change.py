"""Before/after flood map: water at the event versus a reference acquisition.

Usage: uv run python scripts/flood_change.py <west> <south> <east> <north> <event time> <reference time>
Example: uv run python scripts/flood_change.py -64.75 -12.23 -64.65 -12.13 2018-02-15T09:57:20 2018-02-03T09:57:20
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from backend.core.config import MODEL_PATH, settings
from backend.ml.composite import build_composite
from backend.ml.model import FloodModel
from backend.services.flood import DRY, NEW_FLOOD, PERSISTENT, RECEDED, area_km2, flood_change_for_area
from backend.sources.cdse import CDSEClient

COLOURS = {PERSISTENT: (0, 200, 255), NEW_FLOOD: (255, 0, 0), RECEDED: (255, 220, 0)}


def parse(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def main(west: float, south: float, east: float, north: float, event: str, reference: str) -> None:
    client = CDSEClient(settings.cdse_client_id, settings.cdse_client_secret)
    model = FloodModel(MODEL_PATH)
    change = flood_change_for_area(client, model, (west, south, east, north), parse(event), parse(reference))

    classes = change.classes
    scene = change.event.scene
    for name, result in (("event", change.event), ("reference", change.reference)):
        t = result.timings
        print(f"{name}: valid {result.valid.mean():.1%}, water {result.flooded_area_km2:.2f} km2, "
              f"download {t['download_s']:.0f} s, inference {t['inference_s']:.0f} s")
    print(f"persistent water: {area_km2(classes == PERSISTENT):.2f} km2")
    print(f"NEW flood:        {area_km2(classes == NEW_FLOOD):.2f} km2")
    print(f"receded water:    {area_km2(classes == RECEDED):.2f} km2")

    out = Path("reports")
    out.mkdir(exist_ok=True)
    with rasterio.open(
        out / "flood_change.tif", "w", driver="GTiff", height=classes.shape[0], width=classes.shape[1],
        count=1, dtype="uint8", crs=scene.crs, transform=scene.transform, compress="lzw",
    ) as dst:
        dst.write(classes, 1)

    overlay = build_composite(scene.vv, scene.vh)
    for value, colour in COLOURS.items():
        sel = classes == value
        overlay[sel] = (0.4 * overlay[sel] + 0.6 * np.array(colour)).astype(np.uint8)
    Image.fromarray(overlay).save(out / "flood_change.png")
    print("saved reports/flood_change.tif (0 dry, 1 persistent, 2 new flood, 3 receded) and reports/flood_change.png")


if __name__ == "__main__":
    main(*(float(v) for v in sys.argv[1:5]), sys.argv[5], sys.argv[6])