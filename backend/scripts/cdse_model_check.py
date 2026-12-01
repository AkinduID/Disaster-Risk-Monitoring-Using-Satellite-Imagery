"""Does the model give the same answer on CDSE data as on the original chip?

Usage: uv run python scripts/cdse_model_check.py <chip_id> <acquisition YYYY-MM-DDTHH:MM:SS>
Example: uv run python scripts/cdse_model_check.py Bolivia_294583 2018-02-15T09:57:20
"""
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import rasterio
from rasterio.warp import transform_bounds

from backend.core.config import DEFAULT_THRESHOLD, MODEL_PATH, PROJECT_DIR, settings
from backend.ml.composite import build_composite, read_s1_chip
from backend.ml.model import FloodModel
from backend.services.scene import segment_scene
from backend.sources.cdse import CDSEClient


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def main(chip: str, acquisition: str) -> None:
    tif = PROJECT_DIR.parent / "raw_data" / "S1Hand" / f"{chip}_S1Hand.tif"
    with rasterio.open(tif) as src:
        bbox = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        size = (src.width, src.height)
    chip_vv, chip_vh = read_s1_chip(tif)

    t = datetime.strptime(acquisition, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    client = CDSEClient(settings.cdse_client_id, settings.cdse_client_secret)
    cdse_vv, cdse_vh = client.fetch_sentinel1(
        bbox, t - timedelta(minutes=1), t + timedelta(minutes=1), *size
    )
    valid = np.isfinite(cdse_vv) & np.isfinite(cdse_vh)

    model = FloodModel(MODEL_PATH)
    pred_chip = segment_scene(model, build_composite(chip_vv, chip_vh), DEFAULT_THRESHOLD) == 1
    pred_cdse = segment_scene(model, build_composite(cdse_vv, cdse_vh), DEFAULT_THRESHOLD) == 1
    pred_cdse &= valid  # no-data becomes black in the composite and looks like water

    print(f"valid CDSE pixels: {valid.mean():.1%}")
    print(f"flooded fraction  original chip: {pred_chip[valid].mean():.1%}   CDSE: {pred_cdse[valid].mean():.1%}")
    print(f"IoU between the two predictions: {iou(pred_chip & valid, pred_cdse):.3f}")
    print(f"pixel agreement: {(pred_chip == pred_cdse)[valid].mean():.1%}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])