"""Request one chip footprint from CDSE and compare its statistics with the original chip.

Usage: uv run python scripts/cdse_smoke_test.py <chip_id> <start YYYY-MM-DD> <end YYYY-MM-DD>
Example: uv run python scripts/cdse_smoke_test.py Bolivia_294583 2018-02-01 2018-03-01
"""
import sys
from datetime import datetime, timezone

import numpy as np
import rasterio
from rasterio.warp import transform_bounds

from backend.core.config import PROJECT_DIR, settings
from backend.sources.cdse import CDSEClient


def describe(name: str, vv: np.ndarray, vh: np.ndarray) -> None:
    valid = np.isfinite(vv) & np.isfinite(vh)
    print(f"  {name}: shape {vv.shape}, valid pixels {valid.mean():.1%}")
    for band, values in (("VV", vv), ("VH", vh)):
        p = np.nanpercentile(values, [1, 50, 99])
        print(f"    {band} dB percentiles (1/50/99): {np.round(p, 1).tolist()}")


def main(chip: str, start: str, end: str) -> None:
    tif = PROJECT_DIR.parent / "raw_data" / "S1Hand" / f"{chip}_S1Hand.tif"
    with rasterio.open(tif) as src:
        bbox = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        ref_vv, ref_vh = src.read(1), src.read(2)
        size = (src.width, src.height)
    print(f"{chip}: bbox (lon/lat) {tuple(round(v, 4) for v in bbox)}")
    describe("original chip", ref_vv, ref_vh)

    client = CDSEClient(settings.cdse_client_id, settings.cdse_client_secret)
    parse = lambda d: datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    vv, vh = client.fetch_sentinel1(bbox, parse(start), parse(end), *size)
    describe("from CDSE", vv, vh)


if __name__ == "__main__":
    main(*sys.argv[1:4])