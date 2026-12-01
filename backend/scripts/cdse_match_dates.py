"""Find which CDSE acquisition matches an original Sen1Floods11 chip, and how closely.

Usage: uv run python scripts/cdse_match_dates.py <chip_id> <start YYYY-MM-DD> <end YYYY-MM-DD>
Example: uv run python scripts/cdse_match_dates.py Bolivia_294583 2018-02-01 2018-03-01
"""
import sys
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import rasterio
from rasterio.warp import transform_bounds

from backend.core.config import PROJECT_DIR, settings
from backend.sources.cdse import CDSEClient


def block_mean(x: np.ndarray, k: int = 8) -> np.ndarray:
    h, w = (x.shape[0] // k) * k, (x.shape[1] // k) * k
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # blocks that are entirely NaN
        return np.nanmean(x[:h, :w].reshape(h // k, k, w // k, k), axis=(1, 3))


def compare(ref: np.ndarray, new: np.ndarray) -> tuple[float, float]:
    a, b = block_mean(ref), block_mean(new)
    valid = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[valid], b[valid])[0, 1]), float(np.median(b[valid] - a[valid]))


def main(chip: str, start: str, end: str) -> None:
    tif = PROJECT_DIR.parent / "raw_data" / "S1Hand" / f"{chip}_S1Hand.tif"
    with rasterio.open(tif) as src:
        bbox = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        ref_vv, ref_vh = src.read(1).astype(np.float32), src.read(2).astype(np.float32)
        size = (src.width, src.height)

    parse = lambda d: datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    client = CDSEClient(settings.cdse_client_id, settings.cdse_client_secret)
    dates = client.search_dates(bbox, parse(start), parse(end) + timedelta(days=1))
    print(f"{chip}: {len(dates)} acquisitions found between {start} and {end}")

    print(f"{'acquisition (UTC)':22} {'valid':>6} {'VV corr':>8} {'VH corr':>8} {'VV offset':>10} {'VH offset':>10}")
    for t in dates:
        vv, vh = client.fetch_sentinel1(
            bbox, t - timedelta(minutes=1), t + timedelta(minutes=1), *size
        )
        valid = np.isfinite(vv).mean()
        r_vv, d_vv = compare(ref_vv, vv)
        r_vh, d_vh = compare(ref_vh, vh)
        print(f"{t:%Y-%m-%d %H:%M:%S}    {valid:6.1%} {r_vv:8.3f} {r_vh:8.3f} {d_vv:+9.2f} dB {d_vh:+8.2f} dB")


if __name__ == "__main__":
    main(*sys.argv[1:4])