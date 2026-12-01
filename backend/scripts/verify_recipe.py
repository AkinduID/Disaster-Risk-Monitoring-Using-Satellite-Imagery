"""Test the reconstructed composite recipe against raw Sen1Floods11 chips.

Usage: uv run python scripts/verify_recipe.py <dataset_dir> <raw_data_dir>
"""
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image


def candidates(vv: np.ndarray, vh: np.ndarray) -> list[tuple[str, int, np.ndarray]]:
    """Candidate reconstructions: (name, PNG channel index, uint8-like array)."""
    r = np.floor(255 * (np.clip(vv, -23, 0) + 23) / 24)
    g = np.floor(255 * (np.clip(vh, -28, -5) + 28) / 29)
    b_raw = np.floor(255 * np.clip(vv / vh, 0, 1))
    b_clipped = np.floor(255 * np.clip(np.clip(vv, -23, 0) / np.clip(vh, -28, -5), 0, 1))
    return [
        ("R: floor(clip(VV,-23,0))", 0, r),
        ("G: floor(clip(VH,-28,-5))", 1, g),
        ("B: clip(VV/VH) raw dB", 2, b_raw),
        ("B: clip(VV/VH) clipped dB", 2, b_clipped),
    ]


def main(dataset_dir: str, raw_dir: str) -> None:
    images_dir = Path(dataset_dir) / "images" / "all_images"

    for tif in sorted((Path(raw_dir) / "S1Hand").glob("*_S1Hand.tif")):
        chip = tif.name.removesuffix("_S1Hand.tif")
        with rasterio.open(tif) as src:
            vv = src.read(1).astype(np.float64)
            vh = src.read(2).astype(np.float64)
        png = np.asarray(Image.open(images_dir / f"{chip}.png").convert("RGB")).astype(np.float64)
        valid = np.isfinite(vv) & np.isfinite(vh)
        print(f"\n== {chip}  (valid pixels: {valid.mean():.1%})")

        with np.errstate(all="ignore"):
            for name, channel, pred in candidates(vv, vh):
                diff = np.abs(pred - png[..., channel])[valid]
                print(
                    f"  {name:28} exact {np.mean(diff == 0):6.1%}   "
                    f"within 1: {np.mean(diff <= 1):6.1%}   mean abs diff {diff.mean():.2f}"
                )

        for label, band, limit, channel in (("VV > 0 dB", vv, 0, 0), ("VH > -5 dB", vh, -5, 1)):
            sel = valid & (band > limit)
            if sel.any():
                vals = png[..., channel][sel]
                print(
                    f"  {label}: {sel.sum()} pixels, PNG value min {vals.min():.0f}, "
                    f"median {np.median(vals):.0f}, max {vals.max():.0f}"
                )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])