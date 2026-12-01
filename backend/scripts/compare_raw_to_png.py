"""Compare raw Sen1Floods11 S1 chips (VV/VH GeoTIFF) with the course's RGB PNG tiles.

Usage: uv run python scripts/compare_raw_to_png.py <dataset_dir> <raw_data_dir>
"""
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image


def fit_channel(name: str, raw: np.ndarray, png: np.ndarray) -> None:
    """Fit png ~ slope * raw + intercept on unsaturated pixels and report how exact it is."""
    valid = np.isfinite(raw) & (png > 0) & (png < 255)
    if valid.sum() < 100:
        print(f"  {name}: too few unsaturated pixels to fit")
        return
    x, y = raw[valid], png[valid].astype(np.float64)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    r = np.corrcoef(x, y)[0, 1]
    print(
        f"  {name}: png = {slope:.3f} * raw + {intercept:.2f}  "
        f"(r = {r:.4f}, residual RMS {np.sqrt((residual**2).mean()):.2f})  "
        f"0 at {-intercept / slope:.2f}, 255 at {(255 - intercept) / slope:.2f}  "
        f"clipped: {(png == 0).mean():.1%} at 0, {(png == 255).mean():.1%} at 255"
    )


def main(dataset_dir: str, raw_dir: str) -> None:
    images_dir = Path(dataset_dir) / "images" / "all_images"
    masks_dir = Path(dataset_dir) / "masks" / "all_masks"

    for tif in sorted((Path(raw_dir) / "S1Hand").glob("*_S1Hand.tif")):
        chip = tif.name.removesuffix("_S1Hand.tif")
        print(f"\n== {chip}")

        with rasterio.open(tif) as src:
            print(
                f"  raw: {src.count} bands, dtype {src.dtypes[0]}, "
                f"{src.width}x{src.height}, nodata {src.nodata}, descriptions {src.descriptions}"
            )
            vv = src.read(1).astype(np.float64)
            vh = src.read(2).astype(np.float64)
        for name, band in (("VV", vv), ("VH", vh)):
            p = np.percentile(band[np.isfinite(band)], [0, 1, 50, 99, 100])
            print(f"  {name} raw percentiles (0/1/50/99/100): {np.round(p, 2).tolist()}")

        png = np.asarray(Image.open(images_dir / f"{chip}.png").convert("RGB"))
        print(f"  png shape: {png.shape}")
        if png.shape[:2] != vv.shape:
            print("  size mismatch, skipping")
            continue

        r, g, b = (png[..., i] for i in range(3))
        fit_channel("R vs VV", vv, r)
        fit_channel("G vs VH", vh, g)
        fit_channel("B vs (VV - VH)", vv - vh, b)
        ratio = np.clip((r / 255.0) / np.maximum(g / 255.0, 1e-6), 0, 1) * 255
        print(f"  B vs clip(R/G): mean abs difference {np.abs(b - ratio).mean():.2f}")

        label_path = Path(raw_dir) / "LabelHand" / f"{chip}_LabelHand.tif"
        mask = np.asarray(Image.open(masks_dir / f"{chip}.png").convert("L"))
        with rasterio.open(label_path) as src:
            label = src.read(1)
        if label.shape == mask.shape:
            for value, text in ((-1, "no data"), (0, "not water"), (1, "water")):
                sel = label == value
                if sel.any():
                    print(
                        f"  LabelHand {text:9}: {sel.mean():6.1%} of pixels, "
                        f"course mask says flood on {(mask[sel] == 255).mean():.1%} of them"
                    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])