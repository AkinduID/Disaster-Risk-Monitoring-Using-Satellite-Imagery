"""Show where build_composite differs from the course PNG for one chip.

Usage: uv run python scripts/diff_chip.py <chip_id>   (for example USA_788696)
"""
import sys

import numpy as np
from PIL import Image

from backend.core.config import PROJECT_DIR
from backend.ml.composite import build_composite, read_s1_chip

REPO = PROJECT_DIR.parent
chip = sys.argv[1]

vv, vh = read_s1_chip(REPO / "raw_data" / "S1Hand" / f"{chip}_S1Hand.tif")
ours = build_composite(vv, vh).astype(int)
png_path = REPO / "flood_data" / "images" / "all_images" / f"{chip}.png"
course = np.asarray(Image.open(png_path).convert("RGB")).astype(int)

for i, name in enumerate("RGB"):
    diff = ours[..., i] - course[..., i]
    bad = diff != 0
    print(f"{name}: {bad.sum()} pixels differ ({bad.mean():.3%}), max abs diff {np.abs(diff).max()}")
    if bad.any():
        ys, xs = np.nonzero(bad)
        for y, x in list(zip(ys, xs))[:5]:
            print(f"    at ({y},{x}): VV {vv[y, x]!r}, VH {vh[y, x]!r}, ours {ours[y, x, i]}, course {course[y, x, i]}")