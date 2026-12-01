"""Explore how the course PNG blue channel relates to the raw dB ratio VV/VH.

Usage: uv run python scripts/explore_blue.py
"""
import numpy as np
from PIL import Image

from backend.core.config import PROJECT_DIR
from backend.ml.composite import read_s1_chip

REPO = PROJECT_DIR.parent
BINS = [(-np.inf, 0.0), (0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.0), (1.0, np.inf)]

for tif in sorted((REPO / "raw_data" / "S1Hand").glob("*_S1Hand.tif")):
    chip = tif.name.removesuffix("_S1Hand.tif")
    vv, vh = read_s1_chip(tif)
    vv, vh = vv.astype(np.float64), vh.astype(np.float64)
    png = REPO / "flood_data" / "images" / "all_images" / f"{chip}.png"
    blue = np.asarray(Image.open(png).convert("RGB"))[..., 2].astype(int)
    with np.errstate(all="ignore"):
        ratio = vv / vh

    print(f"\n== {chip}")
    for lo, hi in BINS:
        sel = (ratio >= lo) & (ratio < hi)
        if sel.any():
            b = blue[sel]
            print(f"  ratio [{lo}, {hi}): {sel.sum():7} px   course B min {b.min():3}  median {int(np.median(b)):3}  max {b.max():3}")
    sel = vv > 0
    if sel.any():
        b = blue[sel]
        print(f"  VV > 0 dB: {sel.sum()} px   course B min {b.min()}  median {int(np.median(b))}  max {b.max()}")