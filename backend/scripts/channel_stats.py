"""Per-channel statistics of dataset tiles (R = VV, G = VH, B = ratio).

Usage: uv run python scripts/channel_stats.py <dataset_dir> [num_tiles]
"""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main(data_dir: str, n: int = 100) -> None:
    images_dir = Path(data_dir) / "images" / "all_images"
    names = sorted(p.name for p in images_dir.glob("*.png"))
    random.seed(0)
    pixels = np.concatenate(
        [
            np.asarray(Image.open(images_dir / name).convert("RGB")).reshape(-1, 3)
            for name in random.sample(names, min(n, len(names)))
        ]
    )
    for i, label in enumerate(["R (VV)", "G (VH)", "B (ratio)"]):
        ch = pixels[:, i]
        print(
            f"{label:10} min {ch.min():3d}  mean {ch.mean():6.1f}  max {ch.max():3d}  "
            f"share above 178: {(ch > 178).mean():.1%}"
        )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100)