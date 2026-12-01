"""Tile dataset images into one large composite for testing scene handling.

Usage: uv run python scripts/make_mosaic.py <dataset_dir> [columns] [rows]
"""
import random
import sys
from pathlib import Path

from PIL import Image


def main(data_dir: str, cols: int = 3, rows: int = 2) -> None:
    images_dir = Path(data_dir) / "images" / "all_images"
    names = sorted(p.name for p in images_dir.glob("*.png"))
    random.seed(2)
    chosen = random.sample(names, cols * rows)

    mosaic = Image.new("RGB", (512 * cols, 512 * rows))
    for i, name in enumerate(chosen):
        tile = Image.open(images_dir / name).convert("RGB")
        mosaic.paste(tile, ((i % cols) * 512, (i // cols) * 512))

    Path("reports").mkdir(exist_ok=True)
    mosaic.save("reports/mosaic.png")
    print(f"saved reports/mosaic.png ({512 * cols}x{512 * rows}) from: {', '.join(chosen)}")


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:4]))