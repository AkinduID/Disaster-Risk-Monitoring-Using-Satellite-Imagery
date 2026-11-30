"""Save a comparison grid: input | prediction | ground truth | errors.

Usage: uv run python scripts/compare_tiles.py <dataset_dir> [num_tiles]
"""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from backend.core.config import MODEL_PATH
from backend.ml.model import FloodModel
from backend.ml.preprocess import preprocess
from backend.core.config import DEFAULT_THRESHOLD, MODEL_PATH

PANEL = 256
HEADER = 20


def to_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB")


def error_map(pred: np.ndarray, truth: np.ndarray) -> Image.Image:
    out = np.zeros((*pred.shape, 3), dtype=np.uint8)
    out[pred & truth] = (0, 200, 0)     # green: correct flood
    out[pred & ~truth] = (220, 0, 0)    # red: false alarm
    out[~pred & truth] = (240, 200, 0)  # yellow: missed flood
    return Image.fromarray(out)


def main(data_dir: str, n: int = 6) -> None:
    images_dir = Path(data_dir) / "images" / "all_images"
    masks_dir = Path(data_dir) / "masks" / "all_masks"

    names = sorted(p.name for p in images_dir.glob("*.png"))
    random.seed(1)
    random.shuffle(names)

    model = FloodModel(MODEL_PATH)
    rows = []
    for name in names:
        raw = np.asarray(Image.open(masks_dir / name).convert("L"))
        truth = raw == 255
        if truth.mean() < 0.01:  # skip tiles with almost no flood
            continue
        image = Image.open(images_dir / name).convert("RGB")
        pred = model.predict(preprocess(image), DEFAULT_THRESHOLD)[0] == 1
        print(
            f"{name}: mask values {np.unique(raw).tolist()}, "
            f"true flood {truth.mean():.1%}, predicted {pred.mean():.1%}"
        )
        rows.append([image, to_image(pred), to_image(truth), error_map(pred, truth)])
        if len(rows) == n:
            break

    sheet = Image.new("RGB", (PANEL * 4, HEADER + PANEL * len(rows)))
    draw = ImageDraw.Draw(sheet)
    for col, title in enumerate(["input", "prediction", "ground truth", "errors"]):
        draw.text((col * PANEL + 4, 4), title, fill=(255, 255, 255))
    for r, panels in enumerate(rows):
        for c, panel in enumerate(panels):
            sheet.paste(panel.resize((PANEL, PANEL), Image.NEAREST), (c * PANEL, HEADER + r * PANEL))

    Path("reports").mkdir(exist_ok=True)
    sheet.save("reports/comparison.png")
    print("saved reports/comparison.png  (green = correct, red = false alarm, yellow = missed)")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)