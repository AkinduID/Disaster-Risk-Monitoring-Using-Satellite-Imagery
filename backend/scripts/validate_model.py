"""Score the model at several flood-probability thresholds.

Usage: uv run python scripts/validate_model.py <dataset_dir> [num_tiles]
"""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from backend.core.config import MODEL_PATH
from backend.ml.model import FloodModel
from backend.ml.preprocess import preprocess

THRESHOLDS = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]


def main(data_dir: str, n: int = 100) -> None:
    images_dir = Path(data_dir) / "images" / "all_images"
    masks_dir = Path(data_dir) / "masks" / "all_masks"

    names = sorted(p.name for p in images_dir.glob("*.png"))
    random.seed(0)
    names = random.sample(names, min(n, len(names)))

    model = FloodModel(MODEL_PATH)
    counts = {t: np.zeros(3, dtype=np.int64) for t in THRESHOLDS}  # tp, fp, fn
    truth_px = 0
    total_px = 0

    for name in names:
        proba = model.predict_proba(preprocess(Image.open(images_dir / name)))[0]
        truth = np.asarray(Image.open(masks_dir / name).convert("L")) == 255
        truth_px += int(truth.sum())
        total_px += truth.size
        for t in THRESHOLDS:
            pred = proba >= t
            counts[t] += (
                np.logical_and(pred, truth).sum(),
                np.logical_and(pred, ~truth).sum(),
                np.logical_and(~pred, truth).sum(),
            )

    print(f"tiles: {len(names)}   true flood pixels: {truth_px / total_px:.1%}")
    for t, (tp, fp, fn) in counts.items():
        print(
            f"threshold {t:<5} IoU {tp / max(tp + fp + fn, 1):.3f}  "
            f"precision {tp / max(tp + fp, 1):.3f}  "
            f"recall {tp / max(tp + fn, 1):.3f}  "
            f"predicted flood {(tp + fp) / total_px:.1%}"
        )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100)