import numpy as np
import pytest
from PIL import Image

from backend.core.config import PROJECT_DIR
from backend.ml.composite import build_composite, read_s1_chip

REPO = PROJECT_DIR.parent
RAW = REPO / "raw_data" / "S1Hand"
PNGS = REPO / "flood_data" / "images" / "all_images"
CHIPS = ["Bolivia_294583", "Spain_8565131", "USA_788696"]


@pytest.mark.skipif(not (RAW.exists() and PNGS.exists()), reason="raw chips or dataset not available")
@pytest.mark.parametrize("chip", CHIPS)
def test_composite_matches_course_tiles(chip):
    vv, vh = read_s1_chip(RAW / f"{chip}_S1Hand.tif")
    ours = build_composite(vv, vh)
    course = np.asarray(Image.open(PNGS / f"{chip}.png").convert("RGB"))
    ours_i = ours.astype(int)
    course_i = course.astype(int)
    for channel in (0, 1, 2):
        diff = np.abs(ours_i[..., channel] - course_i[..., channel])
        assert diff.max() <= 1  # at most one grey level of rounding
        assert (diff == 0).mean() > 0.999