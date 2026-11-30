import numpy as np
import pytest
from PIL import Image

from backend.ml.preprocess import preprocess


def test_preprocess_shape_dtype_and_bgr_order():
    out = preprocess(Image.new("RGB", (512, 512), color=(255, 0, 0)))  # pure red
    assert out.shape == (1, 3, 512, 512)
    assert out.dtype == np.float32
    # BGR order: red ends up in channel 2 (about +1), blue in channel 0 (about -1)
    assert out[0, 2, 0, 0] == pytest.approx(1.0, abs=0.01)
    assert out[0, 0, 0, 0] == pytest.approx(-1.0, abs=0.01)