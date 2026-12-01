import numpy as np
import pytest

from backend.ml.composite import build_composite


def test_build_composite_known_values():
    vv = np.array([[-23.0, -10.0, 5.0]])
    vh = np.array([[-28.0, -20.0, -2.0]])
    out = build_composite(vv, vh)
    assert out.shape == (1, 3, 3)
    assert out.dtype == np.uint8
    assert out[0, :, 0].tolist() == [0, 138, 244]  # above 0 dB is clipped to 244
    assert out[0, :, 1].tolist() == [0, 70, 202]  # above -5 dB is clipped to 202
    assert out[0, :, 2].tolist() == [209, 127, 51]  # ratio of dB values, clipped to [0.2, 1]


def test_build_composite_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        build_composite(np.zeros((4, 4)), np.zeros((4, 5)))