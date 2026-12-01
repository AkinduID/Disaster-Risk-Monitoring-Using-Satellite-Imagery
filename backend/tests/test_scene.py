import numpy as np

from backend.ml.preprocess import TILE_SIZE
from backend.ml.tiling import extract_tile, tile_grid
from backend.services.scene import segment_scene


class FakeModel:
    """Stands in for the ONNX model: flood wherever the blue input channel is bright."""

    def predict(self, batch: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        # After preprocessing, channel 0 of the batch holds the original blue channel.
        return (batch[:, 0] > 0).astype(np.uint8)


def test_tile_grid_covers_image():
    assert tile_grid(512, 512) == [(0, 0)]
    assert len(tile_grid(513, 1025)) == 2 * 3


def test_extract_tile_pads_edges():
    image = np.ones((700, 600, 3), dtype=np.uint8)
    assert extract_tile(image, 512, 512).shape == (TILE_SIZE, TILE_SIZE, 3)


def test_segment_scene_stitches_exactly():
    rng = np.random.default_rng(0)
    composite = rng.integers(0, 256, size=(700, 1100, 3), dtype=np.uint8)  # not a multiple of 512
    mask = segment_scene(FakeModel(), composite, threshold=0.5, batch_size=3)
    assert mask.shape == (700, 1100)
    assert np.array_equal(mask, (composite[..., 2] > 127.5).astype(np.uint8))