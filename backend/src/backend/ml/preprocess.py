import numpy as np
from PIL import Image

TILE_SIZE = 512


def preprocess(image: Image.Image) -> np.ndarray:
    """512x512 RGB composite tile -> float32 array of shape (1, 3, 512, 512).

    Same steps as the course notebooks: scale to roughly [-1, 1],
    swap to BGR, move channels first, add a batch dimension.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    scaled = (rgb - 127.5) * 0.00784313725490196
    bgr = scaled[:, :, ::-1]
    chw = np.transpose(bgr, (2, 0, 1))
    return np.ascontiguousarray(chw[np.newaxis, ...])