import numpy as np
import rasterio


def read_s1_chip(path) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-band Sentinel-1 GeoTIFF (band 1 = VV, band 2 = VH, values in dB)."""
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32), src.read(2).astype(np.float32)


def build_composite(vv_db: np.ndarray, vh_db: np.ndarray) -> np.ndarray:
    """Raw Sentinel-1 backscatter in dB -> the uint8 RGB composite the model was trained on.

    Reverse-engineered from the course tiles: red and green match them exactly on three
    Sen1Floods11 chips, blue on about 99.5% of pixels.
      R: VV clipped to [-23, 0] dB, scaled (-23 -> 0, +1 -> 255), truncated
      G: VH clipped to [-28, -5] dB, scaled (-28 -> 0, +1 -> 255), truncated
      B: VV / VH (both negative in dB), clipped to [0.2, 1.0], times 255, truncated
    """
    if vv_db.shape != vh_db.shape:
        raise ValueError(f"VV and VH must have the same shape, got {vv_db.shape} and {vh_db.shape}")

    vv = vv_db.astype(np.float64)
    vh = vh_db.astype(np.float64)
    red = np.floor(255 * (np.clip(vv, -23, 0) + 23) / 24)
    green = np.floor(255 * (np.clip(vh, -28, -5) + 28) / 29)
    with np.errstate(divide="ignore", invalid="ignore"):
        blue = np.floor(255 * np.clip(vv / vh, 0.2, 1.0))

    composite = np.dstack((red, green, blue))
    return np.nan_to_num(composite, nan=0.0).astype(np.uint8)  # NaN (no data) -> 0