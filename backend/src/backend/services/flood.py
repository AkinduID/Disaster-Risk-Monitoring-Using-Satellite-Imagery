import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from backend.core.config import DEFAULT_THRESHOLD
from backend.ml.composite import build_composite
from backend.ml.model import FloodModel
from backend.services.scene import segment_scene
from backend.sources.cdse import PIXEL_SIZE_M, CDSEClient, SceneData

# Classes in a change map
DRY, PERSISTENT, NEW_FLOOD, RECEDED = 0, 1, 2, 3


def area_km2(mask: np.ndarray) -> float:
    return float(mask.sum()) * PIXEL_SIZE_M**2 / 1e6


@dataclass
class FloodResult:
    mask: np.ndarray  # (H, W) uint8, 1 = water; 0 = dry or no data
    valid: np.ndarray  # (H, W) bool, False where the satellite had no data
    scene: SceneData
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def flooded_area_km2(self) -> float:
        return area_km2(self.mask)


def flood_extent_for_area(
    client: CDSEClient,
    model: FloodModel,
    bbox: tuple[float, float, float, float],
    acquisition: datetime,
    threshold: float = DEFAULT_THRESHOLD,
) -> FloodResult:
    """Download an area, build the model input, run the model, and return the water mask."""
    start = time.perf_counter()
    scene = client.fetch_area(bbox, acquisition)
    downloaded = time.perf_counter()

    valid = np.isfinite(scene.vv) & np.isfinite(scene.vh)
    mask = segment_scene(model, build_composite(scene.vv, scene.vh), threshold)
    mask[~valid] = 0  # no-data pixels become black in the composite, which looks like water
    done = time.perf_counter()

    timings = {"download_s": downloaded - start, "inference_s": done - downloaded}
    return FloodResult(mask=mask, valid=valid, scene=scene, timings=timings)


@dataclass
class FloodChange:
    event: FloodResult
    reference: FloodResult

    @property
    def classes(self) -> np.ndarray:
        """(H, W) uint8: 0 dry or no data, 1 water in both, 2 water only at the event, 3 only in the reference."""
        valid = self.event.valid & self.reference.valid
        wet_event = (self.event.mask == 1) & valid
        wet_ref = (self.reference.mask == 1) & valid
        out = np.zeros(wet_event.shape, dtype=np.uint8)
        out[wet_event & wet_ref] = PERSISTENT
        out[wet_event & ~wet_ref] = NEW_FLOOD
        out[~wet_event & wet_ref] = RECEDED
        return out


def flood_change_for_area(
    client: CDSEClient,
    model: FloodModel,
    bbox: tuple[float, float, float, float],
    event_time: datetime,
    reference_time: datetime,
    threshold: float = DEFAULT_THRESHOLD,
) -> FloodChange:
    event = flood_extent_for_area(client, model, bbox, event_time, threshold)
    reference = flood_extent_for_area(client, model, bbox, reference_time, threshold)
    if event.mask.shape != reference.mask.shape or event.scene.transform != reference.scene.transform:
        raise ValueError("Event and reference grids do not line up")
    return FloodChange(event=event, reference=reference)