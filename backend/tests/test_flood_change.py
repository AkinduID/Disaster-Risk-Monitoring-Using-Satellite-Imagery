import numpy as np

from backend.services.flood import NEW_FLOOD, PERSISTENT, RECEDED, FloodChange, FloodResult


def make(mask, valid=None) -> FloodResult:
    mask = np.array(mask, dtype=np.uint8)
    valid = np.ones(mask.shape, dtype=bool) if valid is None else np.array(valid, dtype=bool)
    return FloodResult(mask=mask, valid=valid, scene=None)


def test_change_classes():
    event = make([[1, 1, 0, 1]])
    reference = make([[1, 0, 1, 1]], valid=[[True, True, True, False]])
    classes = FloodChange(event, reference).classes
    assert classes.tolist() == [[PERSISTENT, NEW_FLOOD, RECEDED, 0]]  # last pixel: no reference data