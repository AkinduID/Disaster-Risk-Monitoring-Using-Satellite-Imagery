from datetime import datetime, timezone

import pytest

from backend.sources.cdse import CDSEClient, CDSEError, build_process_request


def test_request_uses_the_processing_the_model_was_trained_on():
    start = datetime(2018, 2, 1, tzinfo=timezone.utc)
    end = datetime(2018, 3, 1, tzinfo=timezone.utc)
    body = build_process_request((-65.0, -17.0, -64.9, -16.9), start, end)
    data = body["input"]["data"][0]
    assert data["type"] == "sentinel-1-grd"
    assert data["processing"]["backCoeff"] == "SIGMA0_ELLIPSOID"
    assert data["processing"]["orthorectify"] is True
    assert data["dataFilter"]["acquisitionMode"] == "IW"
    assert data["dataFilter"]["resolution"] == "HIGH"
    assert data["dataFilter"]["timeRange"]["from"] == "2018-02-01T00:00:00Z"


def test_client_requires_credentials():
    with pytest.raises(CDSEError):
        CDSEClient("", "")