from datetime import datetime, timezone

from backend.sources.cdse import build_process_request, grid_for_bbox, plan_blocks, utm_epsg


def test_utm_zone_selection():
    assert utm_epsg(-64.7, -12.2) == 32720  # southern hemisphere, zone 20
    assert utm_epsg(81.2, 8.6) == 32644  # northern hemisphere, zone 44


def test_grid_is_aligned_to_ten_metres():
    epsg, west, north, width, height = grid_for_bbox((-64.80, -12.28, -64.60, -12.08))
    assert epsg == 32720
    assert west % 10 == 0 and north % 10 == 0
    assert 2000 < width < 2400 and 2000 < height < 2400


def test_blocks_cover_the_grid_exactly():
    blocks = plan_blocks(2200, 2100, block=1024)
    assert sum(h * w for _, _, h, w in blocks) == 2200 * 2100
    assert max(h for _, _, h, _ in blocks) <= 1024


def test_request_can_target_a_utm_grid():
    t = datetime(2018, 2, 15, tzinfo=timezone.utc)
    body = build_process_request((0.0, 0.0, 10240.0, 10240.0), t, t, 1024, 1024, epsg=32720)
    assert body["input"]["bounds"]["properties"]["crs"].endswith("/EPSG/0/32720")