from datetime import date, datetime, time, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request

from backend.sources.cdse import CDSEError

router = APIRouter(tags=["acquisitions"])

MAX_RANGE_DAYS = 90


@router.get("/acquisitions", response_model=list[datetime])
def list_acquisitions(
    request: Request,
    west: Annotated[float, Query(ge=-180, le=180)],
    south: Annotated[float, Query(ge=-90, le=90)],
    east: Annotated[float, Query(ge=-180, le=180)],
    north: Annotated[float, Query(ge=-90, le=90)],
    start: date,
    end: date,
) -> list[datetime]:
    """Sentinel-1 acquisition times (UTC) covering the area between two dates."""
    if west >= east or south >= north:
        raise HTTPException(status_code=422, detail="Bounding box must satisfy west < east and south < north")
    if end < start or (end - start).days > MAX_RANGE_DAYS:
        raise HTTPException(status_code=422, detail=f"Date range must be 0 to {MAX_RANGE_DAYS} days")
    client = getattr(request.app.state, "cdse", None)
    if client is None:
        raise HTTPException(status_code=503, detail="CDSE credentials are not configured on the server")

    try:
        return client.search_dates(
            (west, south, east, north),
            datetime.combine(start, time.min, tzinfo=timezone.utc),
            datetime.combine(end + timedelta(days=1), time.min, tzinfo=timezone.utc),
        )
    except CDSEError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc