import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta

import httpx
import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform_bounds

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"
CATALOG_URL = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"

CRS84 = "http://www.opengis.net/def/crs/OGC/1.3/CRS84"
PIXEL_SIZE_M = 10.0
MAX_BLOCK_PX = 1024  # pixels per request side
MAX_AREA_PIXELS = 4096 * 4096  # about 41 x 41 km at 10 m

# Returns VV and VH in dB (the API delivers linear power) plus the data mask.
EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{ bands: ["VV", "VH", "dataMask"] }],
    output: { bands: 3, sampleType: "FLOAT32" },
  };
}
function toDb(x) {
  return 10 * Math.log(x) / Math.LN10;
}
function evaluatePixel(s) {
  return [toDb(s.VV), toDb(s.VH), s.dataMask];
}
"""


class CDSEError(RuntimeError):
    pass


@dataclass
class SceneData:
    vv: np.ndarray  # (H, W) float32, dB, NaN where the satellite has no data
    vh: np.ndarray
    crs: str  # for example "EPSG:32720"
    transform: Affine  # pixel grid, 10 m
    acquisition: datetime


def utm_epsg(lon: float, lat: float) -> int:
    zone = min(int((lon + 180) // 6) + 1, 60)
    return (32600 if lat >= 0 else 32700) + zone


def grid_for_bbox(bbox: tuple[float, float, float, float]) -> tuple[int, float, float, int, int]:
    """WGS84 bbox (west, south, east, north) -> (epsg, west, north, width, height) on a 10 m UTM grid."""
    lon, lat = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    epsg = utm_epsg(lon, lat)
    west, south, east, north = transform_bounds("EPSG:4326", f"EPSG:{epsg}", *bbox)
    west = math.floor(west / PIXEL_SIZE_M) * PIXEL_SIZE_M
    south = math.floor(south / PIXEL_SIZE_M) * PIXEL_SIZE_M
    east = math.ceil(east / PIXEL_SIZE_M) * PIXEL_SIZE_M
    north = math.ceil(north / PIXEL_SIZE_M) * PIXEL_SIZE_M
    width = int(round((east - west) / PIXEL_SIZE_M))
    height = int(round((north - south) / PIXEL_SIZE_M))
    return epsg, west, north, width, height


def plan_blocks(height: int, width: int, block: int = MAX_BLOCK_PX) -> list[tuple[int, int, int, int]]:
    """Blocks covering the grid exactly: (top, left, block_height, block_width)."""
    return [
        (top, left, min(block, height - top), min(block, width - left))
        for top in range(0, height, block)
        for left in range(0, width, block)
    ]


def build_process_request(
    bbox: tuple[float, float, float, float],
    start: datetime,
    end: datetime,
    width: int = 512,
    height: int = 512,
    epsg: int | None = None,
) -> dict:
    """Process API request body. Without epsg, bbox is (min_lon, min_lat, max_lon, max_lat)."""
    crs = CRS84 if epsg is None else f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"
    return {
        "input": {
            "bounds": {"bbox": list(bbox), "properties": {"crs": crs}},
            "data": [
                {
                    "type": "sentinel-1-grd",
                    "dataFilter": {
                        "timeRange": {
                            "from": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "to": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                        "acquisitionMode": "IW",
                        "polarization": "DV",
                        "resolution": "HIGH",
                    },
                    "processing": {
                        "backCoeff": "SIGMA0_ELLIPSOID",
                        "orthorectify": True,
                        "demInstance": "COPERNICUS_30",
                    },
                }
            ],
        },
        "output": {
            "width": width,
            "height": height,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": EVALSCRIPT,
    }


class CDSEClient:
    def __init__(self, client_id: str, client_secret: str) -> None:
        if not client_id or not client_secret:
            raise CDSEError("CDSE_CLIENT_ID and CDSE_CLIENT_SECRET are not set (see backend/.env.example)")
        self._client_id = client_id
        self._client_secret = client_secret
        self._token: str | None = None
        self._token_expires_at = 0.0

    def _get_token(self) -> str:
        if self._token and time.time() < self._token_expires_at - 30:
            return self._token
        response = httpx.post(
            TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
            },
            timeout=30.0,
        )
        if response.status_code != 200:
            raise CDSEError(f"Token request failed ({response.status_code}): {response.text[:300]}")
        payload = response.json()
        self._token = payload["access_token"]
        self._token_expires_at = time.time() + float(payload.get("expires_in", 300))
        return self._token

    def search_dates(
        self, bbox: tuple[float, float, float, float], start: datetime, end: datetime
    ) -> list[datetime]:
        """Acquisition times of Sentinel-1 IW scenes covering the bbox, oldest first."""
        response = httpx.post(
            CATALOG_URL,
            json={
                "collections": ["sentinel-1-grd"],
                "datetime": f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}",
                "bbox": list(bbox),
                "limit": 100,
            },
            headers={"Authorization": f"Bearer {self._get_token()}"},
            timeout=60.0,
        )
        if response.status_code != 200:
            raise CDSEError(f"Catalog search failed ({response.status_code}): {response.text[:300]}")
        times = {
            datetime.fromisoformat(f["properties"]["datetime"].replace("Z", "+00:00"))
            for f in response.json().get("features", [])
            if f["properties"].get("sar:instrument_mode", "IW") == "IW"
        }
        return sorted(times)

    def fetch_sentinel1(
        self,
        bbox: tuple[float, float, float, float],
        start: datetime,
        end: datetime,
        width: int = 512,
        height: int = 512,
        epsg: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (VV, VH) in dB as float32 arrays; no-data pixels are NaN."""
        response = httpx.post(
            PROCESS_URL,
            json=build_process_request(bbox, start, end, width, height, epsg),
            headers={"Authorization": f"Bearer {self._get_token()}", "Accept": "image/tiff"},
            timeout=120.0,
        )
        if response.status_code != 200:
            raise CDSEError(f"Process API failed ({response.status_code}): {response.text[:300]}")

        with MemoryFile(response.content) as memfile, memfile.open() as src:
            vv, vh, mask = (src.read(i).astype(np.float32) for i in (1, 2, 3))
        invalid = (mask == 0) | ~np.isfinite(vv) | ~np.isfinite(vh)
        vv[invalid] = np.nan
        vh[invalid] = np.nan
        return vv, vh

    def fetch_area(
        self,
        bbox: tuple[float, float, float, float],
        acquisition: datetime,
        margin: timedelta = timedelta(minutes=1),
        max_pixels: int = MAX_AREA_PIXELS,
    ) -> SceneData:
        """Download an area (WGS84 bbox) from one acquisition as a 10 m UTM grid, in blocks."""
        epsg, west, north, width, height = grid_for_bbox(bbox)
        if width * height > max_pixels:
            raise CDSEError(f"Area is {width}x{height} pixels; the limit is {max_pixels} pixels in total")

        vv = np.full((height, width), np.nan, dtype=np.float32)
        vh = np.full((height, width), np.nan, dtype=np.float32)
        for top, left, h, w in plan_blocks(height, width):
            block_bbox = (
                west + left * PIXEL_SIZE_M,
                north - (top + h) * PIXEL_SIZE_M,
                west + (left + w) * PIXEL_SIZE_M,
                north - top * PIXEL_SIZE_M,
            )
            block_vv, block_vh = self.fetch_sentinel1(
                block_bbox, acquisition - margin, acquisition + margin, w, h, epsg
            )
            vv[top : top + h, left : left + w] = block_vv
            vh[top : top + h, left : left + w] = block_vh

        return SceneData(
            vv=vv,
            vh=vh,
            crs=f"EPSG:{epsg}",
            transform=from_origin(west, north, PIXEL_SIZE_M, PIXEL_SIZE_M),
            acquisition=acquisition,
        )