import time
from datetime import datetime

import httpx
import numpy as np
from rasterio.io import MemoryFile

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

CATALOG_URL = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"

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


def build_process_request(
    bbox: tuple[float, float, float, float],
    start: datetime,
    end: datetime,
    width: int = 512,
    height: int = 512,
) -> dict:
    """Process API request body. bbox is (min_lon, min_lat, max_lon, max_lat)."""
    return {
        "input": {
            "bounds": {
                "bbox": list(bbox),
                "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"},
            },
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

    def fetch_sentinel1(
        self,
        bbox: tuple[float, float, float, float],
        start: datetime,
        end: datetime,
        width: int = 512,
        height: int = 512,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (VV, VH) in dB as float32 arrays; no-data pixels are NaN."""
        response = httpx.post(
            PROCESS_URL,
            json=build_process_request(bbox, start, end, width, height),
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
    
    def search_dates(self, bbox: tuple[float, float, float, float], start: datetime, end: datetime ) -> list[datetime]:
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