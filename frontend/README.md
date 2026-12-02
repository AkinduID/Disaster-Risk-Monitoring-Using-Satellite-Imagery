# FloodNex frontend

The Streamlit frontend supports two workflows: analyze a geographic area from Sentinel-1 imagery or upload a pre-composited tile for flood prediction. Results appear in the main view, with analysis controls in the sidebar.

The sidebar contains the flood threshold, the **Analyze an area** controls, and the **Upload a tile** control. The main view places job details beside a map or prediction preview.

For the full project overview and backend setup, see the [repository README](../README.md).

## Requirements and installation

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- The backend running with a compatible ONNX model
- Copernicus Data Space credentials configured in the backend for area analysis

The frontend and backend use separate Python projects and environments. From this directory, install the frontend dependencies with:

```bash
uv sync
```

## Run

Start the backend first (see [backend setup](../backend/README.md)), then run the frontend from this directory:

```bash
uv run streamlit run main.py
```

Open <http://localhost:8501> in a browser.

To use a backend at a different address, set `BACKEND_URL` before starting Streamlit. The default is `http://127.0.0.1:8000`.

PowerShell example:

```powershell
$env:BACKEND_URL = "http://localhost:9000"
uv run streamlit run main.py
```

## Area analysis

Expand **Analyze an area** in the sidebar and enter a WGS84 bounding box (`west`, `south`, `east`, `north`) and date range. Select **Find images**, choose a Sentinel-1 acquisition time in UTC, then select **Analyze**. Search ranges are limited to 90 days. The backend must have `CDSE_CLIENT_ID` and `CDSE_CLIENT_SECRET` configured; see the [backend configuration](../backend/README.md#configuration).

Area analysis runs as a background job. The frontend displays job status while it polls the backend, then shows the detected water area, flooded share of valid pixels, valid-data share, grid dimensions, CRS, and download/inference timings. The map panel shows a radar preview with detected water highlighted. Use **Download georeferenced mask (GeoTIFF)** to save the full-resolution result.

## Tile prediction

Expand **Upload a tile** in the sidebar and upload a lossless PNG that is exactly 512×512 pixels and already prepared in the format expected by the model. The frontend does not fetch satellite data, build composites, resize images, or tile larger scenes. See the backend's [PNG tile processing details](../backend/README.md#uploaded-png-tile).

The main view displays the predicted flooded fraction and provides tabs for the overlay, original image, and water mask. The **Flood threshold** slider in the sidebar applies to both workflows. Lower values generally predict more pixels as flooded.

The API client uses 60-second timeouts for prediction and acquisition search, 30 seconds for job creation/status, and 120 seconds for result-file downloads. Prediction results are cached for matching image data and threshold values.

## Troubleshooting

- **Cannot reach the backend:** confirm the API is running and `BACKEND_URL` points to its base address. Check the API at `/health`.
- **Area analysis is unavailable:** configure valid CDSE client credentials in `backend/.env`; acquisition search and area jobs return an error if credentials are missing.
- **No acquisitions found:** try a wider date range or a nearby bounding box. The search period cannot exceed 90 days.
- **Tile rejected:** verify the upload is a readable PNG with dimensions 512×512. The API also rejects uploads larger than 20 MB.
- **Backend fails to start:** configure the model file as described in the [backend model setup](../backend/README.md#model-setup).
