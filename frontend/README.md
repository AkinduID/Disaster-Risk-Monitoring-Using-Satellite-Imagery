# FloodNex frontend

The frontend is a Streamlit application for submitting a satellite tile to the FloodNex API and viewing its flood prediction. It displays the original image, the binary flood mask, a color overlay, and the predicted flooded-pixel fraction.

For the full project overview and backend setup, see the [repository README](../README.md).

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- The backend running with a compatible ONNX model configured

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

The API client sends the selected threshold with each request and uses a 60-second timeout. Streamlit caches prediction results for matching image data and threshold values.

## Input and controls

Upload a lossless PNG that is exactly 512×512 pixels and is already prepared in the format expected by the model. The frontend does not fetch satellite data, build composites, resize images, or tile larger scenes. See the [backend README](../backend/README.md#input-requirements) for the model input expectations.

The sidebar provides:

- **Flood threshold:** probability cutoff from 0.05 to 0.95. Lower values generally predict more pixels as flooded.
- **Overlay opacity:** controls the strength of the green flood highlight on the original image.

The displayed flooded area is a fraction of image pixels, not a geospatial area measurement.

## Troubleshooting

- **Cannot reach the backend:** confirm the API is running and `BACKEND_URL` points to its base address. Check the API at `/health`.
- **Request rejected:** verify the upload is a PNG tile with dimensions 512×512. The API also rejects unreadable images and uploads larger than 20 MB.
- **Backend fails to start:** configure the model file as described in the [backend model setup](../backend/README.md#model-setup).
