# FloodNex backend

The backend is a FastAPI service that loads an ONNX flood-segmentation model at startup and exposes health and tile-prediction endpoints. The live prediction endpoint accepts one pre-composited 512×512 PNG tile at a time.

For the full project overview, see the [repository README](../README.md). For the Streamlit client, see the [frontend README](../frontend/README.md).

## Requirements and installation

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- A compatible ONNX model file (see [Model setup](#model-setup))

From this directory, install the runtime dependencies:

```bash
uv sync
```

Install the development dependencies as well to run tests, linting, and the model conversion helper:

```bash
uv sync --group dev
```

## Model setup

The backend loads `models/resnet18_logits.onnx` by default, relative to this project directory. The model must provide the logits output expected by the inference code; the model file is not included in the repository.

If you have the original `resnet18.onnx` model, place it in `models/` and run the conversion helper:

```bash
uv run python scripts/add_logits_output.py
```

This creates `models/resnet18_logits.onnx`. Alternatively, set `MODEL_PATH` to an existing compatible model file. The backend exits with an error at startup if the configured model cannot be found.

## Run the API

Start the development server from this directory:

```bash
uv run fastapi dev src/backend/main.py
```

The API is available at <http://127.0.0.1:8000>. Interactive documentation is at <http://127.0.0.1:8000/docs>.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_PATH` | `models/resnet18_logits.onnx` | Path to the logits-output ONNX model |
| `FLOOD_THRESHOLD` | `0.3` | Default flood-probability threshold |
| `CDSE_CLIENT_ID` | Empty | Optional Copernicus Data Space client ID for backend CDSE helper use |
| `CDSE_CLIENT_SECRET` | Empty | Optional Copernicus Data Space client secret for backend CDSE helper use |

The CDSE credentials may be placed in a local `.env` file; start with `.env.example` and keep real credentials private. These credentials are not required for the currently exposed health or prediction endpoints. The CDSE client and scene-processing helpers are not yet wired to an API endpoint or the frontend.

## API

### `GET /health`

Returns `{"status":"ok"}` when the service is running.

### `POST /predict`

Send a lossless PNG in a multipart `file` field. The optional `threshold` query parameter must be between `0` and `1`; if omitted, `FLOOD_THRESHOLD` is used.

```bash
curl -F "file=@tile.png" "http://127.0.0.1:8000/predict?threshold=0.3"
```

The JSON response includes the filename, image dimensions, threshold, flooded-pixel fraction, and a base64-encoded PNG mask. The decoded mask uses black for non-flood pixels and white for predicted flood pixels. Errors include:

- `415` for non-PNG uploads
- `400` for unreadable image data
- `413` for files larger than 20 MB
- `422` for dimensions other than 512×512 or an out-of-range threshold

## Image processing

The backend has two processing paths: the live API processes an uploaded, pre-composited tile, while the separate area-analysis script fetches and processes Sentinel-1 data. Both paths use the same ONNX model and pixel preprocessing.

### Uploaded PNG tile

The live `POST /predict` flow processes each upload as follows:

1. **Validate and decode:** Accept only PNG uploads up to 20 MB, decode the image, and require exactly 512×512 pixels. The endpoint does not resize or reproject images.
2. **Prepare the model input:** Convert to RGB, cast pixel values to `float32`, scale each channel with `(x - 127.5) * 0.00784313725490196` (approximately `[-1, 1]`), reorder RGB to BGR, and transpose from height-width-channel to channel-height-width. The resulting ONNX input has shape `(1, 3, 512, 512)`.
3. **Run inference:** ONNX Runtime executes on CPU. The model returns per-pixel class scores; the backend applies a numerically stable softmax and takes class `1` as the flood probability.
4. **Create the prediction:** Mark pixels whose flood probability is greater than or equal to the selected threshold. If no threshold is supplied, use `FLOOD_THRESHOLD` (default `0.3`). The backend calculates the fraction of pixels marked as flood and encodes the binary mask as a PNG in the JSON response.

The uploaded image must already be a three-channel composite in the format expected by the trained model. An arbitrary RGB image is not equivalent to a Sentinel-1 composite.

### Standalone Sentinel-1 area analysis

The `scripts/flood_area.py` workflow performs these additional steps; they are not currently exposed through the API or frontend:

1. **Fetch a scene area:** Request Sentinel-1 VV and VH backscatter and a data-availability mask from Copernicus Data Space for the requested bounding box and acquisition time. The helper builds a 10 m UTM grid and downloads large areas in blocks; the overall limit is 4096×4096 pixels.
2. **Build the three-channel composite:** Convert VV and VH values in dB into an 8-bit RGB image using the reconstructed course-tile recipe:
   - Red encodes VV clipped to `[-23, 0]` dB.
   - Green encodes VH clipped to `[-28, -5]` dB.
   - Blue encodes the VV/VH ratio, clipped to `[0.2, 1.0]`.
   Missing values are filled with zero for composite generation, but their validity is tracked separately.
3. **Tile and infer:** Cover the composite with non-overlapping 512×512 tiles, mirror-pad partial tiles at the right and bottom edges, and infer in batches. Each tile uses the same RGB-to-BGR scaling and ONNX model steps as the PNG endpoint. Crop predictions back to the original area dimensions after inference.
4. **Exclude missing data and write results:** Set predictions at invalid satellite pixels to non-flood, calculate the flooded fraction over valid pixels and estimated area in km², then write a georeferenced `reports/flood_mask.tif` and a visual `reports/flood_overlay.png`.

The API path works only with already-composited 512×512 PNGs; it does not ingest raw GeoTIFF scenes or return georeferenced predictions.

## Standalone area analysis

The backend also includes a command-line workflow for downloading a bounded Sentinel-1 area from Copernicus Data Space, building a model composite, running tiled inference, and saving georeferenced results. This workflow is separate from the FastAPI endpoints and frontend.

It requires the ONNX model and Copernicus Data Space client credentials. Copy `.env.example` to `.env` and set `CDSE_CLIENT_ID` and `CDSE_CLIENT_SECRET` in that local file. Do not commit credentials.

Run it from this directory with a WGS84 bounding box (`west south east north`) and an acquisition timestamp in UTC:

```bash
uv run python scripts/flood_area.py -64.80 -12.28 -64.60 -12.08 2018-02-15T09:57:20
```

The script prints the grid size, valid-pixel fraction, flooded-pixel fraction, estimated flooded area, and elapsed time. It writes `reports/flood_mask.tif` with georeferencing and `reports/flood_overlay.png`. The requested area is limited to 4096×4096 pixels at 10 m resolution.

## Tests and development tools

Run the backend tests and linter from this directory:

```bash
uv run pytest
uv run ruff check .
```

The real-model tests require a compatible model file and may be skipped if it is unavailable. Tests for preprocessing and API validation do not require a separate satellite dataset.

For model validation, prepare a dataset with matching PNGs under `images/all_images/` and `masks/all_masks/`, then run:

```bash
uv run python scripts/validate_model.py "<dataset_dir>" 100
uv run python scripts/compare_tiles.py "<dataset_dir>" 6
```

The validator reports IoU, precision, and recall at multiple thresholds. The comparison script writes its visualization to `reports/comparison.png`.
