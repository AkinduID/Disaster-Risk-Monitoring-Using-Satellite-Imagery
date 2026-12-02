# FloodNex — Deep Learning-Powered Flood Risk Monitoring Using Satellite Imagery

<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white"/></a>
<a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white"/></a>
<a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white"/></a>
<a href="https://code.visualstudio.com/"><img src="https://custom-icon-badges.demolab.com/badge/Visual%20Studio%20Code-0078d7.svg?logo=visualstudiocode&logoColor=white"/></a>
<a href="https://jupyter.org/"><img src="https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white"/></a>
<a href="https://onnx.ai/"><img src="https://img.shields.io/badge/ONNX-005CED?logo=ONNX&logoColor=white"/></a>
<a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/badge/uv-261230.svg?logo=uv&logoColor=#de5fe9"/></a>

FloodNex is a flood-segmentation application for Sentinel-1 satellite image tiles. A FastAPI backend runs an ONNX model, and a Streamlit frontend lets you upload a tile and inspect the predicted flood mask and overlay.

The application is based on work from NVIDIA DLI's *Disaster Risk Monitoring Using Satellite Imagery* course. The original course notebooks and an earlier prototype are retained in `legacy/` for reference.

> **Scope:** The live API and UI handle one pre-composited 512×512 PNG tile at a time. They do not ingest raw satellite scenes, create composites, or georeference predictions.

## Repository layout

```text
.
├── backend/                  # FastAPI API and ONNX inference
│   ├── models/               # Local model files (ignored by Git)
│   ├── reports/              # Validation outputs and visual comparisons
│   ├── scripts/              # Model export, validation, and standalone area analysis
│   ├── src/backend/
│   │   ├── api/              # Health and prediction endpoints
│   │   ├── core/config.py    # Model path and default threshold
│   │   ├── ml/               # Preprocessing, model wrapper, composites, tiling
│   │   ├── schemas/          # Prediction response schema
│   │   ├── services/         # Tile and scene segmentation helpers
│   │   └── sources/          # Copernicus Data Space client
│   └── tests/
├── frontend/                 # Streamlit application and API client
├── flood_data/               # Optional local Sen1Floods11 data (ignored by Git)
├── raw_data/                 # Sentinel-1 and hand-labeled source GeoTIFFs
└── legacy/                   # Course notebooks and earlier prototype
```

The live API and Streamlit app handle uploaded PNG tiles. A separate `backend/scripts/flood_area.py` command-line workflow uses the scene, composite, and Copernicus Data Space modules to analyze a geographic area; it is not connected to the API or UI.

## Data and assets

- Running the app does not require the Sen1Floods11 dataset. It requires a compatible ONNX model and a pre-composited 512×512 PNG tile to analyze.
- `flood_data/` contains optional Sen1Floods11 metadata/catalog and image/mask data when available locally. It is used by validation scripts, not by the live prediction endpoint.
- `raw_data/` contains Sentinel-1 and hand-labeled GeoTIFF source data for research and preprocessing. The live endpoint does not read these files.
- The original notebooks and prototype in `legacy/` are reference material and are not part of the current app runtime.

## Architecture

```mermaid
flowchart LR
    user[User]

    subgraph frontend["Streamlit frontend"]
        ui["main.py<br/>Upload, threshold control, results"]
        client["api_client.py<br/>HTTP client"]
        ui --> client
    end

    subgraph backend["FastAPI backend"]
        app["main.py<br/>Application and model startup"]
        config["core/config.py<br/>MODEL_PATH and FLOOD_THRESHOLD"]
        health["GET /health"]
        predict["POST /predict"]
        segmentation["services/segmentation.py"]
        preprocess["ml/preprocess.py"]
        model["ml/model.py<br/>ONNX Runtime CPU"]

        app --> health
        app --> predict
        config -->|"model path"| app
        config -->|"default threshold"| predict
        app -->|"loads at startup"| model
        predict --> segmentation --> preprocess --> model
    end

    subgraph area["Standalone area analysis (not exposed via API/UI)"]
        cli["scripts/flood_area.py"]
        flood["services/flood.py"]
        cdse["sources/cdse.py<br/>Copernicus Data Space"]
        composite["ml/composite.py"]
        scene["services/scene.py + ml/tiling.py"]
        outputs["Georeferenced mask, overlay,<br/>and flooded-area summary"]

        cli --> flood -->|"request area and acquisition"| cdse
        cdse -->|"Sentinel-1 VV/VH data"| flood
        flood --> composite --> scene -->|"tile inference"| model
        model -->|"predictions"| flood
        flood --> outputs
    end

    onnx[("models/resnet18_logits.onnx")]
    user --> ui
    client -->|"HTTP multipart request"| predict
    predict -->|"JSON response"| client
    onnx -->|"loaded at startup"| model
    cli -->|"loads model and CDSE credentials"| config
```

## Data flow

```mermaid
flowchart TD
    tile["Pre-composited 512×512 PNG tile"] --> upload["Upload in Streamlit UI"]
    threshold["Selected flood threshold"] --> request["Frontend API client"]
    upload --> request
    request -->|"multipart PNG + threshold query"| api["FastAPI POST /predict"]
    api --> validate{"PNG, <= 20 MB,<br/>readable, 512×512,<br/>threshold 0–1?"}
    validate -->|"No: return HTTP error"| error["400 / 413 / 415 / 422"]
    validate -->|"Yes"| preprocess["Convert to RGB, scale,<br/>reverse to BGR, CHW float32"]
    preprocess --> inference["ONNX Runtime CPU inference"]
    inference --> scores["Class-1 flood probabilities"]
    scores --> mask["Threshold probabilities<br/>to binary flood mask"]
    mask --> response["Encode mask as PNG/base64;<br/>calculate flooded fraction"]
    response -->|"JSON response"| render["Streamlit decodes and displays<br/>tile, mask, overlay, fraction"]

    subgraph standalone["Separate CLI area-analysis flow (not connected to the UI/API)"]
        area["WGS84 bounding box<br/>and acquisition time"] --> script["scripts/flood_area.py"]
        script --> cdse["CDSE Process API<br/>fetch Sentinel-1 VV/VH at 10 m"]
        cdse --> composite["Build model composite"]
        composite --> tiling["Tile scene and run ONNX inference"]
        tiling --> georef["Mask no-data pixels;<br/>compute flooded area"]
        georef --> files["Write georeferenced flood_mask.tif<br/>and flood_overlay.png"]
    end
```

## Features

- Upload a 512×512 PNG tile and receive a per-pixel flood prediction.
- Adjust the flood-probability threshold in the UI.
- View the input, binary prediction mask, and a flood-highlight overlay.
- Run ONNX Runtime inference with the CPU execution provider.
- Test the API and preprocessing code; optionally validate predictions against the Sen1Floods11 tile layout.

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- A compatible ONNX model file (see [Model setup](#model-setup))
- The Sen1Floods11-derived dataset is only needed for model validation

Install `uv` using the [official instructions](https://docs.astral.sh/uv/getting-started/installation/).

## Install

Clone the repository, then install each project's dependencies in its own directory:

```bash
git clone https://github.com/AkinduID/Disaster-Risk-Monitoring-Using-Satellite-Imagery.git
cd Disaster-Risk-Monitoring-Using-Satellite-Imagery

cd backend
uv sync

cd ../frontend
uv sync
```

Run commands with `uv run` from the corresponding project directory; each project has a separate environment.

## Model setup

Model files are excluded from Git. The backend defaults to `backend/models/resnet18_logits.onnx`, which must expose the pre-argmax tensor used by the inference code.

If you have the original `resnet18.onnx` model, place it in `backend/models/`, then create the logits-output model:

```bash
cd backend
uv sync --group dev
uv run python scripts/add_logits_output.py
```

This writes `backend/models/resnet18_logits.onnx`. Alternatively, set `MODEL_PATH` to a compatible logits-output ONNX model. The backend reports a startup error if the configured file is missing.

## Run locally

Start the backend and frontend in separate terminals.

**Backend** (from `backend/`):

```bash
uv run fastapi dev src/backend/main.py
```

- API: <http://127.0.0.1:8000>
- Interactive API documentation: <http://127.0.0.1:8000/docs>

**Frontend** (from `frontend/`):

```bash
uv run streamlit run main.py
```

- App: <http://localhost:8501>

### Configuration

| Variable | Component | Default | Description |
| --- | --- | --- | --- |
| `MODEL_PATH` | Backend | `backend/models/resnet18_logits.onnx` | Path to the logits-output ONNX model |
| `FLOOD_THRESHOLD` | Backend | `0.3` | Default probability threshold for classifying a pixel as flood |
| `BACKEND_URL` | Frontend | `http://127.0.0.1:8000` | Base URL used by the frontend to call the API |

The frontend's threshold slider passes its selected value to the backend for each prediction. For example, in PowerShell:

```powershell
$env:BACKEND_URL = "http://localhost:9000"
```

## Input format and preprocessing

Upload a lossless PNG that is exactly 512×512 pixels. The image should be a three-channel composite tile in the format expected by the trained model; a screenshot or an arbitrary RGB image is not a substitute for the satellite composite.

The backend converts the image to RGB, scales pixel values using `(x - 127.5) * 0.00784313725490196`, changes the channel order to BGR, and passes a `float32` tensor with shape `(1, 3, 512, 512)` to the model. The output is a binary mask where class `1` represents flood.

## API

### `GET /health`

Returns the service health status:

```json
{"status": "ok"}
```

### `POST /predict`

Send a PNG tile as multipart form data in the `file` field. The optional `threshold` query parameter must be between `0` and `1`; if omitted, the configured default is used.

```bash
curl -F "file=@tile.png" "http://127.0.0.1:8000/predict?threshold=0.3"
```

Successful responses contain the original filename, image dimensions, threshold, flooded-pixel fraction, and a base64-encoded PNG mask:

```json
{
  "filename": "tile.png",
  "width": 512,
  "height": 512,
  "threshold": 0.3,
  "flooded_fraction": 0.078,
  "mask_png_base64": "iVBORw0KGgo..."
}
```

The decoded mask is black for non-flood pixels and white for predicted flood pixels. Invalid media types return `415`, unreadable image data returns `400`, images with the wrong dimensions or thresholds return `422`, and uploads larger than 20 MB return `413`.

## Tests and model validation

Run the backend tests and linter from `backend/`:

```bash
uv run pytest
uv run ruff check .
```

The real-model prediction tests are skipped if the configured model file is unavailable.

For validation, provide a dataset directory containing matching PNG images and masks:

```text
<dataset_dir>/
├── images/
│   └── all_images/*.png
└── masks/
    └── all_masks/*.png
```

Run the validator from `backend/`; it samples up to 100 tiles by default and reports IoU, precision, and recall at several thresholds. Pass an optional second argument to choose the maximum number of tiles:

```bash
uv run python scripts/validate_model.py "<dataset_dir>" 100
```

To generate a visual comparison of predictions and ground truth:

```bash
uv run python scripts/compare_tiles.py "<dataset_dir>" 6
```

The comparison image is written to `backend/reports/comparison.png`.

## Current limitations and roadmap

- The live API and UI accept only pre-composited 512×512 tiles. Backend helpers for composites and tiled scene segmentation exist, but are not yet exposed as an end-to-end scene workflow.
- The live application does not currently retrieve satellite data, generate georeferenced flood polygons, calculate area in km², or provide a map view.
- The standalone area-analysis script downloads and segments a bounded area, but is a command-line workflow rather than an API or UI feature.
- A reproducible training pipeline, held-out evaluation, experiment tracking, model registry, Docker setup, and hosted deployment are not implemented.

## Acknowledgements

- NVIDIA Deep Learning Institute, *Disaster Risk Monitoring Using Satellite Imagery*, for the course materials, notebooks, and pretrained model workflow.
- Bonafilia, D., Tellman, B., Anderson, T., and Issenberg, E. (2020). *Sen1Floods11: a georeferenced data set to train and test deep learning flood algorithms for Sentinel-1.* CVPR Workshops, pp. 210–211. Data provided by [Cloud to Street](https://www.cloudtostreet.ai/).
- Contains modified Copernicus Sentinel-1 data.

The course materials and dataset have their own terms; review them before redistributing materials or derived data.
