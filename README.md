# Disaster Risk Monitoring Using Satellite Imagery

<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white"/></a>
<a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white"/></a>
<a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white"/></a>
<a href="https://code.visualstudio.com/"><img src="https://custom-icon-badges.demolab.com/badge/Visual%20Studio%20Code-0078d7.svg?logo=visualstudiocode&logoColor=white"/></a>
<a href="https://jupyter.org/"><img src="https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white"/></a>
<a href="https://opencv.org/">
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white"/></a>
<a href="https://onnx.ai/"><img src="https://img.shields.io/badge/ONNX-005CED?logo=ONNX&logoColor=white"/></a>
<a href="https://docs.nvidia.com/cuda/"><img src="https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=fff"/></a>

A flood-detection web app built on Sentinel-1 SAR imagery. A FastAPI backend runs a U-Net segmentation model (ONNX Runtime) and a Streamlit frontend lets you upload an image tile and see the predicted flood mask.

The model and the original notebooks come from the NVIDIA DLI short course *Disaster Risk Monitoring Using Satellite Imagery*, which I completed. This repository turns that course work into a standalone application.

> **Status: early development.** The inference path works end to end for 512×512 tiles. Raw scene handling, in-app training and deployment are still planned (see the [roadmap](#roadmap)).

## What works today

- Upload a 512×512 PNG composite tile and get back a flood mask and the flooded fraction of the tile.
- Real model inference on CPU with ONNX Runtime (no GPU needed to run the app).
- Streamlit UI showing the original tile next to the predicted mask.
- Automated tests for the API and the preprocessing code, plus a script to validate the model against the dataset.

## Project structure

```
.
├── backend/                   # FastAPI service (uv project)
│   ├── pyproject.toml
│   ├── models/                # ONNX model goes here (not tracked in git)
│   ├── scripts/
│   │   └── validate_model.py  # scores the model on dataset tiles
│   ├── src/backend/
│   │   ├── main.py            # app creation, model loading at startup
│   │   ├── api/               # routers: health, predict
│   │   ├── core/config.py     # settings (model path)
│   │   ├── ml/                # preprocessing and ONNX model wrapper
│   │   ├── schemas/           # request/response models
│   │   └── services/          # application logic, no FastAPI imports
│   └── tests/
├── frontend/                  # Streamlit app (uv project)
│   ├── main.py
│   └── api_client.py
└── legacy/                    # original course notebooks and first prototype (reference only)
```

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (it installs the right Python version for you; the projects target Python 3.12)
- Git
- The trained model file and, optionally, the dataset (see [Model and data](#model-and-data))

Install uv:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## Setup

```bash
git clone https://github.com/AkinduID/Disaster-Risk-Monitoring-Using-Satellite-Imagery.git
cd Disaster-Risk-Monitoring-Using-Satellite-Imagery

# install backend dependencies
cd backend
uv sync

# install frontend dependencies
cd ../frontend
uv sync
```

Each project has its own virtual environment, so you never need to activate one manually. Use `uv run <command>` inside the project folder.

## Model and data

The model file and the dataset are **not stored in this repository**.

**Model.** Place the exported ONNX file at:

```
backend/models/resnet18.onnx
```

or point to it with the `MODEL_PATH` environment variable. The backend refuses to start if the file is missing.

The model is a TAO U-Net with a ResNet-18 backbone, fine-tuned from an NVIDIA NGC pretrained model on the course dataset (5 epochs, batch size 1, `cross_dice_sum` loss). To produce your own, follow the notebooks in `legacy/notebooks/` inside the NVIDIA DLI environment and export `resnet18.onnx` from the model export step.

**Dataset.** The course data is derived from [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11). The validation script expects this layout:

```
<dataset_dir>/
├── images/all_images/*.png    # 512×512 3-channel composites
└── masks/all_masks/*.png      # masks with 0 = not flood, 255 = flood
```

## Running the app

Start the two services in separate terminals.

**Backend** (from `backend/`):

```bash
uv run fastapi dev src/backend/main.py
```

- API: http://127.0.0.1:8000
- Interactive docs: http://127.0.0.1:8000/docs

**Frontend** (from `frontend/`):

```bash
uv run streamlit run main.py
```

- App: http://localhost:8501

### Configuration

| Variable      | Used by  | Default                          | Purpose                              |
| ------------- | -------- | -------------------------------- | ------------------------------------ |
| `MODEL_PATH`  | backend  | `backend/models/resnet18.onnx`   | Location of the ONNX model           |
| `BACKEND_URL` | frontend | `http://127.0.0.1:8000`          | Where the frontend finds the backend |

Example (PowerShell): `$env:BACKEND_URL = "http://localhost:9000"`

## API

### `GET /health`

Returns `{"status": "ok"}`.

### `POST /predict`

Multipart upload with one field, `file`: a **512×512 PNG** composite tile. Other sizes and formats are rejected (415 for non-PNG, 422 for the wrong size).

```bash
curl -F "file=@tile.png" http://127.0.0.1:8000/predict
```

Response:

```json
{
  "filename": "tile.png",
  "width": 512,
  "height": 512,
  "flooded_fraction": 0.078,
  "mask_png_base64": "iVBORw0KGgo..."
}
```

`mask_png_base64` is a PNG where white pixels are predicted flood.

## Model input format

The model expects a 3-channel composite built from the two Sentinel-1 polarizations:

| Channel | Content                                              |
| ------- | ---------------------------------------------------- |
| R       | VV, clipped to 0–1, values above 0.7 set to 0        |
| G       | VH, clipped to 0–1                                   |
| B       | VV / VH ratio, clipped to 0–1                        |

Before inference the tile is scaled with `(x - 127.5) * 0.00784313725490196`, converted to **BGR** channel order, and reshaped to `(1, 3, 512, 512)`. The output is a per-pixel class map: `0` = not flood, `1` = flood. Screenshots or browser-exported images are not valid input.

## Testing and validation

```bash
cd backend
uv run pytest            # unit and API tests
uv run ruff check .      # linting
```

Score the model against the dataset (pooled IoU, precision and recall):

```bash
uv run python scripts/validate_model.py "<path to dataset_dir>"
```

Current baseline on 100 tiles sampled from the full dataset (training and validation tiles mixed, so the numbers are optimistic): IoU 0.349, precision 0.76, recall 0.39. The model tends to under-predict flood, which is expected after only 5 training epochs.

## Roadmap

- [x] FastAPI backend and Streamlit frontend
- [x] Real model inference with ONNX Runtime
- [ ] Handle full scenes: tiling, stitching, building the composite from raw VV and VH bands
- [ ] Georeferenced output: flood polygons (GeoJSON), area in km², map view
- [ ] Training and validation pipeline with a proper held-out set
- [ ] MLOps: experiment tracking, model registry, reproducible runs
- [ ] Docker setup and hosted deployment

## Legacy code

`legacy/` holds the original course notebooks and my first Streamlit prototype. They are kept for reference and will be removed later.

## Acknowledgements

- NVIDIA Deep Learning Institute, *Disaster Risk Monitoring Using Satellite Imagery*, for the course, notebooks and the NGC pretrained model.
- Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). *Sen1Floods11: a georeferenced data set to train and test deep learning flood algorithms for Sentinel-1.* CVPR Workshops, pp. 210–211. Data provided by [Cloud to Street](https://www.cloudtostreet.ai/).
- Contains modified Copernicus Sentinel-1 data.

The course materials and the dataset have their own terms, so check them before redistributing anything derived from them.