import io

from typing import Annotated
from fastapi import APIRouter, HTTPException, Query, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from backend.core.config import DEFAULT_THRESHOLD
from backend.ml.preprocess import TILE_SIZE
from backend.schemas.prediction import PredictionResponse
from backend.services.segmentation import mask_to_png_base64, segment



router = APIRouter(tags=["prediction"])

ALLOWED_TYPES = {"image/png"}  # lossless only: JPEG artifacts change the model's input
MAX_BYTES = 20 * 1024 * 1024  # 20 MB


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile,
    request: Request,
    threshold: Annotated[float, Query(ge=0.0, le=1.0)] = DEFAULT_THRESHOLD,
) -> PredictionResponse:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Only PNG images are supported")

    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 20 MB)")

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Could not read the file as an image") from exc

    if image.size != (TILE_SIZE, TILE_SIZE):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Image must be {TILE_SIZE}x{TILE_SIZE} pixels "
                f"(got {image.width}x{image.height}). Larger scenes will need tiling."
            ),
        )

    # Inference is CPU-bound; run it in a thread so the event loop stays responsive.
    mask = await run_in_threadpool(segment, request.app.state.model, image, threshold)

    return PredictionResponse(
        filename=file.filename or "upload",
        width=image.width,
        height=image.height,
        threshold=threshold,
        flooded_fraction=float(mask.mean()),
        mask_png_base64=mask_to_png_base64(mask),
    )