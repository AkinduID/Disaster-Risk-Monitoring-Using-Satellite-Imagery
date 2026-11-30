import base64
import io

import httpx
import streamlit as st
from PIL import Image

from api_client import predict

import numpy as np


def make_overlay(original: Image.Image, mask: Image.Image, opacity: float) -> Image.Image:
    base = np.asarray(original.convert("RGB"), dtype=np.float32)
    flood = np.asarray(mask.convert("L")) > 127
    tint = np.array([0, 255, 0], dtype=np.float32)  # lime green
    out = base.copy()
    out[flood] = (1 - opacity) * base[flood] + opacity * tint
    return Image.fromarray(out.astype(np.uint8))

st.set_page_config(page_title="Disaster Risk Monitoring", layout="wide")
st.title("Disaster Risk Monitoring")
st.caption("Upload a satellite tile to estimate flooded areas.")

threshold = st.sidebar.slider(
    "Flood threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.30,  # keep in sync with the backend default
    step=0.05,
    help="Lower finds more flood but raises false alarms; higher is stricter.",
)
opacity = st.sidebar.slider("Overlay opacity", 0.0, 1.0, 0.6, 0.1)
uploaded = st.file_uploader("Satellite tile (512×512 PNG)", type=["png"])


@st.cache_data(show_spinner=False)
def cached_predict(filename: str, data: bytes, content_type: str, threshold: float) -> dict:
    return predict(filename, data, content_type, threshold)


if uploaded is not None:
    data = uploaded.getvalue()
    original = Image.open(io.BytesIO(data))

    with st.spinner("Analyzing..."):
        try:
            result = cached_predict(uploaded.name, data, uploaded.type, threshold)
        except httpx.ConnectError:
            st.error("Cannot reach the backend. Is it running?")
            st.stop()
        except httpx.HTTPStatusError as exc:
            st.error(exc.response.json().get("detail", "Request failed"))
            st.stop()

    mask = Image.open(io.BytesIO(base64.b64decode(result["mask_png_base64"])))

    left, middle, right = st.columns(3)
    with left:
        st.subheader("Original")
        st.image(original)
    with middle:
        st.subheader("Flood mask")
        st.image(mask)
    with right:
        st.subheader("Overlay")
        st.image(make_overlay(original, mask, opacity))

    st.metric("Flooded area", f"{result['flooded_fraction']:.1%}")