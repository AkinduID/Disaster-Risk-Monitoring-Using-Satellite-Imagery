import base64
import io
import time
from datetime import date

import httpx
import numpy as np
import streamlit as st
from PIL import Image

from api_client import create_job, get_job, get_job_file, list_acquisitions, predict

st.set_page_config(page_title="FloodNex", layout="wide")
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    [data-testid="stMetric"] {
        padding: 0.75rem 0.9rem;
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 0.75rem;
        background: rgba(128, 128, 128, 0.05);
    }
    [data-testid="stMetricValue"] { font-size: 1.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
details_column, map_column = st.columns([1, 1.4], gap="large")
with details_column:
    st.title("FloodNex")
    st.caption("Deep Learning powered flood segmentation of Sentinel-1 radar imagery.")
    main_status = st.empty()
    details_area = st.empty()
with map_column:
    map_area = st.empty()

threshold = st.sidebar.slider(
    "Flood threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.30,  # keep in sync with the backend default
    step=0.05,
    help="Lower finds more water but raises false alarms; higher is stricter.",
)

def api_error(exc: Exception) -> str:
    if isinstance(exc, httpx.ConnectError):
        return "Cannot reach the backend. Is it running?"
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            detail = exc.response.json().get("detail", "Request failed")
        except ValueError:
            return "Request failed"
        if isinstance(detail, list):  # validation errors arrive as a list of dicts
            detail = "; ".join(str(item.get("msg", item)) for item in detail)
        return str(detail)
    return str(exc)


@st.cache_data(show_spinner=False)
def fetch_file(job_id: str, name: str) -> bytes:
    return get_job_file(job_id, name)


def show_job(job_id: str, details_area, map_area) -> None:
    job = get_job(job_id)
    if job["status"] == "failed":
        with details_area.container():
            st.error(f"The analysis failed: {job['error']}")
        with map_area.container(border=True):
            st.caption("No map is available for this analysis.")
        return
    if job["status"] != "done":
        with details_area.container():
            st.info(f"Job {job['status']}...")
        with map_area.container(border=True):
            st.caption("The map will appear here when the analysis is complete.")
        return

    result = job["result"]
    with map_area.container(border=False):
        st.image(
            fetch_file(job_id, "preview.png"),
            width=620,
            caption="Water detected over the radar image",
        )
    with details_area.container():
        st.metric("Detected water area", f"{result['flooded_area_km2']:.2f} km²")
        st.metric("Share of valid pixels", f"{result['flooded_fraction']:.1%}")
        st.metric("Valid data", f"{result['valid_fraction']:.1%}")
        st.caption(
            f"{result['width']}x{result['height']} px, {result['crs']}. "
            f"Download {result['download_s']:.0f} s, inference {result['inference_s']:.0f} s."
        )
        st.download_button(
            "Download georeferenced mask (GeoTIFF)",
            fetch_file(job_id, "mask.tif"),
            file_name=f"water_mask_{job_id[:8]}.tif",
            mime="image/tiff",
        )


def run_and_wait(payload: dict, status_area) -> None:
    placeholder = status_area.empty()
    try:
        job = create_job(payload)
    except (httpx.HTTPError, ValueError) as exc:
        placeholder.error(api_error(exc))
        return
    st.session_state["job_id"] = job["id"]

    deadline = time.time() + 15 * 60
    while time.time() < deadline:
        try:
            status = get_job(job["id"])["status"]
        except httpx.HTTPError as exc:
            placeholder.error(api_error(exc))
            return
        if status in ("done", "failed"):
            placeholder.empty()
            return
        placeholder.info(f"Status: {status}. This usually takes under a minute for small areas.")
        time.sleep(2)
    placeholder.warning("Still running. Reload the page later and the result will appear here.")


def make_overlay(original: Image.Image, mask: Image.Image, opacity: float = 0.6) -> Image.Image:
    base = np.asarray(original.convert("RGB"), dtype=np.float32)
    flood = np.asarray(mask.convert("L")) > 127
    out = base.copy()
    out[flood] = (1 - opacity) * base[flood] + opacity * np.array([0, 255, 0], dtype=np.float32)
    return Image.fromarray(out.astype(np.uint8))


@st.cache_data(show_spinner=False)
def cached_predict(filename: str, data: bytes, content_type: str, threshold: float) -> dict:
    return predict(filename, data, content_type, threshold)


def activate_area_view() -> None:
    st.session_state["active_view"] = "area"


def activate_tile_view() -> None:
    st.session_state["active_view"] = "tile"


with st.sidebar.expander("Analyze an area", expanded=True):
    st.caption("Choose a region and date range to find imagery.")
    bbox_left, bbox_right = st.columns(2)
    west = bbox_left.number_input("West", value=-64.75, format="%.4f", help="Western longitude")
    south = bbox_left.number_input("South", value=-12.23, format="%.4f", help="Southern latitude")
    east = bbox_right.number_input("East", value=-64.65, format="%.4f", help="Eastern longitude")
    north = bbox_right.number_input("North", value=-12.13, format="%.4f", help="Northern latitude")
    date_left, date_right = st.columns(2)
    start = date_left.date_input("From", value=date(2018, 2, 1))
    end = date_right.date_input("To", value=date(2018, 3, 1))

    if st.button("Find images"):
        activate_area_view()
        try:
            st.session_state["acquisitions"] = list_acquisitions(
                west, south, east, north, start.isoformat(), end.isoformat()
            )
        except (httpx.HTTPError, ValueError) as exc:
            st.session_state["acquisitions"] = None
            st.error(api_error(exc))

    acquisitions = st.session_state.get("acquisitions")
    if acquisitions is not None and not acquisitions:
        st.warning("No images found. Try a wider date range.")
    if acquisitions:
        choice = st.selectbox(
            "Image (UTC time)",
            acquisitions,
            on_change=activate_area_view,
        )
        if st.button("Analyze", type="primary"):
            activate_area_view()
            run_and_wait(
                {
                    "west": west, "south": south, "east": east, "north": north,
                    "acquisition": choice, "threshold": threshold,
                },
                main_status,
            )

with st.sidebar.expander("Upload a tile"):
    uploaded = st.file_uploader(
        "Satellite tile (512×512 PNG)",
        type=["png"],
        key="tile_upload",
        on_change=activate_tile_view,
    )

if st.session_state.get("active_view", "area") == "tile":
    if uploaded is not None:
        data = uploaded.getvalue()
        original = Image.open(io.BytesIO(data))
        with details_area.container():
            with st.spinner("Analyzing tile..."):
                try:
                    result = cached_predict(uploaded.name, data, uploaded.type, threshold)
                except httpx.ConnectError:
                    st.error("Cannot reach the backend. Is it running?")
                    st.stop()
                except httpx.HTTPStatusError as exc:
                    st.error(exc.response.json().get("detail", "Request failed"))
                    st.stop()
            st.metric("Detected water", f"{result['flooded_fraction']:.1%}")

        mask = Image.open(io.BytesIO(base64.b64decode(result["mask_png_base64"])))
        with map_area.container(border=True):
            overlay_tab, original_tab, mask_tab = st.tabs(["Overlay", "Original", "Water mask"])
            with overlay_tab:
                st.image(make_overlay(original, mask), width=520)
            with original_tab:
                st.image(original, width=520)
            with mask_tab:
                st.image(mask, width=520)
    else:
        with details_area.container():
            st.info("Upload a 512×512 PNG from the sidebar to see its flood analysis.")
        with map_area.container(border=True):
            st.caption("The tile preview and flood mask will appear here.")
else:
    if st.session_state.get("job_id"):
        try:
            show_job(st.session_state["job_id"], details_area, map_area)
        except (httpx.HTTPError, ValueError) as exc:
            with details_area.container():
                st.error(api_error(exc))
    else:
        with details_area.container():
            st.info("Set an area and choose an acquisition in the sidebar to see its flood analysis.")
        with map_area.container(border=True):
            st.caption("The georeferenced flood map will appear here.")