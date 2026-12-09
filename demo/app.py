import time
import warnings
from pathlib import Path

import streamlit as st

from fruitcls.config import PROJECT_ROOT
from fruitcls.predict import load_run, predict, read_image, top_k
from fruitcls.weights import CHECKPOINT_FILE, RUNS_DIR, final_runs

SAMPLES_DIR = PROJECT_ROOT / "demo" / "samples"
DEFAULT_RUN = "e1sel_baseline_rgb_ce_s0"
CONDITIONS = {
    "Original": None,
    "Grayscale": {"data": {"color": "gray"}},
    "32 px": {"data": {"resolution": 32}},
    "Colour shift": {"data": {"color_shift": "e4"}},
}
TOP = 5


def available_runs():
    return [run for run in final_runs() if (RUNS_DIR / run / CHECKPOINT_FILE).is_file()]


def class_label(name):
    return Path(name).name.split("__")[0].replace("_", " ")


@st.cache_resource(show_spinner="Loading model…")
def get_run(run, condition):
    return load_run(RUNS_DIR / run, CONDITIONS[condition])


st.set_page_config(page_title="Fruit classifier demo", layout="wide")
st.title("Fruit Variety Classification · live demo")
st.caption("A saved CNN checkpoint classifies the image into one of 20 Fruits-360 classes. "
           "Every change in the sidebar runs a new prediction.")

runs = available_runs()
if not runs:
    st.error(f"No model checkpoint found in {RUNS_DIR}. Download one with: "
             f"python -m fruitcls.weights download --run {DEFAULT_RUN}")
    st.stop()

with st.sidebar:
    st.header("Model")
    run = st.selectbox("Checkpoint", runs, index=runs.index(DEFAULT_RUN) if DEFAULT_RUN in runs else 0)
    condition = st.radio("Input condition", list(CONDITIONS),
                         help="Applies an experimental condition to the image before the prediction.")
    st.header("Image")
    source = st.radio("Source", ["Sample image", "Upload"], horizontal=True)
    if source == "Sample image":
        samples = sorted(SAMPLES_DIR.glob("*.jpg"))
        chosen = st.selectbox("Sample (unmodified test image)", samples, format_func=class_label)
        name, handle = chosen.name, chosen
    else:
        upload = st.file_uploader("JPG or PNG image", type=["jpg", "jpeg", "png"])
        name, handle = (upload.name, upload) if upload else (None, None)

if handle is None:
    st.info("Upload an image in the sidebar.")
    st.stop()

loaded = get_run(run, condition)
with warnings.catch_warnings(record=True) as resized:
    warnings.simplefilter("always")
    image = read_image(handle)
start = time.perf_counter()
probabilities = predict(loaded, [image])
elapsed_ms = (time.perf_counter() - start) * 1000
ranking = top_k(probabilities, loaded.class_names, TOP)[0]
truth = class_label(name) if class_label(name) in loaded.class_names else None
shown = loaded.display(image).permute(1, 2, 0).numpy()

left, right = st.columns([1, 1.5], gap="large")
with left:
    st.image(shown, caption=f"{name} · input as the model sees it ({condition.lower()})", width=320, clamp=True)
    if resized:
        st.caption("The image was resized to 100×100 pixels, the size the models were trained on.")
with right:
    label, confidence = ranking[0]
    if truth is None:
        st.subheader(f"Prediction: {label}")
    elif label == truth:
        st.success(f"Prediction: {label} · correct")
    else:
        st.error(f"Prediction: {label} · true class: {truth}")
    st.metric("Confidence", f"{confidence:.1%}")
    st.markdown(f"**Top {TOP} classes**")
    for class_name, probability in ranking:
        st.progress(probability, text=f"{class_name} · {probability:.1%}")
    st.caption(f"Inference {elapsed_ms:.1f} ms on the CPU · checkpoint {run}")

st.divider()
st.caption("The models were trained on Fruits-360: one fruit per class, filmed on a white background. "
           "Predictions for photographs of other fruits or scenes are not supported by our results.")
