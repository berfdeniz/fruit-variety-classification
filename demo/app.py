import csv
import random
import time
import warnings
from pathlib import Path

import streamlit as st

from fruitcls.config import PROJECT_ROOT, load_dataset_config
from fruitcls.predict import load_run, predict, read_image, top_k
from fruitcls.weights import CHECKPOINT_FILE, RUNS_DIR, final_runs

SAMPLES_DIR = PROJECT_ROOT / "demo" / "samples"
SPLIT_CSV = PROJECT_ROOT / "splits" / "split.csv"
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


@st.cache_data
def test_images(data_root):
    images = {}
    with SPLIT_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "test":
                images.setdefault(row["cls"], []).append((row["video"], int(row["idx"]), row["path"]))
    root = Path(data_root)
    if not all((root / path).is_file() for rows in images.values() for *_, path in rows):
        return {}
    return {name: sorted(rows) for name, rows in images.items()}


def pick_random_test_image(images):
    name = random.choice(sorted(images))
    st.session_state.test_class = name
    st.session_state.test_position = random.randint(1, len(images[name]))


st.set_page_config(page_title="Fruit classifier demo", layout="wide")
st.title("Fruit Variety Classification · live demo")
st.caption("A saved CNN checkpoint classifies the image into one of 20 Fruits-360 classes. "
           "Every change in the sidebar runs a new prediction.")

runs = available_runs()
if not runs:
    st.error(f"No model checkpoint found in {RUNS_DIR}. Download one with: "
             f"python -m fruitcls.weights download --run {DEFAULT_RUN}")
    st.stop()

data_root = load_dataset_config().local_dir
tests = test_images(str(data_root))

with st.sidebar:
    st.header("Model")
    run = st.selectbox("Checkpoint", runs, index=runs.index(DEFAULT_RUN) if DEFAULT_RUN in runs else 0)
    condition = st.radio("Input condition", list(CONDITIONS),
                         help="Applies an experimental condition to the image before the prediction.")
    st.header("Image")
    sources = ["Sample image", "Test set", "Upload"] if tests else ["Sample image", "Upload"]
    source = st.radio("Source", sources, horizontal=True)
    truth = None
    if source == "Sample image":
        samples = sorted(SAMPLES_DIR.glob("*.jpg"))
        chosen = st.selectbox("Sample (unmodified test image)", samples, format_func=class_label)
        name, handle, truth = chosen.name, chosen, class_label(chosen.name)
        if not tests:
            st.caption("Download the dataset (python -m fruitcls.download) to browse all 3,552 official test images.")
    elif source == "Test set":
        classes = sorted(tests)
        st.session_state.setdefault("test_class", classes[0])
        st.session_state.setdefault("test_position", 1)
        st.button("Random test image", on_click=pick_random_test_image, args=(tests,), width="stretch")
        truth = st.selectbox("Class", classes, key="test_class",
                             on_change=lambda: st.session_state.update(test_position=1))
        rows = tests[truth]
        position = st.slider(f"Image (1–{len(rows)})", 1, len(rows), key="test_position")
        video, frame, path = rows[position - 1]
        name, handle = path, data_root / path
        st.caption(f"Official test image: video {video}, frame {frame}")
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
truth = truth if truth in loaded.class_names else None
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
