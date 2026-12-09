import pytest
from streamlit.testing.v1 import AppTest

from fruitcls.config import PROJECT_ROOT
from fruitcls.weights import CHECKPOINT_FILE, RUNS_DIR

APP = str(PROJECT_ROOT / "demo" / "app.py")
needs_checkpoint = pytest.mark.skipif(not (RUNS_DIR / "e1sel_baseline_rgb_ce_s0" / CHECKPOINT_FILE).is_file(),
                                      reason="checkpoint e1sel_baseline_rgb_ce_s0 not downloaded")


def start():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    return app


def sample(app, name):
    names = [path.name for path in sorted((PROJECT_ROOT / "demo" / "samples").glob("*.jpg"))]
    return app.sidebar.selectbox[1].select_index(names.index(name))


@needs_checkpoint
def test_default_sample_is_predicted_correctly():
    app = start()
    assert app.sidebar.selectbox[0].value == "e1sel_baseline_rgb_ce_s0"
    assert app.success[0].value == "Prediction: Apple Golden 1 · correct"
    assert len(app.get("progress")) == 5


@needs_checkpoint
def test_grayscale_input_reproduces_the_e2b_failure():
    app = start()
    sample(app, "Peach_1__3_100.jpg")
    app.sidebar.radio[0].set_value("Grayscale").run()
    assert not app.exception
    assert app.error[0].value == "Prediction: Grape Blue 1 · true class: Peach 1"
    assert app.metric[0].value == "89.0%"


@needs_checkpoint
def test_upload_mode_waits_for_an_image():
    app = start()
    app.sidebar.radio[1].set_value("Upload").run()
    assert not app.exception
    assert app.info[0].value == "Upload an image in the sidebar."


def test_missing_checkpoints_show_the_download_command(monkeypatch, tmp_path):
    monkeypatch.setattr("fruitcls.weights.RUNS_DIR", tmp_path)
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert "python -m fruitcls.weights download --run e1sel_baseline_rgb_ce_s0" in app.error[0].value
