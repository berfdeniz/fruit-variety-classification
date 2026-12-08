import csv
import json
import shutil

import pytest
import torch
import torchvision.models._api as weights_api
import yaml
from PIL import Image
from torchvision import transforms

from fruitcls.config import PROJECT_ROOT, load_dataset_config
from fruitcls.evaluate import checkpoint_model_cfg
from fruitcls.predict import load_run, main, predict, read_image, top_k
from fruitcls.train import build_model, parse_overrides
from fruitcls.weights import CHECKPOINT_FILE, NORMALIZATION_FILE, RUNS_DIR, read_manifest, verify

SAMPLES = PROJECT_ROOT / "demo" / "samples"
SPLIT_CSV = PROJECT_ROOT / "splits" / "split.csv"
DATA_ROOT = load_dataset_config().local_dir


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    def refuse(url, *args, **kwargs):
        raise AssertionError(f"Tests must not download weights: {url}")

    monkeypatch.setattr(weights_api, "load_state_dict_from_url", refuse)


def make_run(tmp_path, source="e1sel_baseline_rgb_ce_s0", name="toy_run"):
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True)
    cfg = yaml.safe_load((RUNS_DIR / source / "config.yaml").read_text())
    cfg["name"] = name
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    torch.manual_seed(0)
    model = build_model(checkpoint_model_cfg(cfg)).eval()
    torch.save(dict(model_state=model.state_dict(), epoch=1), run_dir / CHECKPOINT_FILE)
    shutil.copy(RUNS_DIR / source / NORMALIZATION_FILE, run_dir)
    n_params = sum(p.numel() for p in model.parameters())
    (run_dir / "metrics.json").write_text(json.dumps(dict(n_params=n_params)))
    return run_dir, model


def sample_images(count=3):
    return [read_image(path) for path in sorted(SAMPLES.glob("*.jpg"))[:count]]


def normalize_op(transform):
    return next(op for op in transform.pipeline.transforms if isinstance(op, transforms.Normalize))


def test_loaded_model_reproduces_the_saved_weights(tmp_path):
    run_dir, model = make_run(tmp_path)
    loaded = load_run(run_dir)
    images = sample_images()
    probabilities = predict(loaded, images)
    assert probabilities.shape == (3, 20)
    assert torch.allclose(probabilities.sum(1), torch.ones(3), atol=1e-6)
    with torch.no_grad():
        expected = torch.softmax(model(torch.stack([loaded.transform(i) for i in images])), dim=1)
    assert torch.allclose(probabilities, expected, atol=1e-6)


def test_normalization_comes_from_the_run_file(tmp_path):
    run_dir, _ = make_run(tmp_path)
    record = json.loads((run_dir / NORMALIZATION_FILE).read_text())
    op = normalize_op(load_run(run_dir).transform)
    assert (list(op.mean), list(op.std)) == (record["mean"], record["std"])
    assert not any(isinstance(op, transforms.Normalize) for op in load_run(run_dir).display.pipeline.transforms)


def test_condition_overrides_change_the_input_but_not_the_statistics(tmp_path):
    run_dir, _ = make_run(tmp_path)
    plain, gray = load_run(run_dir), load_run(run_dir, parse_overrides(["data.color=gray"]))
    shown = gray.display(sample_images(1)[0])
    assert torch.equal(shown[0], shown[1]) and torch.equal(shown[1], shown[2])
    assert normalize_op(gray.transform).mean == normalize_op(plain.transform).mean
    for bad in (["train.lr=0.1"], ["data.input_size=32"], ["data.normalization=imagenet"], ["seed=1"]):
        with pytest.raises(ValueError, match="Only data.color"):
            load_run(run_dir, parse_overrides(bad))


def test_other_image_sizes_are_resized_with_a_warning(tmp_path):
    path = tmp_path / "large.png"
    Image.new("RGB", (300, 200), "white").save(path)
    with pytest.warns(UserWarning, match="resized to 100x100"):
        assert read_image(path).size == (100, 100)


def test_missing_checkpoint_points_to_the_download_command(tmp_path):
    run_dir, _ = make_run(tmp_path)
    (run_dir / CHECKPOINT_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="fruitcls.weights download --run toy_run"):
        load_run(run_dir)


def test_pretrained_run_loads_without_imagenet_download(tmp_path):
    run_dir, _ = make_run(tmp_path, source="e2_efficientnet_b0_rgb_ce_s0")
    loaded = load_run(run_dir)
    assert loaded.transform(sample_images(1)[0]).shape == (3, 224, 224)
    assert predict(loaded, sample_images(2)).shape == (2, 20)


def test_top_k_is_sorted_by_probability():
    probabilities = torch.tensor([[0.1, 0.6, 0.3]])
    assert top_k(probabilities, ["a", "b", "c"], 2) == [[("b", pytest.approx(0.6)), ("c", pytest.approx(0.3))]]
    assert len(top_k(probabilities, ["a", "b", "c"], 10)[0]) == 3


def test_cli_prints_rankings_and_saves_a_figure(tmp_path, capsys):
    run_dir, _ = make_run(tmp_path)
    figure = tmp_path / "prediction.png"
    images = [str(p) for p in sorted(SAMPLES.glob("*.jpg"))[:2]]
    assert main(["--run", str(run_dir), "--image", *images, "--top", "3", "--save", str(figure)]) == 0
    output = capsys.readouterr().out
    assert output.count("  1. ") == 2 and output.count("  3. ") == 2
    assert figure.stat().st_size > 0


def test_demo_samples_are_the_first_test_image_of_every_class():
    first = {}
    with SPLIT_CSV.open(newline="", encoding="utf-8") as manifest:
        for row in csv.DictReader(manifest):
            if row["split"] == "test":
                first.setdefault(row["cls"], row["path"])
    samples = sorted(SAMPLES.glob("*.jpg"))
    assert len(samples) == len(first) == 20
    for path in samples:
        cls_part, file_name = path.name.split("__")
        source = first[cls_part.replace("_", " ")]
        assert source.endswith(f"/{file_name}")
        if (DATA_ROOT / source).is_file():
            assert path.read_bytes() == (DATA_ROOT / source).read_bytes()


@pytest.mark.parametrize("run, folder, overrides", [
    ("e1sel_baseline_rgb_ce_s0", "val", []),
    ("e1sel_baseline_rgb_ce_s0", "val_gray", ["data.color=gray"]),
    ("e1sel_baseline_rgb_ce_s0", "val_colorshift", ["data.color_shift=e4"]),
    ("e2_efficientnet_b0_gray_ce_s0", "val", []),
])
def test_demo_reproduces_saved_validation_predictions(run, folder, overrides):
    if verify()[run] != "ok" or not DATA_ROOT.is_dir():
        pytest.skip("needs the dataset and the downloaded checkpoint")
    with SPLIT_CSV.open(newline="", encoding="utf-8") as manifest:
        paths = [row["path"] for row in csv.DictReader(manifest) if row["split"] == "val"]
    with (RUNS_DIR / run / "eval" / folder / "predictions.csv").open(newline="") as saved:
        preds = [int(row["pred"]) for row in csv.DictReader(saved)]
    assert len(paths) == len(preds)
    picked = range(0, len(paths), 16)
    loaded = load_run(RUNS_DIR / run, parse_overrides(overrides))
    probabilities = predict(loaded, [read_image(DATA_ROOT / paths[i]) for i in picked])
    assert probabilities.argmax(1).tolist() == [preds[i] for i in picked]
    assert run in read_manifest()
