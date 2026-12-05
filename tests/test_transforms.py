import json
import random
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from fruitcls import data
from fruitcls.transforms import FruitTransform, IMAGENET_MEAN, IMAGENET_STD


@pytest.fixture
def dataset_files(tmp_path, monkeypatch):
    root = tmp_path / "raw" / "fruits"
    root.mkdir(parents=True)
    manifest = tmp_path / "split.csv"
    manifest.write_text(
        "path,cls,label,split\n"
        "black.png,Apple,0,train\n"
        "white.png,Apple,0,train\n"
        "color.png,Apple,0,val\n"
        "color.png,Apple,0,test\n"
        "absent.png,Apple,0,unused\n"
    )
    for name, color in [("black", (0, 0, 0)), ("white", (255, 255, 255)), ("color", (230, 80, 20))]:
        Image.new("RGB", (100, 100), color).save(root / f"{name}.png")
    monkeypatch.setattr(data, "SPLIT_CSV", manifest)
    monkeypatch.setattr(data, "load_dataset_config", lambda: SimpleNamespace(local_dir=root))
    return tmp_path / "normalization"


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("resolution", [100, 64, 32])
def test_eval_transforms_are_deterministic_and_gray_channels_match(dataset_files, split, resolution):
    dataset = data.build_dataset(split, {
        "color": "gray", "resolution": resolution, "input_size": 224,
        "normalization": "train_stats", "augment": True, "color_jitter": True,
    })

    image, _ = dataset[0]

    assert image.shape == (3, 224, 224)
    assert torch.equal(image, dataset[0][0])
    assert torch.equal(image[0], image[1])
    assert torch.equal(image[1], image[2])


def test_statistics_use_train_only_and_are_reused(dataset_files):
    cfg = {"normalization": "train_stats"}
    train = data.build_dataset("train", cfg)
    assert torch.allclose(train[0][0], torch.full((3, 100, 100), -1.0))
    cache_file, = dataset_files.glob("*.json")
    stats = json.loads(cache_file.read_text())
    assert stats["images"] == 2
    assert stats["mean"] == [0.5] * 3
    assert stats["std"] == [0.5] * 3

    for path, _ in train.samples:
        (train.root / path).unlink()
    assert data.build_dataset("test", cfg)[0][0].shape == (3, 100, 100)


def test_imagenet_normalization(dataset_files):
    dataset = data.build_dataset("val", {"normalization": "imagenet", "input_size": 224})
    expected = (torch.tensor([230, 80, 20]) / 255 - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)

    assert torch.allclose(dataset[0][0][:, 0, 0], expected)


def test_train_augmentation_changes_rgb_image():
    image = Image.new("RGB", (100, 100), (230, 80, 20))
    options = {"augment": True, "color_jitter": True}
    train = FruitTransform("train", options, None)
    val = FruitTransform("val", options, None)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        assert not torch.equal(train(image), val(image))


@pytest.mark.parametrize("split", ["val", "test"])
def test_e4_shift_changes_rgb_without_using_global_random_state(split):
    image = Image.new("RGB", (100, 100), (230, 80, 20))
    clean = FruitTransform(split, {}, None)
    shifted = FruitTransform(split, {"color_shift": "e4"}, None)

    state = random.getstate()
    first = shifted(image)
    assert random.getstate() == state
    assert not torch.equal(clean(image), first)
    assert torch.equal(first, shifted(image))
    assert first.shape == (3, 100, 100)


def test_e4_shift_is_ignored_during_training():
    image = Image.new("RGB", (100, 100), (230, 80, 20))
    clean = FruitTransform("train", {}, None)
    shifted = FruitTransform("train", {"color_shift": "e4"}, None)

    assert torch.equal(clean(image), shifted(image))


def test_unknown_color_shift_raises():
    with pytest.raises(ValueError, match="Unknown color shift"):
        FruitTransform("test", {"color_shift": "unknown"}, None)
