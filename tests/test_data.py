import csv

import pytest
import torch

from fruitcls.config import load_dataset_config
from fruitcls.data import SPLIT_CSV, build_dataset
from fruitcls.train import build_dataset as build_training_dataset

CFG = load_dataset_config()


@pytest.fixture(scope="module")
def manifest_rows():
    with SPLIT_CSV.open(newline="", encoding="utf-8") as manifest:
        return list(csv.DictReader(manifest))


@pytest.mark.parametrize(("split", "count"), [("train", 7609), ("val", 1599), ("test", 3552)])
def test_dataset_matches_split_and_class_order(split, count, manifest_rows):
    dataset = build_dataset(split, {})
    class_labels = {name: label for label, name in enumerate(CFG.class_names)}
    expected = [(row["path"], class_labels[row["cls"]]) for row in manifest_rows if row["split"] == split]
    unused_paths = {row["path"] for row in manifest_rows if row["split"] == "unused"}

    assert len(dataset) == count
    assert dataset.samples == expected
    assert dataset.targets == [label for _, label in expected]
    assert unused_paths.isdisjoint(path for path, _ in dataset.samples)


@pytest.mark.parametrize("split", ["unused", "invalid"])
def test_dataset_rejects_unsupported_splits(split):
    with pytest.raises(ValueError, match="Unknown dataset split"):
        build_dataset(split, {})


@pytest.mark.skipif(not CFG.local_dir.is_dir(), reason="Raw data is not downloaded")
@pytest.mark.parametrize("input_size", [100, 224])
def test_default_builder_returns_rgb_tensor_and_integer_label(input_size):
    config = {"data": {"builder": "fruitcls.data:build_dataset", "input_size": input_size}}
    dataset = build_training_dataset(config, "train")

    image, label = dataset[0]

    assert image.shape == (3, input_size, input_size)
    assert image.dtype == torch.float32
    assert image.min() >= 0 and image.max() <= 1
    assert isinstance(label, int)
    assert label == dataset.targets[0]
