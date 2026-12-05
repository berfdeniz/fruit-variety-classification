"""Integrity checks for the downloaded raw data (run after `python -m fruitcls.download`)."""

import re

import pytest
from PIL import Image

from fruitcls.config import load_dataset_config

CFG = load_dataset_config()
FILENAME_RE = re.compile(r"(?:r\d?_)?\d+_100\.jpg")

pytestmark = pytest.mark.skipif(
    not CFG.local_dir.is_dir(),
    reason=f"raw data missing at {CFG.local_dir}; run `python -m fruitcls.download` first",
)

SPLITS = {"train": CFG.train_dir, "test": CFG.test_dir}


def test_config_has_20_unique_classes():
    assert len(CFG.class_names) == 20
    assert len(set(CFG.class_names)) == 20


@pytest.mark.parametrize("split", SPLITS)
def test_only_selected_classes_present(split):
    present = sorted(p.name for p in SPLITS[split].iterdir() if p.is_dir())
    assert present == sorted(CFG.class_names)


@pytest.mark.parametrize("split", SPLITS)
def test_class_counts_match_config(split):
    for c in CFG.classes:
        n = len(list((SPLITS[split] / c.name).glob("*.jpg")))
        assert n == getattr(c, split), f"{split}/{c.name}: {n} != {getattr(c, split)}"


def test_totals():
    assert sum(c.train for c in CFG.classes) == 10590
    assert sum(c.test for c in CFG.classes) == 3552


@pytest.mark.parametrize("split", SPLITS)
def test_filenames_follow_documented_format(split):
    bad = [p for c in CFG.class_names for p in (SPLITS[split] / c).iterdir()
           if not FILENAME_RE.fullmatch(p.name)]
    assert not bad, f"unexpected files: {bad[:5]}"


def test_no_filename_shared_between_train_and_test():
    for c in CFG.class_names:
        train = {p.name for p in (CFG.train_dir / c).glob("*.jpg")}
        test = {p.name for p in (CFG.test_dir / c).glob("*.jpg")}
        assert not train & test, f"{c}: {sorted(train & test)[:5]}"


@pytest.mark.parametrize("split", SPLITS)
def test_all_images_decode_as_100x100_rgb(split):
    bad = []
    for c in CFG.class_names:
        for p in (SPLITS[split] / c).glob("*.jpg"):
            try:
                with Image.open(p) as im:
                    im.load()
                    if im.size != tuple(CFG.image_size) or im.mode != "RGB":
                        bad.append(f"{p.name}: {im.size} {im.mode}")
            except OSError as e:
                bad.append(f"{p.name}: {e}")
    assert not bad, f"{len(bad)} bad images, e.g. {bad[:5]}"
