"""Project paths and the class configuration loader."""

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASSES_CONFIG = PROJECT_ROOT / "configs" / "classes.yaml"


@dataclass(frozen=True)
class FruitClass:
    name: str
    family: str
    train: int
    test: int


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    repo_url: str
    branch: str
    local_dir: Path
    train_dir: Path
    test_dir: Path
    image_size: tuple[int, int]
    classes: tuple[FruitClass, ...]

    @property
    def class_names(self) -> list[str]:
        return [c.name for c in self.classes]


def load_dataset_config(path: Path = CLASSES_CONFIG) -> DatasetConfig:
    raw = yaml.safe_load(path.read_text())
    ds = raw["dataset"]
    classes = tuple(FruitClass(**c) for c in raw["classes"])
    names = [c.name for c in classes]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate class names in {path}")
    local_dir = PROJECT_ROOT / ds["local_dir"]
    return DatasetConfig(
        name=ds["name"],
        repo_url=ds["repo_url"],
        branch=ds["branch"],
        local_dir=local_dir,
        train_dir=local_dir / ds["train_dir"],
        test_dir=local_dir / ds["test_dir"],
        image_size=tuple(ds["image_size"]),
        classes=classes,
    )
