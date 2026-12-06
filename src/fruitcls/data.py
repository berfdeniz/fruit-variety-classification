import csv

from PIL import Image
from torch.utils.data import Dataset

from fruitcls.config import PROJECT_ROOT, load_dataset_config
from fruitcls.transforms import FruitTransform, IMAGENET_MEAN, IMAGENET_STD, train_statistics

SPLIT_CSV = PROJECT_ROOT / "splits" / "split.csv"
DATA_SPLITS = ("train", "val", "test")
STATS_CONDITION_KEYS = ("color", "resolution", "input_size")


def stats_condition(data_cfg, transform):
    own = dict(color=transform.color, resolution=transform.resolution, input_size=transform.input_size)
    requested = data_cfg.get("stats_condition") or {}
    unknown = set(requested) - set(STATS_CONDITION_KEYS)
    if unknown:
        raise ValueError(f"Unknown stats_condition keys: {sorted(unknown)}")
    condition = dict(own, **requested)
    FruitTransform("val", dict(condition), stats=None)
    return condition


class FruitDataset(Dataset):
    def __init__(self, split: str, transform):
        self.root = load_dataset_config().local_dir
        self.transform = transform
        with SPLIT_CSV.open(newline="", encoding="utf-8") as manifest:
            self.samples = [
                (row["path"], int(row["label"]))
                for row in csv.DictReader(manifest)
                if row["split"] == split
            ]
        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(self.root / path) as source:
            image = source.convert("RGB")
        return self.transform(image), label


def build_dataset(split: str, data_cfg: dict) -> FruitDataset:
    if split not in DATA_SPLITS:
        raise ValueError(f"Unknown dataset split: {split!r}; expected one of {DATA_SPLITS}")
    transform = FruitTransform(split, data_cfg, stats=None)
    normalization = data_cfg.get("normalization")
    if normalization == "train_stats":
        training = FruitDataset("train", transform)
        condition = stats_condition(data_cfg, transform)
        stats = train_statistics(training, condition["color"], condition["resolution"], condition["input_size"],
                                 SPLIT_CSV)
    elif normalization == "imagenet":
        stats = IMAGENET_MEAN, IMAGENET_STD
    elif normalization is None:
        return FruitDataset(split, transform)
    else:
        raise ValueError(f"Unknown normalization: {normalization!r}")
    return FruitDataset(split, FruitTransform(split, data_cfg, stats))
