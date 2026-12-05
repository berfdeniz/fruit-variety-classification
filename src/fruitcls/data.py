import csv

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

from fruitcls.config import PROJECT_ROOT, load_dataset_config

SPLIT_CSV = PROJECT_ROOT / "splits" / "split.csv"
DATA_SPLITS = ("train", "val", "test")


class FruitDataset(Dataset):
    def __init__(self, split: str, input_size: int):
        if split not in DATA_SPLITS:
            raise ValueError(f"Unknown dataset split: {split!r}; expected one of {DATA_SPLITS}")

        self.root = load_dataset_config().local_dir
        self.input_size = (input_size, input_size)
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
        if image.size != self.input_size:
            image = image.resize(self.input_size, Image.Resampling.BILINEAR)
        return F.to_tensor(image), label


def build_dataset(split: str, data_cfg: dict) -> FruitDataset:
    return FruitDataset(split, data_cfg.get("input_size", 100))
