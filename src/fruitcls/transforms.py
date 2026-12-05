import hashlib
import json
import random
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
E4_SHIFT_SEED = 42


def e4_color_shift(image):
    generator = random.Random(E4_SHIFT_SEED)
    brightness = generator.uniform(0.72, 0.85)
    saturation = generator.uniform(0.70, 0.85)
    hue = generator.uniform(0.10, 0.15)
    image = F.adjust_brightness(image, brightness)
    image = F.adjust_saturation(image, saturation)
    return F.adjust_hue(image, hue)


def spatial_transform(image, color, resolution, input_size):
    if color == "gray":
        image = image.convert("L").convert("RGB")
    if resolution != 100:
        image = image.resize((resolution, resolution), Image.Resampling.BOX)
    if image.size != (input_size, input_size):
        image = image.resize((input_size, input_size), Image.Resampling.BILINEAR)
    return image


def train_statistics(dataset, color, resolution, input_size, manifest):
    manifest_digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    cache_dir = dataset.root.parent.parent / "normalization"
    cache_path = cache_dir / f"{manifest_digest}-{color}-{resolution}-{input_size}.json"
    if cache_path.is_file():
        stats = json.loads(cache_path.read_text())
        return stats["mean"], stats["std"]

    pixel_sum = np.zeros(3, dtype=np.float64)
    pixel_square_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    for path, _ in dataset.samples:
        with Image.open(dataset.root / path) as source:
            image = spatial_transform(source.convert("RGB"), color, resolution, input_size)
        pixels = np.asarray(image, dtype=np.float64).reshape(-1, 3) / 255.0
        pixel_sum += pixels.sum(axis=0)
        pixel_square_sum += np.square(pixels).sum(axis=0)
        pixel_count += len(pixels)

    mean = pixel_sum / pixel_count
    variance = np.maximum(pixel_square_sum / pixel_count - np.square(mean), 0)
    std = np.sqrt(variance)
    std[std == 0] = 1.0
    stats = {
        "split": "train",
        "manifest_sha256": manifest_digest,
        "color": color,
        "resolution": resolution,
        "input_size": input_size,
        "images": len(dataset),
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=cache_dir, delete=False) as store:
        json.dump(stats, store, indent=2)
    Path(store.name).replace(cache_path)
    return stats["mean"], stats["std"]


class FruitTransform:
    def __init__(self, split, data_cfg, stats):
        self.color = data_cfg.get("color", "rgb")
        self.resolution = data_cfg.get("resolution", 100)
        self.input_size = data_cfg.get("input_size", 100)
        self.color_shift = data_cfg.get("color_shift", "none")
        if self.color not in ("rgb", "gray"):
            raise ValueError(f"Unknown color mode: {self.color!r}")
        if self.resolution not in (100, 64, 32):
            raise ValueError(f"Unsupported resolution: {self.resolution!r}")
        if type(self.input_size) is not int or self.input_size <= 0:
            raise ValueError("input_size must be a positive integer")

        if self.color_shift not in ("none", "e4"):
            raise ValueError(f"Unknown color shift: {self.color_shift!r}")

        operations = []
        if split in ("val", "test") and self.color_shift == "e4":
            operations.append(transforms.Lambda(e4_color_shift))
        if split == "train" and data_cfg.get("augment", False):
            operations.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10, interpolation=transforms.InterpolationMode.BILINEAR, fill=255),
            ])
        if split == "train" and data_cfg.get("color_jitter", False):
            operations.append(transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05))
        operations.append(transforms.ToTensor())
        if stats is not None:
            operations.append(transforms.Normalize(*stats))
        self.pipeline = transforms.Compose(operations)

    def __call__(self, image):
        return self.pipeline(spatial_transform(image, self.color, self.resolution, self.input_size))
