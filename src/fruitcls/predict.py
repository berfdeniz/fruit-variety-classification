import argparse
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from PIL import Image

from fruitcls.evaluate import checkpoint_model_cfg
from fruitcls.resolution_report import GRID, TEXT
from fruitcls.pretrained_report import BLUE, INK
from fruitcls.train import build_model, deep_merge, parse_overrides, select_device
from fruitcls.transforms import FruitTransform
from fruitcls.weights import CHECKPOINT_FILE, NORMALIZATION_FILE

IMAGE_SIZE = (100, 100)
DEMO_OVERRIDES = ("color", "resolution", "color_shift")


@dataclass
class LoadedRun:
    name: str
    cfg: dict
    model: torch.nn.Module
    transform: FruitTransform
    display: FruitTransform
    class_names: list


def check_overrides(overrides):
    unknown = [section for section, values in (overrides or {}).items()
               if section != "data" or not isinstance(values, dict)]
    unknown += [f"data.{key}" for key in (overrides or {}).get("data", {}) if key not in DEMO_OVERRIDES]
    if unknown:
        raise ValueError(f"Only data.color, data.resolution and data.color_shift can be changed, got {unknown}")


def load_run(run_dir, overrides=None):
    check_overrides(overrides)
    run_dir = Path(run_dir)
    checkpoint = run_dir / CHECKPOINT_FILE
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{checkpoint} not found; download it with: "
                                f"python -m fruitcls.weights download --run {run_dir.name}")
    cfg = deep_merge(yaml.safe_load((run_dir / "config.yaml").read_text()), overrides)
    normalization = json.loads((run_dir / NORMALIZATION_FILE).read_text())
    model = build_model(checkpoint_model_cfg(cfg))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state"])
    model.eval()
    stats = normalization["mean"], normalization["std"]
    return LoadedRun(cfg["name"], cfg, model, FruitTransform("val", cfg["data"], stats),
                     FruitTransform("val", cfg["data"], None), cfg["class_names"])


def read_image(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.size != IMAGE_SIZE:
        warnings.warn(f"{path}: {image.size[0]}x{image.size[1]} image resized to 100x100; the models were trained "
                      f"on 100x100 Fruits-360 frames of a single fruit on a white background", stacklevel=2)
        image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return image


def predict(loaded, images, device=torch.device("cpu")):
    batch = torch.stack([loaded.transform(image) for image in images]).to(device)
    with torch.inference_mode():
        logits = loaded.model.to(device)(batch).float()
    return torch.softmax(logits, dim=1).cpu()


def top_k(probabilities, class_names, k):
    k = min(k, len(class_names))
    return [[(class_names[i], float(p)) for p, i in zip(*row.topk(k))] for row in probabilities]


def plot_predictions(loaded, images, names, rankings, path):
    fig, axes = plt.subplots(len(images), 2, figsize=(8.2, 2.1 * len(images)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 2.4]))
    for (image_ax, bar_ax), image, name, ranking in zip(axes, images, names, rankings):
        image_ax.imshow(loaded.display(image).permute(1, 2, 0).numpy())
        image_ax.set_axis_off()
        image_ax.set_title(name, fontsize=8, color=TEXT)
        labels, values = zip(*reversed(ranking))
        colors = [GRID] * (len(values) - 1) + [BLUE]
        bar_ax.barh(range(len(values)), values, color=colors, height=0.6)
        bar_ax.set_yticks(range(len(values)), labels, fontsize=8)
        bar_ax.set_xlim(0, 1.18)
        bar_ax.set_xticks([0, 0.5, 1])
        bar_ax.tick_params(colors=TEXT, labelcolor=INK)
        bar_ax.tick_params(axis="x", labelsize=7)
        for y, value in enumerate(values):
            bar_ax.text(value + 0.02, y, f"{value:.1%}", va="center", fontsize=7, color=INK)
        bar_ax.set_title(f"Predicted: {ranking[0][0]}", fontsize=9, color=INK, loc="left")
        for side in ("top", "right"):
            bar_ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            bar_ax.spines[side].set_color(TEXT)
    changed = {k: v for k, v in loaded.cfg["data"].items() if k in DEMO_OVERRIDES}
    fig.suptitle(f"{loaded.name}  ({', '.join(f'{k}={v}' for k, v in changed.items())})", fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict the fruit class of one or more images with a saved model.")
    parser.add_argument("--run", required=True, help="run directory, e.g. results/runs/e1sel_baseline_rgb_ce_s0")
    parser.add_argument("--image", required=True, nargs="+", help="image file(s), ideally 100x100 Fruits-360 frames")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--device", default="cpu", help="cpu (default), mps, cuda or auto")
    parser.add_argument("--set", nargs="*", default=[], metavar="data.key=value",
                        help="optional input condition: data.color=gray, data.resolution=32, data.color_shift=e4")
    parser.add_argument("--save", help="optional PNG path for a figure of the images and their predictions")
    args = parser.parse_args(argv)
    loaded = load_run(args.run, parse_overrides(args.set))
    images = [read_image(path) for path in args.image]
    rankings = top_k(predict(loaded, images, select_device(args.device)), loaded.class_names, args.top)
    for path, ranking in zip(args.image, rankings):
        print(path)
        for rank, (label, probability) in enumerate(ranking, 1):
            print(f"  {rank}. {label:24s} {probability:7.2%}")
    if args.save:
        plot_predictions(loaded, images, [Path(p).name for p in args.image], rankings, args.save)
        print(f"Figure: {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
