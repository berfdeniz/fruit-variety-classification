import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import confusion_matrix

from fruitcls.config import PROJECT_ROOT, load_dataset_config
from fruitcls.train import build_dataset, build_model, make_loader, predict, select_device

FAMILIES = ("apple", "pear", "cherry", "lemon", "grape", "peach")
PAIRS = (
    ("Peach 1", "Nectarine 1"),
    ("Lemon 1", "Lemon Meyer 1"),
    ("Apple Golden 1", "Apple Granny Smith 1"),
    ("Apple Golden 1", "Pear Williams 1"),
    ("Cherry 1", "Plum 1"),
    ("Grape Blue 1", "Plum 1"),
)


def plot_families(matrix, classes, path, title):
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for family, axis in zip(FAMILIES, axes.flat):
        labels = [i for i, fruit in enumerate(classes) if fruit.family == family]
        names = [classes[i].name.removesuffix(" 1") for i in labels] + ["Other"]
        counts = np.column_stack((
            matrix[np.ix_(labels, labels)],
            matrix[labels].sum(axis=1) - matrix[np.ix_(labels, labels)].sum(axis=1),
        ))
        support = counts.sum(axis=1, keepdims=True)
        rates = np.divide(counts, support, out=np.zeros_like(counts, dtype=float), where=support != 0)
        axis.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for row, col in np.ndindex(counts.shape):
            axis.text(col, row, str(counts[row, col]), ha="center", va="center",
                      color="white" if rates[row, col] > 0.55 else "black")
        axis.set_xticks(range(len(names)), names, rotation=25, ha="right")
        axis.set_yticks(range(len(labels)), names[:-1])
        axis.set_title(family.capitalize())
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
    figure.suptitle(title)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_errors(errors, dataset, classes, path):
    figure, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    shown = set()
    examples = []
    for index, true, pred in errors:
        if (true, pred) not in shown:
            shown.add((true, pred))
            examples.append((index, true, pred))
    remaining = [error for error in errors if error not in examples]
    slots = min(len(remaining), axes.size - len(examples))
    if slots > 0:
        positions = np.linspace(0, len(remaining) - 1, slots, dtype=int)
        examples.extend(remaining[position] for position in positions)
    for axis, (index, true, pred) in zip(axes.flat, examples):
        source, _ = dataset.samples[index]
        with Image.open(dataset.root / source) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(f"True: {classes[true].name}\nPred: {classes[pred].name}", fontsize=10)
    figure.suptitle("RGB ColorJitter residual CNN · validation errors · seed 0")
    figure.savefig(path, dpi=130)
    plt.close(figure)


def analyze(runs, example_run, output):
    classes = load_dataset_config().classes
    names = [fruit.name for fruit in classes]
    labels = range(len(names))
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    reports = output / "error_analysis"
    reports.mkdir(exist_ok=True)

    aggregate = np.zeros((len(names), len(names)), dtype=int)
    with (reports / "validation_summary.csv").open("w", newline="") as summary, (
        reports / "hard_pairs.csv"
    ).open("w", newline="") as pairs:
        summary_writer = csv.writer(summary, lineterminator="\n")
        pair_writer = csv.writer(pairs, lineterminator="\n")
        summary_writer.writerow(["run", "images", "errors"])
        pair_writer.writerow(["run", "class_a", "class_b", "a_as_b", "b_as_a", "a_support", "b_support"])
        for run in (*runs, example_run):
            config = yaml.safe_load((run / "config.yaml").read_text())
            if config["class_names"] != names:
                raise ValueError(f"Unexpected class order in {run}")
            device = select_device(config["device"])
            dataset = build_dataset(config, "val")
            model = build_model(config)
            checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model_state"])
            targets, predictions = predict(model.to(device), make_loader(dataset, config, False), device)
            np.testing.assert_array_equal(targets, dataset.targets)
            matrix = confusion_matrix(targets, predictions, labels=labels)
            wrong = np.flatnonzero(targets != predictions)
            summary_writer.writerow([run.name, len(targets), len(wrong)])
            for a, b in PAIRS:
                i, j = names.index(a), names.index(b)
                pair_writer.writerow([run.name, a, b, matrix[i, j], matrix[j, i], matrix[i].sum(), matrix[j].sum()])
            if run != example_run:
                aggregate += matrix
                continue
            with (reports / "rgb_jitter_errors.csv").open("w", newline="") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(["path", "true_class", "predicted_class"])
                writer.writerows((dataset.samples[i][0], names[targets[i]], names[predictions[i]]) for i in wrong)
            plot_families(matrix, classes, figures / "13_b6_rgb_jitter_family_confusion.png",
                          "RGB ColorJitter residual CNN · validation · seed 0")
            if len(wrong):
                plot_errors([(i, targets[i], predictions[i]) for i in wrong], dataset, classes,
                            figures / "14_b6_validation_errors.png")

    plot_families(aggregate, classes, figures / "12_b6_rgb_reference_family_confusion.png",
                  "RGB reference models · validation · pooled predictions across six runs")


def main():
    parser = argparse.ArgumentParser(description="Analyze B6 classification errors on the validation split.")
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--example-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()
    analyze(args.runs, args.example_run, args.output)


if __name__ == "__main__":
    main()
