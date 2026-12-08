# Fruit Variety Classification under Color and Resolution Changes

CNN-based classification of 20 fruit categories (including visually similar varieties) from the
[Fruits-360 100×100](https://github.com/fruits-360/fruits-360-100x100) dataset, studying the effect of
grayscale conversion, reduced resolution and color augmentation. See [docs/project_plan.md](docs/project_plan.md).

**Status:** all experiments and the official test evaluation are complete. Training and validation results are in
[docs/experiment_log.md](docs/experiment_log.md), official test results in [docs/test_results.md](docs/test_results.md).

## Overview

- **Data:** 20 classes (10,590 training / 3,552 test images). The official `Training/` and `Test/` folders are kept
  unchanged. Validation is taken from `Training/` at viewpoint level (angular sector per video plus a buffer):
  7,609 train / 1,599 val / 1,382 unused buffer images. The test set was used only once, for the final evaluation.
- **Models:** Baseline CNN and Compact Residual CNN trained from scratch (3 seeds each); MobileNetV2, EfficientNetB0
  and ResNet50 with ImageNet weights and two-phase transfer learning (seed 0).
- **Experiments:** E1 architecture, E2 grayscale, E3 reduced resolution (64 / 32 px), E4 ColorJitter on/off with a
  clean and a color-shifted evaluation. E3 and E4 use EfficientNetB0 as the only pretrained model.
- **Selection and metrics:** best checkpoint by validation macro-F1 with a class-balanced validation NLL tie-break.
  Macro-F1 is the primary metric; accuracy and class-balanced NLL are also reported.

## Results (official test set, macro-F1)

Scratch models: mean ± sample standard deviation over three seeds. Pretrained models: a single seed.

| Condition | Baseline CNN (3 seeds) | Compact Residual CNN (3 seeds) | MobileNetV2 (seed 0) | EfficientNetB0 (seed 0) | ResNet50 (seed 0) |
|---|---:|---:|---:|---:|---:|
| E1 clean RGB | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 1.000000 | 1.000000 | 1.000000 |
| E2a gray-trained → gray test | 0.980822 ± 0.008439 | 0.987499 ± 0.004655 | 0.992479 | 0.999390 | 0.999695 |
| E2b RGB-trained → gray test | 0.211225 ± 0.035008 | 0.171236 ± 0.037039 | 0.418357 | 0.528915 | 0.498350 |
| E3b 100 px-trained → 32 px test | 0.936518 ± 0.016344 | 0.990718 ± 0.016077 | – | 0.824153 | – |
| E4 colour-shifted test, ColorJitter off | 0.277781 ± 0.029153 | 0.117443 ± 0.025991 | – | 0.598927 | – |
| E4 colour-shifted test, ColorJitter on | 0.537191 ± 0.051754 | 0.348375 ± 0.094458 | – | 0.930252 | – |

Source: `reports/error_analysis/test_summary.csv`; all conditions, accuracy and NLL are in
[docs/test_results.md](docs/test_results.md).

**Limitations.** Clean RGB results are saturated, so the models cannot be separated by classification metrics; NLL
differences alone do not show that one model is better. Each class is a single physical fruit filmed against a
controlled background, and the test images are other frames of the same fruits (some very close to training frames).
The results are therefore not evidence of generalization to new fruits or real-world conditions. Pretrained results
rely on one seed and no significance tests were run.

## Setup

Requires Python 3.11 and git.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Data

Downloads only the 20 selected class folders (official `Training/` and `Test/` layout, unchanged) into
`data/raw/fruits-360-100x100/` and verifies the image counts against `configs/classes.yaml`:

```bash
python -m fruitcls.download
```

The dataset commit and per-class counts are written to `data/raw/download_manifest.json`.
`data/` is not tracked by git.

## Exploratory data analysis

```bash
python -m fruitcls.eda
```

Writes figures 01–10 to `reports/figures/` and tables to `reports/eda/`; findings are in
[docs/eda_report.md](docs/eda_report.md) and [docs/dataset_decisions.md](docs/dataset_decisions.md).

## Validation split

```bash
python -m fruitcls.split
```

Deterministically writes `splits/split.csv` (train / val / unused / test for every image), `splits/split_manifest.json`
and per-class / per-video counts in `reports/split/`. Method and results: [docs/dataset_decisions.md](docs/dataset_decisions.md) (D5, D7).
The committed `splits/split.csv` is the split used by every experiment.

## Training

```bash
python -m fruitcls.train --config configs/experiments/e1_<model>.yaml --set name=<new_run_name> seed=<seed> [data.color=gray ...]
```

`<model>` is one of `baseline`, `residual`, `mobilenet_v2`, `efficientnet_b0`, `resnet50`. Defaults are in
`configs/defaults.yaml`; the dataset/model contract, config keys and outputs are described in
[docs/interface.md](docs/interface.md). Each run writes its resolved `config.yaml`, `history.csv`, `metrics.json`,
`curves.png` and `best.pt` (not tracked) to `results/runs/<name>/` and appends a row to `results/experiment_log.csv`.
Training refuses to write into a run directory that already holds results.

The exact names, seeds and overrides of every experiment are listed in [docs/e2_e3_plan.md](docs/e2_e3_plan.md),
[docs/pretrained_models.md](docs/pretrained_models.md), [docs/e4_color_augmentation.md](docs/e4_color_augmentation.md)
and [docs/experiment_log.md](docs/experiment_log.md). Final comparisons use the `e1sel_*`, `e2_*`, `e3_*` and `e4sel_*`
runs; the older `e1_*` and `e4_*` runs were selected with an earlier checkpoint rule and are kept only for the record.

## Evaluation

```bash
python -m fruitcls.evaluate --run results/runs/<name> --split val
python -m fruitcls.evaluate --run results/runs/<name> --split val --set data.color=gray --tag gray
```

Cross-condition evaluations use `--set data.color=gray --tag gray`, `--set data.resolution=64 --tag res64`,
`--set data.resolution=32 --tag res32` or `--set data.color_shift=e4 --tag colorshift`. Outputs go to
`results/runs/<name>/eval/<split>[_<tag>]/` (`metrics.json`, `per_class.csv`, `confusion_matrix.csv`, `predictions.csv`).

The official test evaluation (`--split test --final`) has already been run once for the 39 final checkpoints
(76 evaluations, logged in `results/test_evaluations.csv`). Do not run it again: `evaluate.py` overwrites existing
evaluation folders, and test results must not be used for any training or selection decision.

## Reports and figures

These commands do not train or evaluate any model. They read the saved run outputs under `results/`
(`test_report` and `error_analysis` also read `splits/split.csv`, and `error_analysis` opens validation images for
figure 14) and rewrite their tables in `reports/error_analysis/` and their figures in `reports/figures/`:

| Command | Contents | Tables | Figures |
|---|---|---|---|
| `python -m fruitcls.error_analysis` | B6 similar-variety errors on validation ([docs/error_analysis.md](docs/error_analysis.md)) | `validation_*.csv`, `hard_pairs.csv` | 12–14 |
| `python -m fruitcls.resolution_report` | E3 reduced resolution, scratch models | `e3_*.csv` | 15–16 |
| `python -m fruitcls.color_shift_report` | E4 ColorJitter, scratch models | `e4_*.csv` | 17–18 |
| `python -m fruitcls.pretrained_report` | Pretrained models on validation | `pretrained_*.csv` | 19–22 |
| `python -m fruitcls.test_report` | Official test results ([docs/test_results.md](docs/test_results.md)) | `test_*.csv` | 23–27 |

Figures 01–10 come from `python -m fruitcls.eda`. Figure 11 (`11_transforms.png`) was produced during the
transform work ([docs/transforms.md](docs/transforms.md)); the script that generated it is not part of the repository.

## Tests

```bash
pytest
```

## Documentation

Part of the documentation is written in Turkish.

| File | Contents |
|---|---|
| [docs/project_plan.md](docs/project_plan.md) | Agreed decisions, experiment design, task allocation, roadmap |
| [docs/dataset_decisions.md](docs/dataset_decisions.md) | Dataset decisions D1–D7, including the validation split and leakage limitations |
| [docs/eda_report.md](docs/eda_report.md) | Exploratory data analysis |
| [docs/interface.md](docs/interface.md) | Dataset, model, config, training and evaluation contract |
| [docs/transforms.md](docs/transforms.md) | Preprocessing and augmentation |
| [docs/scratch_models.md](docs/scratch_models.md) | Baseline and Compact Residual CNN architectures |
| [docs/pretrained_models.md](docs/pretrained_models.md) | Pretrained models and two-phase transfer learning |
| [docs/e2_e3_plan.md](docs/e2_e3_plan.md) | E2 grayscale and E3 resolution experiment plan |
| [docs/e4_color_augmentation.md](docs/e4_color_augmentation.md) | E4 ColorJitter protocol |
| [docs/experiment_log.md](docs/experiment_log.md) | All training runs and validation results |
| [docs/error_analysis.md](docs/error_analysis.md) | B6 similar-variety error analysis (validation) |
| [docs/test_results.md](docs/test_results.md) | Official test results |
| [docs/contributions.md](docs/contributions.md) | Individual contributions |

## Structure

```
configs/          class list, defaults and base experiment configs
docs/             plans, dataset decisions, experiment log, error analysis, test results
src/fruitcls/     package: download, EDA, split, data, transforms, models, training, evaluation, reports
tests/            automated tests (data integrity, split leakage, transforms, models, training, evaluation, reports)
data/             raw data (git-ignored)
splits/           validation split (tracked, reproducible)
reports/          figures (reports/figures), analysis tables (reports/error_analysis), EDA and split tables
results/          run outputs, evaluations, experiment and test logs (checkpoints git-ignored)
```
