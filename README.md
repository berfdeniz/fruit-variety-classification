# Fruit Variety Classification under Color and Resolution Changes

CNN-based classification of 20 fruit categories (including visually similar varieties) from the
[Fruits-360 100×100](https://github.com/fruits-360/fruits-360-100x100) dataset, studying the effect of
grayscale conversion, reduced resolution and color augmentation. See [docs/project_plan.md](docs/project_plan.md).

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

Writes figures to `reports/figures/` and tables to `reports/eda/`; findings are in [docs/eda_report.md](docs/eda_report.md)
and [docs/dataset_decisions.md](docs/dataset_decisions.md).

## Validation split

```bash
python -m fruitcls.split
```

Deterministically writes `splits/split.csv` (train / val / unused / test for every image), `splits/split_manifest.json`
and per-class / per-video counts in `reports/split/`. Method and results: [docs/dataset_decisions.md](docs/dataset_decisions.md) (D5, D7).

## Training and evaluation

```bash
python -m fruitcls.train --config configs/experiments/<name>.yaml [--set train.lr=3e-4 ...]
python -m fruitcls.evaluate --run results/runs/<name> --split val
python -m fruitcls.evaluate --run results/runs/<name> --split test --final
```

Defaults are in `configs/defaults.yaml`. The dataset/model contract, config keys and outputs are described in
[docs/interface.md](docs/interface.md).

## Tests

```bash
pytest
```

## Structure

```
configs/          class list and (later) experiment configs
docs/             project plan, dataset decisions, experiment log
src/fruitcls/     project package (config, download, data, models, training, evaluation)
tests/            automated checks (data integrity, split leakage)
data/             raw data (git-ignored)
splits/           validation split (tracked, reproducible)
reports/          EDA figures and tables
results/          experiment outputs (checkpoints git-ignored)
```
