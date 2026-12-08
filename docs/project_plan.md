# Project Plan — Fruit Variety Classification under Color and Resolution Changes

Status legend: ✅ done · 🔄 in progress · ⏳ pending

## 1. Agreed decisions (2026-12-05)

| Topic | Decision |
|---|---|
| Framework | PyTorch + torchvision (no framework constraint in the course brief) |
| Dataset | Fruits-360 100×100, GitHub `fruits-360/fruits-360-100x100`, commit `bed1c24ee70de1569272de3882fbde88211c08b5` |
| Classes | 20 classes listed in `configs/classes.yaml` (10,590 train / 3,552 test) |
| Official folders | `Training/` and `Test/` kept unchanged; test is used only for final evaluation |
| Class imbalance | No capping, no data deletion. Imbalance (max/min ≈ 2.3, Grape Blue 984 vs Avocado 427) is reported |
| Loss function | Baseline stage compares standard CE vs class-weighted CE (weights from training split only), same model and settings; the one with higher validation macro-F1 is fixed for all later experiments. No weighted sampler, no combination of balancing methods. **Outcome:** standard CE, chosen by the predefined rule (macro-F1 tie, lower class-balanced validation NLL); no superiority over weighted CE is claimed, see `docs/dataset_decisions.md` D3 |
| Validation | Circular angular sector + per-video buffer `max(B50_RMSE, B50_corr)` + empirical near-duplicate exclusion; implemented (`splits/split.csv`: 7,609 train / 1,599 val / 1,382 unused), see `docs/dataset_decisions.md` D7 |
| Primary metric | Macro-F1 (plus accuracy, per-class P/R/F1, confusion matrix) |
| Checkpointing | Best checkpoint by validation macro-F1. Since 2026-12-06 a difference < 0.001 is a tie, broken by the lower class-balanced validation NLL, then the earlier epoch (`docs/dataset_decisions.md` D3); final comparisons use runs trained under this rule |

## 2. Selected classes

Visually similar variety groups: apples (Golden, Granny Smith, Red Delicious), pears (Williams, Red),
cherries (Cherry 1, Rainier), lemons (Lemon, Meyer), grapes (Blue, White), Peach vs Nectarine.
Distinct shapes/textures: Banana, Kiwi, Mango (green), Pineapple, Strawberry, Plum, Avocado.

Selection was based on inspecting real images in color and grayscale. Expected hard pairs:
Peach–Nectarine, Lemon–Lemon Meyer (grayscale), Golden–Granny Smith (grayscale), Cherry 1–Plum,
Grape Blue–Plum–Cherry 1 (dark round), Pear Williams side views vs apples, green cluster (Mango, Granny Smith, Avocado).
Apple Red 1 was rejected: very close to Red Delicious and many images contain a price sticker (shortcut risk).

## 3. Validation strategy

Findings from the file structure (to be confirmed for all 20 classes in EDA):
- One class folder contains one physical fruit, filmed in 2–3 videos (prefix none / `r_` / `r2_` = different rotation axes).
- File index = frame = rotation angle (~1°/frame); a video covers ~one full turn, so frames are **circular** (last ≈ first).
- Grape Blue videos have 656 frames and may contain more than one turn.
- The official split cuts each video into mostly contiguous angle blocks plus scattered frames; train and test frames are adjacent.

Consequence: object-level separation of train/val is impossible (one fruit per class; the official test also shows the same fruit).
The strictest feasible separation is at **viewpoint level**.

Method (per class, per video):
1. Estimate the period P from frame self-similarity; angle = index mod P.
2. Assign one contiguous angular sector (~15 % of training frames) to validation, preferably adjacent to an official test block so only one side needs a buffer.
3. Exclude buffer frames (circular distance ≤ B) between validation and training. Buffer frames are not deleted, only unused.
4. **B is chosen from the EDA similarity-vs-angle-distance analysis on all 20 classes, not guessed.** EDA result: per-video buffer (7–79 frames), see `docs/eda_report.md` §5.

Required outputs: per-class counts of train / val / test / unused-buffer images; automated tests for circular
neighbourhood and partition intersection; documentation of residual leakage (same physical fruit in all
partitions) and of possible distribution differences between validation and the official test.

## 4. Models and experiments

Models: baseline CNN (scratch), compact residual CNN (scratch), MobileNetV2, EfficientNetB0, ResNet50
(ImageNet weights, two-stage transfer learning). VGG16 and DenseNet121 excluded for compute reasons on Apple M2 / 16 GB.

Reference condition: RGB, native 100 px, no color augmentation. One factor changed at a time:

| ID | Factor | Models |
|---|---|---|
| E1 | Architecture | all 5 |
| E2 | Grayscale (3-channel replicated): train+test gray; RGB-trained model on gray test | all 5 |
| E3 | Resolution 64 / 32 px (area down, bilinear up): train+test low; high-trained on low test | baseline, residual, EfficientNetB0 |
| E4 | Color augmentation (ColorJitter b=0.3 c=0.3 s=0.3 h=0.05) on/off; clean and color-shifted test | baseline, residual, EfficientNetB0 |

Seeds: 3 for scratch models, 1 (seed 0) for pretrained models.

## 5. Task allocation

| Person A | Person B |
|---|---|
| Environment, repo structure ✅ | Validation split, leakage tests, `dataset_decisions.md` (done by A at the team's request ✅) |
| Download 20 classes ✅, EDA (incl. period/buffer analysis) ✅ | Transforms (normalization, grayscale, low-res, ColorJitter) |
| `train.py`, `evaluate.py`, shared interface ✅ | Baseline CNN + compact residual CNN, E1 (incl. CE vs weighted CE) |
| Pretrained models + transfer learning, E1 | E4 color augmentation |
| E2 grayscale, E3 resolution | Similar-variety error analysis |
| Comparison tables and figures | |
| Report and presentation (shared) | Report and presentation (shared) |

## 6. Roadmap

1. ✅ Environment (`.venv`, `requirements.txt`), repo structure, download + integrity tests
2. ✅ EDA (`docs/eda_report.md`, `reports/figures/`), validation recommendation approved
3. ✅ Validation split + automated leakage tests + `dataset_decisions.md` D7
4. ✅ Data pipeline and transforms, visual check of processed samples (`docs/transforms.md`, figure 11)
5. ✅ Shared interface (`docs/interface.md`), `train.py`, `evaluate.py`; smoke test on real data (B4, `docs/experiment_log.md`)
6. ✅ Baseline CNN (CE vs weighted CE, decision `ce`, D3), residual CNN (`docs/scratch_models.md`)
7. ✅ Pretrained models (E1): MobileNetV2, EfficientNetB0, ResNet50 (`docs/pretrained_models.md`)
8. ✅ E2, E3, E4 (`docs/experiment_log.md`)
9. ✅ Official test evaluation (`docs/test_results.md`), error analysis (`docs/error_analysis.md`), tables and figures (`reports/`)
10. ⏳ Report, presentation, contributions record
