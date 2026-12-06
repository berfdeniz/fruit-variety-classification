# Dataset Decisions

Evidence: `docs/eda_report.md`. Status: EDA complete; validation method approved (2026-12-05) and implemented
in `src/fruitcls/split.py` (see D7 for results).

## D1. Source and subset
- Fruits-360 100×100 from GitHub `fruits-360/fruits-360-100x100`, commit `bed1c24ee70de1569272de3882fbde88211c08b5`.
- Only the 20 class folders in `configs/classes.yaml` are downloaded (`python -m fruitcls.download`).
- Original `Training/` and `Test/` folders are kept unchanged and used in place.

## D2. Classes
The 20 classes and their rationale are in `docs/project_plan.md` §2. The EDA confirmed:
- all folders exist with the expected counts (10,590 train / 3,552 test);
- no corrupted, unexpected or duplicate files;
- no cross-class near-duplicates.

## D3. Class imbalance
- Train max/min = 2.30 (Grape Blue 1: 984, Avocado 1: 427). No capping and no deletion of data.
- Standard CE vs class-weighted CE is compared at the baseline stage:
  - same model and settings;
  - weights computed from the final **training partition** only;
  - selection by validation macro-F1.
- No weighted sampler, and no combination of balancing methods.
- **Selection rule (approved 2026-12-06, applies to runs trained after this change).** Primary: validation
  macro-F1. A difference < 0.001 is a tie, broken by the lower class-balanced validation NLL (same formula for both
  losses; the two losses' own validation loss values are never compared). If still tied: earlier epoch for checkpoints,
  standard CE for the loss decision. The B4 decision above was made under the earlier rule (first epoch reaching the
  highest val macro-F1; tie → CE) and is kept as recorded.
- B4 baseline comparison (seed 0): standard CE validation macro-F1 1.000000; class-weighted CE validation macro-F1 1.000000. Use `ce` for subsequent experiments. Standard CE is the tie-breaker. [Experiment log](experiment_log.md).
- **Re-run under the new rule (2026-12-06, supersedes the seed-0 B4 comparison as the basis of the decision).**
  Baseline CNN, seeds 0/1/2, CE vs weighted CE, all other settings identical
  (`e1sel_baseline_rgb_{ce,weighted_ce}_s{0,1,2}`). Validation only; the official test was not used.
  - Mean validation macro-F1: CE 1.000000 ± 0.000000, weighted CE 1.000000 ± 0.000000 → difference 0 < 0.001, tie.
  - Mean class-balanced validation NLL: CE 0.003896 ± 0.001102, weighted CE 0.004106 ± 0.001465 → CE lower.
  - Per-seed NLL difference (weighted CE − CE): +0.000168, +0.002775, −0.002310 (mean +0.000211, std 0.002543).
  - **Decision: `ce`**, by the predefined rule. This confirms the earlier choice; the loss used by E1 and E4 runs is
    unchanged.
  - **No statistical or practical superiority of CE over weighted CE is claimed.** The two methods show no
    distinguishable advantage on the current validation set.
  - **Limitation:** the evidence does not show that CE is better. The mean NLL gap is about 12× smaller than the
    seed-to-seed spread of the paired differences, and the sign changes between seeds (CE lower in 2 of 3). The two
    losses are indistinguishable on this validation set, which is expected with a mild 2.3× imbalance. The decision
    therefore rests on the rule (and on CE being the simpler default), not on a measured advantage.
  - A single-seed check on the old-rule checkpoints (epoch 3) had favoured weighted CE (NLL 0.0228 vs 0.0295); with
    the new checkpoint rule and three seeds that gap disappeared.

## D4. Test set usage
- The official test is used only for final evaluation.
- It is never used for training, preprocessing statistics, hyperparameter or model selection, or split design.
- In the EDA it was used only for counts, integrity checks and documenting near-duplicates.

## D5. Validation strategy — recommendation

**Facts established in the EDA:**
- One class folder ≈ one physical fruit; Lemon 1 very likely contains two.
- Each video is a rotation sequence: frame index = angle, ~1° per frame.
- 32/42 videos are periodic, with P = 279–319 frames and slightly more than one turn, so the last frames repeat the
  first ones.
- Similarity decays smoothly with angular distance.

**Consequence:** separating train and validation at the object level is impossible. The strictest feasible separation
is by **viewpoint**: no validation image may have a training image from a nearby rotation angle of the same video.

### Method: circular angular sector + per-video buffer

For every class and every video (training files only, deterministic, no randomness):

1. **Angle.** Use `a = index mod P` with circular distance when the video is periodic (P from
   `reports/eda/video_stats.csv`). Otherwise use the plain index with linear distance.
2. **Validation sector.** Choose one contiguous angular window that holds ≈15 % of the video's training frames
   (`ceil(0.15 · n_train)`).
   - Prefer a window whose one end borders a **gap in the training frame sequence**, so a buffer is needed on one side
     only. The gap is derived from training filenames alone; gaps are where official test frames lie.
   - Among candidates, choose the one with the fewest training frames lost to the buffer; break ties by smallest start
     angle.
3. **Buffer.** Training frames whose angular distance to any validation frame is ≤ B_v are marked **unused**. They are
   not deleted, only excluded from both train and validation.
4. **Train.** All remaining training frames.

**Buffer width — per video:** `B_v = max(B50_RMSE, B50_corr)` from `reports/eda/video_stats.csv`.
- Range 7–79 frames; one-sided cost 1,499 frames (14.2 % of training images).

Justification:
- **Data-driven, not assumed.** B50 is the angular correlation length of each video, measured on its training frames.
- **Conservative.** Two independent metrics were measured. They disagree in magnitude (the correlation metric gives
  ~1.6× larger values), so the larger value is used.
- **Per video instead of global.** Videos differ a lot (5–49 / 7–79 frames). A global buffer covering every video would
  discard 31.7 % (one-sided, B = 80); a smaller global value would leave smooth fruits (Lemon, Lemon Meyer, Nectarine,
  Pear Red) insufficiently buffered.
- **Mimics the official test.** The validation set is built like the official test (contiguous angle blocks), so model
  selection on validation transfers consistently to test.

Expected partition sizes (to be confirmed when the split is created): validation ≈ 1,590 (15 %),
unused ≈ 1,500 (14 %), train ≈ 7,500 (71 %). If a one-sided placement is impossible for a video, a two-sided buffer is
used and reported.

### Required automated tests (pytest)
- train / validation / unused partitions are disjoint and their union equals the training folder; no test file appears
  in any of them;
- every class and every video has validation images;
- no training frame lies within angular distance ≤ B_v (circular, mod P) of any validation frame of the same video;
- empirical check, independent of P: for every validation frame, the nearest training frame of the same video has
  distance ≥ that video's 50 %-rise level, in both metrics;
- split files are deterministic: re-running produces identical output.

### Reporting
- Per-class table of train / validation / test / unused counts.
- Per-video values of P, B_v and the sector position.

## D6. Residual leakage and distribution shift (documented limitations)
- **Same physical fruit in all partitions.** Train, validation and the official test all show the same fruit of each
  class (Lemon 1: two lemons) from different angles or axes. Neither validation nor test measures generalisation to new
  fruits.
- **Official test near-duplicates.** 486 test images (13.7 %) have a training image of the same class at or below the
  adjacent-frame distance, and 1,114 (31.4 %) within twice that distance. Official test scores are therefore optimistic.
  This is inherent to the dataset and is reported, not corrected.
- **Cross-axis overlap.** The `plain`, `r_` and `r2_` recordings of one fruit can show overlapping surfaces. The buffer
  is applied only within a video, so some residual similarity to other videos in training remains.
- **Validation vs test distribution.** Validation covers one angular sector per video; the official test covers 2–3
  blocks plus scattered frames. Validation may therefore cover fewer viewpoints per class and be noisier. Because
  validation sectors border test blocks, validation and test share viewpoint neighbourhoods.
- **Controlled background.** White background, centred single fruit, constant lighting. Results must not be claimed to
  generalise to real-world images.

## D7. Validation split — implementation and results

Command: `python -m fruitcls.split` (deterministic, ~5 s). Approved: per-video `B_v = max(B50_RMSE, B50_corr)`
(the conservative option; the RMSE-only option was rejected).

**Outputs**
| File | Content |
|---|---|
| `splits/split.csv` | One row per image (all 14,142): relative path, class, label (index in `configs/classes.yaml`), video, frame index, angle, split ∈ {train, val, unused, test} |
| `splits/split_manifest.json` | Method, dataset commit, parameters, totals, SHA-256 of `split.csv` |
| `reports/split/split_by_class.csv` | train / val / unused / test counts per class |
| `reports/split/split_by_video.csv` | Per video: period, B50 (both metrics), buffer, counts, sector angles, minimum train–val angle, near-duplicate statistics |

`splits/` is tracked in git, so both team members use the identical split.

**Addition to the approved method: empirical near-duplicate exclusion.**
- The automated empirical check found that in **Grape Blue 1 `plain`** some validation frames had training frames
  closer than two consecutive frames (RMSE 0.0149 < adjacent 0.0214), about 250 frames away.
- This video has a repetition, probably a period of ≈ 251 frames over 656 frames, that the EDA period test did not
  detect. Grape Blue is nearly featureless, so the median-based dip was not visible.
- Fix: any training frame whose RGB RMSE or grayscale correlation distance to a validation frame is ≤ that video's
  adjacent-frame median is also marked unused.
- Impact: **29 frames, all in Grape Blue 1 `plain`**. With a looser threshold (1.5× adjacent) it would be 152 frames,
  in Grape Blue `plain`, Grape Blue `r_` and Banana `plain`. This is not used, only reported for sensitivity.

**Result**
| | train | val | unused | test |
|---|---|---|---|---|
| images | 7,609 | 1,599 | 1,382 (1,353 angular + 29 empirical) | 3,552 |
| share of `Training/` | 71.9 % | 15.1 % | 13.1 % | — |

- Validation share per class: 0.150–0.153. Every class and all 42 videos have validation images. Per-class and
  per-video counts are in `reports/split/`.

**Differences from the expected distribution (EDA estimate: val ≈ 1,590, unused ≈ 1,500, train ≈ 7,500)**
- **Val 1,599 instead of ≈1,590:** n_val is `ceil(0.15 · n)` per video, so rounding up in 42 videos adds 9 frames.
- **Unused 1,382 instead of ≈1,499:** the estimate assumed every buffer removes B_v training frames. The
  minimal-loss window places part of the buffer on angles with no training frames (official test blocks, video ends):
  - 39/42 videos lose ≤ 1.05 × B_v.
  - 11 videos lose clearly less. Examples: Plum 1 `plain` loses 0, because its sector sits at the start of a linear
    video next to a test block. Pineapple 1 `plain` loses 0.14 × B_v.
  - 3 videos lose slightly more (Apple Red Delicious 1 `plain` 1.08, Lemon 1 `plain` 1.14, Mango 1 `plain` 1.26).
    Their repeated frames (index + P) also fall inside the buffer.
- **Circular seam matters:** 100 unused frames are neighbours of the validation sector only through the 0/P wrap. For
  example, Lemon 1 `plain` frame at angle 224 is 199 frames away linearly but 79 frames circularly. A linear-only split
  would have leaked them.

**Automated checks (`tests/test_split.py`, all passing)**
1. train / val / unused / test are pairwise disjoint; train ∪ val ∪ unused equals the files in `Training/`; test equals
   the files in `Test/`.
2. No official test file is in train or val, and no `Training/` file is labelled test.
3. Every class and video has validation images; per-class share is within 0.14–0.17.
4. For every video, minimum angular distance (train, val) > B_v. Angles are recomputed independently and wrap mod P
   for periodic videos.
5. Empirical check, independent of P: for every video, min distance (val, train) > adjacent-frame median, in both
   metrics.
6. Rebuilding the split gives a byte-identical `split.csv` whose SHA-256 matches the manifest.
7. The original `Training/` and `Test/` files are unmodified (`git status` of the dataset checkout).
8. Unit tests on synthetic angles: circular vs linear distance, one-sided buffer next to a gap, seam handling,
   determinism.

Mutation checks were run to confirm the tests are not vacuous; each mutation was caught by the intended test:
- a buffer frame relabelled train;
- a seam-only neighbour relabelled train;
- a test file moved to train;
- the 29 Grape Blue exclusions reverted. Only the empirical test catches this one.

**Diagnostics (not pass/fail criteria)**
- Smallest validation-to-train distance relative to the adjacent-frame level is 1.05× in both metrics.
- The median nearest-train distance of validation frames reaches the 50 %-rise level in 33/42 videos (RMSE) and 18/42
  (correlation). This is expected: the 50 %-rise level is a median over frame pairs at one angular distance. The
  nearest of ~150–390 training frames, including different faces of a round fruit, is naturally closer than that
  median.
- **Grape Blue 1 `r_`** has validation frames at only 1.20× the adjacent-frame distance from training frames at many
  different angles. The grape looks almost identical from every side, so this residual similarity cannot be removed
  by any angular split. It is documented as a limitation.
