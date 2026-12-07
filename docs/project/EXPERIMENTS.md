# Experiments: reported results

Purpose: one row per reported accuracy figure, with its artifact, split, unit and evidence, so that no number is quoted without knowing what it measures.
Last updated: 2026-12-07
Source of truth / see also: the log or output file named in each row. ASL operating-point measurements live in [../EVALUATION.md](../EVALUATION.md) and are not copied here. E1 results come from [E1_stage1_report.md](E1_stage1_report.md) (the recovered version; provenance in [HANDOFF.md](HANDOFF.md)). Qualifications R1–R5 and the defects behind these numbers: [ISSUES.md](ISSUES.md).

How to read the status column:
- VERIFIED = Role B read the figure in the cited log or output file on 2026-12-07. It does not mean the run was repeated; no model was evaluated in this session.
- "Report: …" = the status the E1 report gives. Those runs were not repeated either, and the result files behind them are not recovered, except `q6_results.json`, which is a reconstruction.
- HISTORICAL = quoted in a comment or document with no log or output found.
- Split vocabulary follows `siklab-ml-audit` A1. "Validation estimate" means the set influenced a choice (checkpoint, tuning or which run to ship), per A4.
- Every FSL-105 figure below is from a clip-level split of one dataset. None is signer-disjoint, and the signer count is itself open (ISSUES I-006).

## FSL-105 words

| ID | Model / artifact | Metric | Split type | Unit | Used for model selection? | Evidence | Status | Caveats |
|---|---|---|---|---|---|---|---|---|
| X-001 | `fsl105_v2canon` as trained (in-memory Keras model; no artifact hash is tied to this figure) | 97.19% (311/320; the count is from the E1 report, the comment gives only the percentage) | Random stratified clip split, 70/15/15, `random_state=42` | Clip | Yes: used to choose v2canon over `fsl105_v2` (96.25%) | `inference_service.dart:736`; `ml_pipeline/models/cv_report.txt` ("single-split figure for reference"); `README.md:97` | HISTORICAL, not reproduced | No training log for this run exists in `logs/` or `ml_pipeline/models/` (searched 2026-12-07; `logs/` holds June logs only). Do not quote as the shipped model's accuracy (ISSUES F3, DC-01) |
| X-002 | Deployed artifact `flutter_app/assets/models/fsl105_v2canon.tflite`, SHA-256 `95ad9179fe188536302cd3268380ce40527c447ea82e95c149bd3c5cdde7eccd` | 95.31% (305/320) | Random stratified clip split, reconstructed from the script (sorted test-index hash `4286a51b…82eb` per the report) | Clip | Yes, so this is a validation estimate | E1 report section D (two identical runs, TFLite interpreter, batch 1) | Report: VERIFIED. Artifact hash VERIFIED 2026-12-07; the evaluation was not re-run; `q5_test_scores.npz` and `q5_split.json` are NOT RECOVERED | At the 0.6 gate: coverage 96.56% (309/320), accuracy among accepted 97.41% (301/309), correct and accepted 94.06% (301/320). Macro recall 95.24%. 3–4 clips per class (F14). The gap to X-001 is unreconciled (R3) |
| X-003 | Same artifact, validation split | 97.18% (310/319) | The validation part of the same random stratified clip split | Clip | Yes: it drove EarlyStopping and ModelCheckpoint | E1 report section D | HISTORICAL (E1 report, reported for reference; not re-run) | Not a test figure |
| X-004 | Five models retrained per fold from `X_canon.npy` (not the shipped artifact) | Pooled 96.99% (2065/2129); folds 96.95%, 97.65%, 96.71%, 96.01%, 97.65%; mean 96.99% ± 0.62% | 5-fold cross-validation, stratified by class, shuffled, `random_state=42`, not grouped by signer or session (`cross_validate.py:55`) | Clip | Not stated; each fold splits off 15% of its training part (`cross_validate.py:63`), whose use was not read | `ml_pipeline/models/cv_report.txt`, SHA-256 `2395049b8a3d9850f068dc4a2c67dc89a678ef2ea8add1b1aeae90e59aee8b82` | VERIFIED (read in the file) | Describes the training recipe, not the deployed file (audit D6). Per-class weak spots are listed in the file (SEVEN, AUGUST, MARCH, APRIL, PARENTS). At the 0.60 gate the file reports 97.8% passing and 98.1% accuracy among those, without counts |
| X-005 | Earlier FSL models `fsl105_v2.tflite` and `fsl105.tflite` | 96.25% and 72.50% (counts not found) | Stated as held-out; split not confirmed for these runs | Clip | Used as the comparison baseline | `inference_service.dart:736-737`; `train_fsl105_v2_aug.py:3, 308` | HISTORICAL | No log tied to these figures was identified |
| X-006 | Not identified | 98.54% (count not found) | Described in the sources as a random split | Clip | Unknown | `docs/FSL_RECORDING.md:7, 103`; `body_normalize.py:27`; `extract_fsl_signer2.py:3` | UNSUPPORTED: no log, script output or artifact found for this number | Conflicts with X-001 and X-002 (ISSUES DC-01) |

## FSL-105 synthetic sensitivity experiments (E1; not device evidence)

Deployed artifact `95ad9179…eccd`, the 320 held-out clips of X-002, gate 0.6. These rows transform training clips offline. The device targets they aim at come from ASL-mode dumps (proxy). They must not be quoted as FSL device accuracy.

| ID | Model / artifact | Metric | Split type | Unit | Used for model selection? | Evidence | Status | Caveats |
|---|---|---|---|---|---|---|---|---|
| X-011 | Deployed FSL artifact; temporal subsampling to k distinct frames, stretched back with the device's rounding rule | k=3: 69.06% (221/320); k=4: 85.00% (272/320); k=5: 91.88% (294/320); k=6: 93.12% (298/320); k=8: 94.38% (302/320); k=10: 94.69% (303/320); k=12: 94.06% (301/320); k=30: 95.31% (305/320) | Same random stratified clip split as X-002; **synthetic** | Clip | No | E1 report section E, Q6.1; `q6_results.json` (RECONSTRUCTED, supplementary) | HISTORICAL (E1 report classes it as synthetic; not re-run) | The "device median k=10" comes from ASL dumps of an unidentified build (R5) |
| X-012 | Deployed FSL artifact; whole-image zoom "Design Z", scale 1.8164 | Z1 (zoom about the canvas centre): 48.75% (156/320). Z2 (zoom onto the device shoulder midpoint): 38.12% (122/320). Z2 + k=10: 39.69% (127/320). Z2 + k=6: 37.81% (121/320) | Same split; **synthetic**, with a **proxy** target | Clip | No | E1 report section E; `q6_results.json` (RECONSTRUCTED, supplementary) | HISTORICAL (E1 report: SUPPORTED, proxy / synthetic only; not re-run) | **R2:** sensitivity figures, not device estimates. 41.9% (Z1) and 45.2% (Z2) of pose wrists fall outside the canvas after the zoom; on device those hands would go undetected, which the simulation cannot model. The framing experiments as first prompted (Q6.2, Q6.3) were skipped because of F5; Design Z is a substitute |

Non-accuracy measurements from E1 (shoulder width, distinct frames, chirality, duplicate counts) are in ISSUES.md under F1, F2, F6, F7 and F8, with their proxy labels.

## ASL words

| ID | Model / artifact | Metric | Split type | Unit | Used for model selection? | Evidence | Status | Caveats |
|---|---|---|---|---|---|---|---|---|
| X-007 | Signer-adapted model from the `adapt56h` run. Shipped as `asl_demo50.tflite`, SHA-256 `aeb4a86d656896a18a899e16340dd6cb8eec6929312b0e9a006ce56d6cfb1432` (= `asl_v3_demo56adapt8.tflite`); that this log is the run that produced that file is INFERRED from naming and the E1 report's Q2, not recorded | Device held-out 95.95% (71/74, 28 words); device-train 99.61%; base model on the same held-out set 55.41% | Random per-word holdout (25%, `default_rng(0)`) inside the same capture sessions. Not session-disjoint, not signer-disjoint (one demonstrator) | Sign attempt (one device dump) | Yes, per Role A's audit (HISTORICAL): the runs `adapt56` and `adapt56b`–`h` each report a held-out figure and were compared on it, so this is a validation estimate | `ml_pipeline/models/adapt56h.log:47, 51, 107`, SHA-256 `1a6c94474c60ee93ae6e82379151ad0a2d9b9165608a12475b24ce80decde2c4`; `finetune_signer.py:209-216`; the 71/74 count is from E1 F12 | VERIFIED (percentages read in the log); the structure is VERIFIED per E1 F12; the run's input folders are INFERRED | Labels come from the operator's word order and pause grouping, not from the dumps (E1 Q1b). Held-out sets differ between the adapt runs (ISSUES, adjusted seed items). Applies to the demonstrator only |
| X-008 | Same adapted model | ASL Citizen test 90.54% (count not in the log; `README.md:99` gives 687 clips) | Official ASL Citizen test split (`split.npy`); signer-disjoint according to `extract_asl_citizen.py:18-21` (not re-checked against participant IDs) | Clip | Unknown; the corpus figure is printed by every adapt run | `adapt56h.log:107` | VERIFIED (read in the log); the signer-disjoint property is HISTORICAL | Corpus framing and 30 frames per clip, not device conditions |
| X-009 | Base (pre-adaptation) model of the same run | ASL Citizen test 89.81% (count not in the log) | As X-008 | Clip | — | `adapt56h.log:51` | VERIFIED (read in the log) | — |
| X-010 | `asl_525`, `asl_525cal`, `asl_525frame`, `asl_core200` (not the shipped model) | See [../EVALUATION.md](../EVALUATION.md): capture-rate curve, mis-segmentation, compounded operating point, interventions, lite pose model | ASL Citizen signer-disjoint test split, per that document | Clip | See that document | `docs/EVALUATION.md`; logs `ml_pipeline/models/train_525*.log`, `train_core200*.log` exist but were not read | HISTORICAL | These figures are for 200- and 525-word models. They do not describe the shipped 56-word adapted model. That document predates the signer crop (ISSUES DC-03, DC-06) |

## FSL letters

| ID | Model / artifact | Metric | Split type | Unit | Used for model selection? | Evidence | Status | Caveats |
|---|---|---|---|---|---|---|---|---|
| X-013 | `fsl_letters_canon.tflite`, SHA-256 `24ce5129c2106431ca727f6597267896c472b3b98ade07e737abe1feda7d0caa` (hash VERIFIED; the link between this file and the figure is not recorded) | 98.62% (count not found) | Random split by `train_test_split` (`train_fsl_letters_canon.py:98-100`); grouping by signer or source image not examined | Frame (single image) | Checkpoint chosen on `val_accuracy` (`:118`); test-set use for selection unknown | `inference_service.dart:747, 900`; `README.md:98` | HISTORICAL: no log found. `logs/train_fsl_letters.log:503` shows 0.9780, the older `fsl_letters.tflite` | FSL Letters is not a current focus. Possible effect of F5 on its training tensors is unexamined (ISSUES I-007) |

## What is missing

| ID | Gap | Status |
|---|---|---|
| X-G1 | No device accuracy for the FSL words model: no FSL WORDS dumps exist, and dumps carry no ground truth or score vector (ISSUES I-001, F10) | VERIFIED |
| X-G2 | No signer-disjoint or session-disjoint figure for FSL-105 | VERIFIED (none found in logs or documents) |
| X-G3 | No Keras-against-TFLite comparison for the shipped FSL model (audit C8); see R3 under ISSUES F3 | VERIFIED (none found) |
