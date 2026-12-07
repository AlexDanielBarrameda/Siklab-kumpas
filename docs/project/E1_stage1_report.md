# E1 stage 1: offline investigation of the FSL-105 deployment hypotheses

Date: 2026-12-02 (task start 06:43:15Z). Role B, investigation only. **This is not FSL device validation.** No FSL WORDS device captures exist; nothing here measures the shipped FSL model on a phone.

Environment: WSL Ubuntu `~/fsl_env` (Python 3.12.3, NumPy 2.4.4, scikit-learn 1.8.0, TensorFlow 2.21.0, MediaPipe 0.10.35, OpenCV 4.13.0). All scripts were run with `python -B` and `PYTHONDONTWRITEBYTECODE=1`. Scratch folder (outside the repo): `C:\Users\Dan\AppData\Local\Temp\claude\35f9dbe424ef2e84\df340124-9ad9-40eb-86fc-72f80136600b\scratchpad\e1_stage1\`.

## siklab-ml-audit findings

| ID | Sec | Severity | Observation / claim | Status | Evidence | Split, unit, N | Falsified by | Next action (role) |
|---|---|---|---|---|---|---|---|---|
| F1 | B7, B4 | Critical | The signer crop (`TARGET_SHOULDER = 0.40`, documented as the ASL corpus median) runs in FSL WORDS mode. The FSL-105 training shoulder width is 0.2184, so device framing in FSL WORDS should sit at about 1.8× the corpus scale, with the shoulders lower in the frame | The code part is VERIFIED. The device magnitude for FSL is a HYPOTHESIS (proxy: ASL dumps median 0.3945) | MainActivity.kt:125, 547-578, 954-965; q3q4_stats | FSL: 63,870 frames / 2,129 clips. Device: 21,720 frames / 724 payloads (P-payload) | FSL WORDS dumps whose shoulder width is near 0.22 | Stage 2 capture (Role B, needs approval) |
| F2 | B10, A7 | High | The device framing (width and shoulder-midpoint y together) lies outside what training augmentation produces: 0.00% of 4,470 augmented copies (c347925 augmentation) land in the device p5–p95 band for both. Width alone is reached by 8.4% | VERIFIED for the training side; the device side is proxy | q3_augjoint | FSL train split 1,490 clips × 3 copies; device 724 | — | Stage 2 |
| F3 | A9, A4, D6 | High | The deployed artifact `95ad9179…` scores **95.31% (305/320, random stratified clip split, clip)** on the reconstructed held-out split. The documented 97.19% (311/320) is not reproduced. That figure was also used to choose v2canon over v2aug, so it is a validation estimate | 95.31% is VERIFIED; 97.19% is HISTORICAL | q5_eval (two identical runs); inference_service.dart:734-737 | random stratified clip split, clip, N=320 | 311/320 with the same artifact and split | Re-label the figure in docs (Role B, approval) |
| F4 | A9 | High | The code that trained the deployed model is not recorded. Both model copies have mtime 2026-07-31 13:26, before the first commit of `train_fsl105_v2_aug.py` (c347925, 2026-08-04). The augmentation changed in 6cdcf27. There is no v2canon training log and no environment manifest | VERIFIED | stat; git log; no `requirements*`/`environment*` files | — | A log or commit from before 07-31 | Record the env and training logs from now on |
| F5 | B11, B3 | Medium | `denormalise_frame` never denormalises (0 of 63,870 stored frames change). Its empty-lh test compares lh with `+wrist`, but the stored value is `−wrist`. `X_canon` is unaffected: it is reproduced bit for bit, and 0 of 39,462 right-only frames differ from the true absolute path | VERIFIED | canonicalize.py:119-125; q7_roundtrip | 63,870 frames | — | Fix only with approval; stage 2 does not need it |
| F6 | A7, B8 | Medium | ASL dumps have a median of 10 distinct frames per sign (p5 6, p95 17), at about 11.6 fps. The "4–6 frames" comment is contradicted for these dumps. Training (clean plus augmented) has ≤8 distinct source frames in 0.44% of sequences; the device has 29.8%. Synthetic k=10 costs 0.6 points | Dump stats VERIFIED (ASL); FSL effect synthetic | q3q4_stats, q4_srcframes, q6_synthetic | P-payload 724 / P-record 724 | FSL WORDS dumps with far fewer distinct frames | Measure in stage 2 |
| F7 | B6 | Medium | Single-hand words canonicalisation is block-based: MediaPipe's label picks the block, and an lh hand is mirrored into rh. Right-block chirality on single-hand frames: training −1 43.3% / +1 49.7%; device (ASL) −1 64.9% / +1 29.8% | Code VERIFIED; effect is a HYPOTHESIS (confounded by vocabulary and palm orientation) | canonicalize.py:85-98; inference_service.dart:1225-1260; MainActivity.kt:891-896 | 47,063 vs 19,130 single-hand frames | FSL WORDS dumps that match the training chirality mix | Stage 2 plus recording the MediaPipe label |
| F8 | A8, C4 | Medium | 320 duplicate dump pairs, byte-identical at I1–I4: sessionB ⊂ me_back (176/176), spotD ⊂ spotE (144/144). No other duplicates. P-payload = P-record = 724 | VERIFIED | q1_inventory | 1,044 records | — | De-duplicate in every device statistic |
| F9 | C4 | Medium | `compare_device_tensor.py` reads only inline `sequence`. All 1,044 dumps on disk are sidecar format, so it loads none | VERIFIED | compare_device_tensor.py:50; q1 | — | — | New reader (Role B) |
| F10 | C6 | Medium | Dumps record only the predicted top-1 label and its confidence (taken before the gate). They have no score vector, lens, build id, delegate or ground truth | VERIFIED | inference_service.dart:573-588, 1385-1393 | — | — | Extend the dump (Role B, approval) |
| F11 | B7 | Medium | Comments say device hands escape framing through a second hand re-crop. In words mode there is no re-crop (letters only). Device hand span 0.234 vs FSL 0.133 is consistent with hands scaling with the crop | The comment is INCORRECT for words mode (code VERIFIED); span is proxy | MainActivity.kt:832-855; train_fsl105_v2_aug.py:197-199; device_condition.py:48-49 | as F1 | — | Note in ISSUES |
| F12 | A2, A4 | Medium | ASL device-held-out 95.95% (71/74) is a random per-word holdout within the same capture sessions, not session-disjoint | Structure VERIFIED (Q2); the inputs are INFERRED | finetune_signer.py:209-218; q2 | 74 attempts, 28 words | — | ASL is out of scope; recorded only |
| F13 | D4 | Low | Label order and width match (105). Spelling differs from labels.csv: id 11 `DONT UNDERSTAND` vs `DON’T UNDERSTAND`, id 13 `DONT KNOW` vs `DON’T KNOW`, id 68 `WHEELCHAIR PERSON` vs `WEELCHAIR PERSON` | VERIFIED | q5_eval | — | — | Note |
| F14 | A5 | Low | The held-out split has 3 clips per class for 100 classes (4 for the other 5), so per-class recall rests on 3 samples | VERIFIED | q5_eval | N=320 | — | Use the CV report for per-class |
| F15 | B9, D2 | Low | `copyAssetToFile` copies a `.task` file only if it is absent, so an older install can keep an older landmarker. The GPU/CPU delegate chosen at runtime is not recorded | Code VERIFIED | MainActivity.kt:389-434, 1065-1081 | — | — | Record in dump metadata |

## Pre-checks: S1–S12

| # | Result | Evidence |
|---|---|---|
| S1 | VERIFIED. The crop updates only when pose ran (`!lettersMode`); letters clears it. Nuance: on the first letters frame after a words session, `buildCanvas` runs before the reset | MainActivity.kt:125, 547, 781, 923-931, 954-965 |
| S2 | VERIFIED as a comment (train_fsl105_v2_aug.py:78) and now measured: FSL-105 v2 per-frame median 0.2184 (per sequence 0.2188), canvas-normalised 640×480. The ASL 0.410 was not re-checked (HISTORICAL) | q3q4_stats |
| S3 | PARTLY INCORRECT. `FSL_AUG` exists (:96) but `main()` calls `augment_set(X_train, y_train, AUG_PER_SAMPLE)` with no keyword arguments (:287), so the `_augment_one` defaults apply (same values). The deployed model predates this code (F4). The device "4–6 frames" is CONTRADICTED for the ASL dumps (median 10) | train_fsl105_v2_aug.py:139-140, 287; q3q4_stats |
| S4 | VERIFIED | canonicalize.py:85-98; inference_service.dart:1225-1260 |
| S5 | VERIFIED: 1,044 JSON files, all `aslWords`, all sidecar, `mirror=false`, `hand_block=auto`, canvas 480×360 | q1_inventory |
| S6 | VERIFIED with SHA-256 and extended to JSON: 320 pairs, both JSON and sidecar identical | q1_inventory |
| S7 | VERIFIED | compare_device_tensor.py:50; finetune_signer.py:74-83 |
| S8 | VERIFIED (`DEVICE_LETTERBOX = 0.5625`, `DEVICE_FRAMES = 5`, no crop; also `CONF = 0.6` while the app's ASL gate is 0.35) | device_condition.py:40-42 |
| S9 | VERIFIED: no requirements, environment or pyproject file in the repo | find |
| S10 | VERIFIED. Additionally, the crop constants and logic (`TARGET_SHOULDER`, `CROP_SMOOTH`, `CROP_GRACE_FRAMES`, the minW clamp) are identical at 6cdcf27, 473ab09 and HEAD, and the tensor-shaping lines of `inference_service.dart` are unchanged 6cdcf27→HEAD. Build provenance is still unknown | git show/diff |
| S11 | RESOLVED (INFERRED, strong): sessionA/C/D/E (see Q2) | q2_adapt_inputs |
| S12 | VERIFIED (see Q1b) | inference_service.dart:1385-1393 |

---

## A. Direct FSL training-data evidence

**Q5 identity**
- Tensors (full hashes in Q9): `X_canon.npy` (2129, 30, 226) float32. `y_canon.npy` (2129,) int64, identical to `y.npy`. 105 classes, ids 0–104. `main()` loads `X_canon.npy`/`y_canon.npy` under `--canon` (train_fsl105_v2_aug.py:269, 275-276).
- Split reproduced as written: train 1,490 / val 319 / test 320, disjoint. Test class counts: 3 clips for 100 classes, 4 for 5. sha256(sorted test indices, int64 LE) = `4286a51bcd83aec93774740d6ea1d032f477541b1fd271b7b845f584071482eb`. No stored split manifest exists. Split type: **random stratified clip split** (not the official `train.csv`/`test.csv`, and not signer-disjoint).
- Artifacts: the deployed `flutter_app/assets/models/fsl105_v2canon.tflite` and `ml_pipeline/models/fsl105_v2canon.tflite` are byte-identical (`95ad9179…eccd`, 655,240 bytes). Input [1,30,226] float32; output [1,105] float32.
- Class mapping: output width 105 = 105 label rows = 105 classes; the order matches `labels.csv` by id. Spelling differences are in F13.
- Selection influence: the test split was not used by EarlyStopping or ModelCheckpoint (those monitor val, :294-304). It *was* used to choose between runs (inference_service.dart:736: "Held-out accuracy 97.19%, vs 96.25% for fsl105_v2.tflite"), so results on it are a **validation estimate**.
- Historical conditions: `X.npy` 07-28 19:28, `X_canon.npy` 07-31 13:14, `.keras` 07-31 13:24, `.tflite` 07-31 13:26. The script was first committed 08-04 and its augmentation changed in 6cdcf27. The scikit-learn and TensorFlow versions used for training are unknown. No v2canon training log was found (`logs/` holds only June v1 logs; the `97.19`/`0.9719` hits there are loss values). Reproduction is **not established**.

**Q7 round trip**
1. `canonicalise_dataset(X.npy)` equals the stored `X_canon.npy` bit for bit (max |diff| 0, 0 of 63,870 frames differ).
2. `denormalise_frame` → re-normalise, by category:

| Category | Frames | Frames changed by denormalise | Round-trip error | Absolute coordinates recovered |
|---|---|---|---|---|
| two hands | 16,807 | 0 | 0 (vacuous) | not attempted by design |
| right only | 39,462 | 0 | 0 (vacuous) | 0 / 39,462 |
| left only | 7,601 | 0 | 0 (frames are already absolute) | already absolute |
| no hands | 0 | — | — | — |

   Cause: for a right-only frame the stored lh block is `−w` (w = absolute rh wrist), but the test compares lh with `tile(off)` where `off = −lh[0:3] = +w` (canonicalize.py:120-121). It never matches, unless w = 0.
3. What can be recovered. Right-only: the absolute wrist w = −lh[0:3] is present in the data; denormalise fails to use it. Two hands: the absolute wrist is not recoverable from the hand blocks (rh is at the origin, lh is relative); only the pose wrists would give an approximation. Left-only (X.npy): already absolute. No hands: nothing to recover.
4. **Verdict: `denormalise_frame` is not valid for the Q6 framing simulation. The prompted Q6.2/Q6.3 are SKIPPED.** It has no effect on `X_canon`: canonicalising the non-denormalised right-only frame gives the same result as canonicalising its true absolute form (0 of 39,462 differ).

**Q3(a), Q4(a)**: training-side values are in the sections below, with the device values beside them.

## B. Direct ASL device-pipeline evidence (stated as ASL facts)

**Q1 inventory.** The current writer (inference_service.dart:538-594) produces JSON metadata with 14 keys (`rows, cols, bin, mode, label, confidence, raw_frames, span_ms, fps, mirror, hand_block, canvas_w, canvas_h, posture_height`) plus a `<json>.f32` sidecar of rows×cols float32, little-endian, row-major. The older inline `sequence` format (described in finetune_signer.py:64-68) is **not present on disk**.
- Validation: 1,044 of 1,044 files pass (JSON parses, sidecar exists, size equals rows·cols·4 = 27,120 bytes, finite values). 0 failures. All (30, 226).
- Identities (SHA-256). I4 = canonical JSON (sorted keys, compact separators, floats as Python `repr` of the parsed double, `bin` replaced by `sha256:<I2>`) combined with I2.

| Level | Total | Unique | Records in duplicate groups | Groups |
|---|---|---|---|---|
| I1 JSON bytes | 1,044 | 724 | 640 | 320 (all pairs) |
| I2 sidecar bytes | 1,044 | 724 | 640 | 320 |
| I3 (I1, I2) | 1,044 | 724 | 640 | 320 |
| I4 normalised metadata + I2 | 1,044 | 724 | 640 | 320 |

- Every group is a pair with the same basename: me_back↔sessionB (176) and spotE↔spotD (144). No group falls within a single folder. Discrepancies: same I2 with different I4: 0; same I4 with different I1: 0; same I1 with different I2: 0. The exact paths of all 320 groups are in `q1_inventory.json` (`dup_groups`).
- Populations: **P-payload N = 724**, **P-record N = 724** (identical membership).

**Q1b.** `label`/`confidence` in a dump = `result?.label` / `result?.confidence` from `_runWordInference`: the argmax label of the model active at capture time and its softmax score, recorded before the confidence gate (inference_service.dart:1348-1358, 1385-1393). They are **model-predicted**, not ground truth. Training targets in `finetune_signer.py` come from the user-supplied `--order` words, assigned to timestamp-gap groups (`group_by_pauses`, :99-114, 165-195). The dump label is discarded (`for seq, _ in g`). **Device accuracy cannot be computed from the dumps alone.** Any device accuracy depends on the external word order and the gap grouping. For adapt56h that order survives only as the group→word lines printed in the log.

**Q2. Inputs consumed by the adapt56h run** (`load_dumps`/`group_by_pauses` copied verbatim)
- On-disk folders with the logged counts: sessionA 185, sessionC 100, sessionD 30, sessionE 21. No other folder gives any of those counts (me_back 186, sessionB 176, spotD 144, spotE 202).
- The logged group structure (36 groups with their exact sizes) is reproduced with gap 8 s for A, D and E, and with gap ≥ 9 s for C (8 s gives 12 groups for C). So that run used a non-default `--gap` for C. Any value from 9 to 14 s gives the same membership.
- With the adapt8 label file and the logged words: 333 examples, 28 words, holdout 0.25 → **259 train + 74 held out**, exactly as logged.
- Consumed records: 333, unique I2: 333. None belongs to any duplicate group. Train/held-out I2 overlap: 0. Nearest-neighbour L2 distance from held-out to train has a minimum of 2.26 (median 3.84); train to train has a minimum of 1.89 (median 3.98). No near-duplicate leakage is visible.
- **PROVEN** (code + log + files), given these folders: membership, the 259/74 split, no duplicate consumed, no payload on both sides. **INFERRED**: that these folders were the run's inputs (the log names each input only as `tensor_dumps`; the counts and the 36-group structure match uniquely), the exact `--gap` for C, and that `--labels` was the demo56 set. What would establish them: the recorded command line or a manifest of input paths.

**Q3(b)/Q4(b): device values (ASL mode, proxy for FSL).** Shoulder width per frame: median 0.3945 (p5 0.3681, p95 0.4201), n = 21,720 frames from P-payload N = 724; 0% of frames are missing pose. Every folder has a median between 0.39 and 0.42. Distinct frames per payload: median 10 (p5 6, p95 17, min 4). P-record N = 724: `raw_frames` median 10 [6, 17]; `span_ms` median 924 [588, 1,384]; `fps` median 11.6 [8.7, 14.8]. `distinct == min(raw_frames, 30)` holds for 100% of payloads.

## C. Components shared between ASL WORDS and FSL WORDS (Q0)

| # | Stage | Code shared? | Config shared? | Path shared? | Evidence | Mode-specific / unknown |
|---|---|---|---|---|---|---|
| 1 | Camera: `ResolutionPreset.medium`, YUV420, rotation = `sensorOrientation` | yes | yes (no mode reference in camera_service.dart) | yes | camera_service.dart:54, 83-88 | **Lens** is user-switched (recognition_view.dart:230), not tied to mode and not in dump metadata: unknown for the dumps |
| 2 | MediaPipe: hand IMAGE / 2 hands / 0.5 thresholds; pose VIDEO / 0.5; GPU then CPU fallback; tasks-vision 0.10.0; `.task` hashes match the Python copies | yes | yes | yes | MainActivity.kt:380-437; build.gradle.kts:95 | Runtime delegate unknown; the `.task` copy actually used on an older install is unknown (F15) |
| 3 | `extractLandmarks` | yes | yes (`lettersMode=false`, same mirror and handBlock in both) | yes (pose async; full-frame hand pass; no hand re-crop) | MainActivity.kt:765-1022; inference_service.dart:827-830 | — |
| 4 | Crop: `buildCanvas`, `TARGET_SHOULDER` 0.40, smoothing 0.15 | yes | yes (constants; active when `poseRan`) | yes | MainActivity.kt:503-642, 954-973 | The dumps' 0.3945 median shows the crop was active |
| 5 | Mirror: `effectiveMirror = isLettersMode && mirrorInput` → false on both lenses | yes | yes | yes | inference_service.dart:448 | Recorded (`mirror=false`) |
| 6 | Block assignment: `wordHandBlock` `auto` (UI toggle `swap`); Kotlin label "Left"→lh | yes | yes (same static) | yes | inference_service.dart:478-483; MainActivity.kt:891-896 | Recorded (`auto`) |
| 7 | `_canonicaliseHands`, then rh-wrist normalisation (hands only) | yes | yes | yes | inference_service.dart:902-922 | — |
| 8 | Segmentation: hands-gone 800 ms / posture exit 1,000 ms / max 5,000 ms / min 4 frames; resample `round((n−1)i/29)` (Dart rounds half away from zero) | yes | yes | yes | inference_service.dart:262-297, 945-962, 1074-1140, 1376-1383 | — |
| 9 | 30×226 `sequence`, then: ASL `FeaturesV3.build(trimIdle(seq))` → ASL model; FSL raw sequence → FSL model; gate ASL 0.35 / FSL 0.6 | the 30×226 tensor is built by the same code | no (after the tensor) | no (after the tensor) | inference_service.dart:68-71, 1329-1346, 1403 | Mode-specific after the tensor |
| 10 | Dump: `_dumpSequence` in `_decideWord` writes the 30×226 tensor **before** FeaturesV3 and before the gate | yes | yes | yes | inference_service.dart:1391-1393 | Would work unchanged for FSL |

Stages 1–8 and the 30×226 tensor are shared in code, configuration and execution path. The dumps cannot be tied to a build: the dump schema and the crop behaviour match the code at 6cdcf27 and HEAD, but which build ran is unknown. Signer, lens and sign vocabulary also differ. **Under the stated rule, every ASL-derived statistic below is PROXY evidence for FSL WORDS.**

**Q3 coordinate system.** At every stage, pose (x, y) is normalised to the image given to MediaPipe. On device that image is the 480×360 canvas (a crop of the upright frame when the crop is active, otherwise a letterboxed frame). Kotlin passes it raw (:214-221); Dart leaves pose untouched (its normalisation only touches indices 0–125); the dump equals the model input. In training, the 640×360 clips (all 2,130 verified with OpenCV) are letterboxed into a 640×480 canvas at scale 1.0 (extract_fsl105_v2.py:100-114). `X.npy` and `X_canon.npy` carry the same pose block (verified equal). Hands are rh-wrist-relative on both sides; an empty lh holds −(absolute rh wrist).

Common system: the model's own canvas-normalised frame. For a pixel offset (Δu, Δv) on a W×H canvas, w = √((Δu/W)² + (Δv/H)²) = (1/W)·√(Δu² + (Δv·W/H)²). Both canvases have W/H = 4/3, so w is the same function of geometry relative to canvas width on both sides. **No aspect correction is needed or applied.** This measures the fraction of the model's input field, which is what the model sees; physical distances are not compared.

| Measure (per frame) | FSL training (X_canon; N = 63,870 frames) | Device ASL (P-payload; N = 21,720 frames), proxy |
|---|---|---|
| Shoulder width | 0.2184 [0.1819, 0.2453] | 0.3945 [0.3681, 0.4201] |
| Shoulder midpoint x | 0.516 [0.487, 0.550] | 0.501 [0.469, 0.525] |
| Shoulder midpoint y | 0.553 [0.518, 0.593] | 0.649 [0.621, 0.668] |
| rh hand span | 0.133 [0.075, 0.208] | 0.234 [0.160, 0.322] |

Q3.5: `main()` passes no augmentation arguments. The deployed model predates both recorded script versions, so the closest recorded one (c347925) was used, copied verbatim and applied to the 1,490 training clips × 3 copies. In it, pose is scaled about its own centroid by the same `scale` ~ U(0.8, 3.0), with translation ±0.05 and no framing term. The device per-sequence p5–p95 band (width 0.376–0.413, mid-y 0.626–0.659) is reached for width by 8.4% of augmented copies, for mid-y by 0.7%, and for **both together by 0.00%**. Copies with a matching width have mid-y 0.452–0.588 (median 0.524). The current code adds `frame_range` (0.92, 1.08), which does not change this.

**Q4.** Distinct source frames: FSL clean training median 16 [12, 25], min 8. c347925-augmented copies median 15 [11, 22], min 7. Share of training (clean plus augmented) with ≤6 / ≤8 / ≤10 distinct frames: 0.00% / 0.44% / 2.94%. Device: 6.8% / 29.8% / 59.7%. Applied temporal augmentation: c347925 keeps each of the 30 positions with probability 1−U(0.1, 0.4), with probability 0.7, if at least 6 survive. The current code keeps n ~ U{18..27} with probability 0.7.

Chirality (`hand_chirality`, rh block, single-hand frames):

| | −1 | 0 | +1 | Single-hand frames | Two-hand frames |
|---|---|---|---|---|---|
| FSL X_canon | 43.3% | 7.0% | 49.7% | 47,063 | 16,807 (26.3%) |
| Device ASL P-payload (proxy) | 64.9% | 5.3% | 29.8% | 19,130 | 2,590 (11.9%) |
| FSL X.npy "Right"-labelled (pre-canonicalisation) | 45.5% | 7.4% | 47.0% | 39,462 | |
| FSL X.npy "Left"-labelled (pre-canonicalisation) | 63.4% | 5.1% | 31.5% | 7,601 | |

Limits: palm-triangle chirality reflects handedness combined with palm orientation, which depends on the sign, and the ASL and FSL vocabularies differ. The dumps are already canonicalised and record neither the MediaPipe label nor the lens.

## D. Offline FSL model evaluation (artifact SHA-256 `95ad9179fe188536302cd3268380ce40527c447ea82e95c149bd3c5cdde7eccd`)

The run uses `tf.lite.Interpreter` (TF 2.21.0, XNNPACK, 1 thread) with batch 1, as on device. Runs 1 and 2 produced byte-identical score matrices.
- **Top-1: 95.31% (305/320, random stratified clip split, clip; validation estimate per A4)**
- Coverage at the FSL gate 0.6 (inference_service.dart:55): 96.56% (309/320). Accuracy among accepted: 97.41% (301/309). Correct and accepted: 94.06% (301/320).
- Macro recall 95.24%; 91 of 105 classes at 100%, each on 3–4 clips. Weakest: MAY 1/3; 2/3 for YOURE WELCOME, SEVEN, JANUARY, MARCH, APRIL, AUGUST, SEPTEMBER, OCTOBER, NOVEMBER, DECEMBER, GRANDMOTHER.
- Top confusions (each ×1): GRANDMOTHER→COUSIN, OCTOBER→MARCH, SEVEN→FIVE, MARCH→SEPTEMBER, NOVEMBER→DECEMBER, AUGUST→APRIL, DECEMBER→OCTOBER, MAY→MARCH, PARENTS→UNCLE, YOURE WELCOME→NICE TO MEET YOU.
- For reference, the val split (which drove EarlyStopping): 97.18% (310/319).
- Historical 97.19% (311/320) vs this run's 95.31% (305/320): reported side by side, **not reconciled**. Differences that could matter are unverified: Keras fp32 `model.evaluate` vs a TFLite artifact with fp16 weights, unknown training-time scikit-learn/TF versions, and an unrecorded script version.

## E. Synthetic transformation experiments (synthetic; proxy device inputs; not device evidence)

Held-out N = 320 clips; deployed artifact; gate 0.6.

**Q6.1 Temporal.** Pick k of 30 positions with `pick_j = ⌊29j/(k−1)+0.5⌋`, then stretch back with `⌊(k−1)i/29+0.5⌋`. This is Dart's `round()`, half away from zero, the rule in `_decideWord`.

| k | Accuracy | Coverage | Accuracy among accepted | Correct and shown |
|---|---|---|---|---|
| 3 | 69.06% (221/320) | 91.88% | 72.79% (214/294) | 66.88% |
| 4 | 85.00% (272/320) | 94.06% | 87.38% (263/301) | 82.19% |
| 5 | 91.88% (294/320) | 95.31% | 94.43% (288/305) | 90.00% |
| 6 | 93.12% (298/320) | 94.69% | 96.70% (293/303) | 91.56% |
| 8 | 94.38% (302/320) | 95.31% | 96.72% (295/305) | 92.19% |
| 10 (device median) | 94.69% (303/320) | 95.94% | 97.72% (300/307) | 93.75% |
| 12 | 94.06% (301/320) | 95.62% | 97.39% (298/306) | 93.12% |
| 30 | 95.31% (305/320) | 96.56% | 97.41% (301/309) | 94.06% |

**Q6.2 Framing and Q6.3 Combined, as prompted: SKIPPED.** Q7 failed (`denormalise_frame`).

**Design Z (a substitute, presented separately as the prompt allows).** A direct whole-image zoom applied to the canonical tensor, which needs no denormalisation:
- Pose (absolute): x′ = c_x + s(x − c_x), y′ = c_y + s(y − c_y), z′ = s·z; visibility unchanged; applied only where the pose is non-zero.
- Hands, two-hand frame: both blocks are wrist-relative, so lh′ = s·lh and rh′ = s·rh (the rh wrist stays at the origin).
- Hands, right-only frame: rh′ = s·rh. The empty-lh encoding is updated with the zoomed absolute wrist w = −lh[0:3]: w′ = (c + s(w_xy − c), s·w_z), lh′ = tile(−w′).
- Re-canonicalisation is the identity under s > 0: wrist-x order is preserved, and single hands are already in rh.
- Justification: on 6,000 random stored frames, zooming then canonicalising (the true absolute path) equals canonicalising then Design Z. Max |diff| is 1.91e-7 for two hands (n = 1,590, independent of the assumed wrist), 1.91e-7 for right only (n = 3,687), and 1.67e-7 for left only (n = 723).
- s = device median width / held-out median width = 0.3945 / 0.2172 = 1.8164.

| Variant | Zoom centre | Accuracy | Coverage | Accuracy among accepted | Correct and shown | Pose wrists outside canvas |
|---|---|---|---|---|---|---|
| Z1 | canvas centre (0.5, 0.5) | 48.75% (156/320) | 82.81% | 53.58% (142/265) | 44.38% | 41.9% |
| Z2 | (0.538, 0.433), chosen so the held-out median midpoint (0.518, 0.552) lands on the device median (0.501, 0.649), as the crop does | 38.12% (122/320) | 77.50% | 44.76% (111/248) | 34.69% | 45.2% |
| Z2 + k=10 | | 39.69% (127/320) | 76.88% | 43.90% (108/246) | 33.75% | |
| Z2 + k=6 | | 37.81% (121/320) | 75.94% | 41.56% (101/243) | 31.56% | |

Top Z2 confusions: CHICKEN→PARENTS, MARCH→NOVEMBER, WOMAN→YESTERDAY, FOUR→FIVE, KNOW→HELLO, ONE→THREE (×3 each).

Design limits:
- A zoom keeps landmarks that would leave the crop. On device, hands outside the crop go undetected and those frames are not buffered.
- It ignores MediaPipe's better resolution on a larger subject and the crop's frame-to-frame smoothing.
- The device target comes from ASL dumps.

## F. Missing real FSL WORDS device evidence

Stage 1 could not establish:
- the shoulder width, position, hand span, distinct frames or chirality of FSL WORDS on device;
- the FSL model's device accuracy, coverage or score vectors;
- which lens, build, delegate and `.task` copy are used in practice;
- whether the crop clips FSL signing space (42–45% of pose wrists leave the canvas in Design Z).

Reasons: no FSL WORDS dumps exist, the dumps carry no ground truth or scores, and build provenance is unrecorded. Also unresolved: the FSL-105 signer count (not examined here; all FSL figures above are random clip splits), and the origin of 97.19%.

## Conclusion

**1. Supported by direct evidence**
- The ASL-tuned crop runs in FSL WORDS mode, and FSL-105 training framing is 0.2184. The device crop's target is 0.40. **SUPPORTED (direct)** for the code and the training data.
- The device framing lies outside the joint framing region of the training augmentation. **SUPPORTED (direct)** for the training/augmentation side only; the device side is proxy.
- Single-hand canonicalisation is label/block-driven, not geometry-driven. **SUPPORTED (direct)** for the code behaviour.
- The documented FSL offline 97.19% is not reproduced by the deployed artifact on the reconstructed split, which gives 95.31% (305/320). It is a validation estimate on a same-signer random clip split. **SUPPORTED (direct).**
- ASL dump tooling: 320 duplicate pairs, an inline-only reader, and no scores or ground truth. **SUPPORTED (direct).**

**2. Supported only by proxy or synthetic evidence**
- Device FSL framing is about 1.8× the corpus scale with shoulders lower (ASL proxy). A zoom of that size drops the deployed model to 48.75% (Z1) or 38.12% (Z2) (synthetic, Design Z). **SUPPORTED (proxy/synthetic only).**
- Hands scale with the crop in words mode, against the code comments. **SUPPORTED (proxy).**

**3. Contradicted or unresolved**
- Capture rate as a major cause. **CONTRADICTED (proxy/synthetic):** device median 10 distinct frames, not 4–6; synthetic k=10 costs 0.6 points and k=6 costs 2.2 points. The lower tail (k ≤ 4) is severe but is 3% of ASL payloads.
- Handedness/chirality mismatch as a cause. **UNRESOLVED:** the distributions differ (64.9% vs 43.3% −1), but vocabulary confounds them and no device FSL data exists.
- Whether the crop clips FSL signing space. **UNRESOLVED.**
- Lens and build effects. **UNRESOLVED.**

**4. FSL WORDS device data needed**
- **Build:** the current release build, with its commit hash recorded.
- **Signer and words:** the demonstrator, plus a second signer if available. About 12–15 FSL-105 words chosen to cover one-handed and two-handed signs, face-height and chest-height signs, and the confusable groups (months, numbers 4/5/7, PARENTS/UNCLE).
- **Repetitions and conditions:** about 8 repetitions per word, on the lens used in demos (both lenses if both are used).
- **Metadata per dump:** existing fields plus the full 105-score vector, lens, build id, delegate, crop state (cropW / boxScale), and the per-hand MediaPipe label before canonicalisation.
- **Ground truth:** a written protocol (session id, word, repetition, start time) joined by timestamp, or an in-app target field. Never the predicted `label`.

**5. Smallest justified stage 2 (PROPOSED, for your approval; measurement only, no model or behaviour change)**
- (a) **Role B instrumentation task:** extend `_dumpSequence` and the Kotlin channel with the score vector, lens, build id, crop state and raw MediaPipe labels. Debug builds only; the default path is unchanged.
- (b) **Role B tooling task:** a new reader in `ml_pipeline/eval/` per Q8.
- (c) **One capture session:** about 12 FSL words × 8 repetitions on the current build. Optionally, with a debug-only toggle that disables the words crop, the same set again (about 192 attempts in total). This directly tests F1/F2 on device.
- (d) **Offline replay:** re-run the hash-verified deployed `.tflite` on the dumped tensors and compare full score vectors with the device's (C5/C6).
- Decide on any FSL correction only after (c)–(d).

## Q8. Dump tooling gap

- `finetune_signer.load_dumps` reads sidecar and inline formats. It has no mode filter, no de-duplication, and takes time from the filename. Pause grouping is its only source of labels.
- `compare_device_tensor.load_dumps` reads inline only, so it yields 0 of 1,044 current dumps. Its reference corpus is hardcoded to ASL Citizen and it reproduces with a Keras model, not the shipped TFLite.
- `device_condition.py` reads no dumps.

Minimal stage-2 reader:
1. Formats: the 14-key sidecar (`<f4`, rows×cols) and legacy inline. Anything else is rejected loudly, by reason: missing bin, size mismatch, shape ≠ (30, 226), non-finite values, unknown keys.
2. Mode filter: the JSON `mode` and the filename prefix must agree.
3. Identities: I1–I4, P-payload and P-record, reporting duplicate groups.
4. Ground truth: joined from the capture protocol or the in-app target; `label` is never used.
5. Comparison with FSL `X_canon` (not ASL): shoulder width and midpoint, hand span, distinct frames, chirality, two-hand share, per-block out-of-range rates.
6. Replay of the hash-checked deployed `.tflite`, with full score-vector comparison.

The device does not currently record score vectors: `_runWordInference` discards them after the argmax (:1348-1358).

## Q9. Provenance

Environment: WSL Ubuntu `~/fsl_env`: Python 3.12.3, NumPy 2.4.4, scikit-learn 1.8.0, TensorFlow 2.21.0 (TFLite interpreter, XNNPACK), MediaPipe 0.10.35 (imported only for the version check), OpenCV 4.13.0 (clip metadata only). Training-time versions are unknown. Every hash below was recomputed with `sha256sum`.

| File | SHA-256 |
|---|---|
| ml_pipeline/data/processed/fsl_105_v2/X_canon.npy | ab4544a941a18e8c53dee66e4f78d9cea91a038cfdd7e33a56ba9c98874efa21 |
| ml_pipeline/data/processed/fsl_105_v2/X.npy | ea1ae1a2e1d698c378829f1b1091a461985acd18500503188ad3c660c5bbf5db |
| y_canon.npy = y.npy | a6fdf5078b2da77761b28ffcaa5de8e228b22cbe6a408cb1320008256ca6735f |
| flutter_app/assets/models/fsl105_v2canon.tflite = ml_pipeline/models/fsl105_v2canon.tflite | 95ad9179fe188536302cd3268380ce40527c447ea82e95c149bd3c5cdde7eccd |
| hand_landmarker.task (app = Python) | fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1 |
| pose_landmarker_full.task (app = Python) | 4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad |
| flutter_app/assets/labels/fsl105_labels.txt | 69ad30cb9b2a062d2fd5bbbb34385896cfcfa2e162fcf75e0049deea663f22df |
| ml_pipeline/data/raw/fsl_105/fsl_105_dataset/labels.csv | 6074947fc905eecf20a341388551aeab0b32341928778a1f87d6c3bca073b630 |
| ml_pipeline/models/adapt56h.log | 1a6c94474c60ee93ae6e82379151ad0a2d9b9165608a12475b24ce80decde2c4 |
| ml_pipeline/models/cv_report.txt | 2395049b8a3d9850f068dc4a2c67dc89a678ef2ea8add1b1aeae90e59aee8b82 |
| ml_pipeline/models/asl_v3_demo56adapt8_labels.txt | ece20316a930be435a227357dd8e0feef0048c45b46f3f3a5c52590d3bb11af6 |
| MainActivity.kt | 3eab6b4ab26fb42da7e3acdc110340aed25e8c58173add01ffc8639f5419112c |
| inference_service.dart | 978a8a4eb85ff927159333ceb0cec9263b778f96f5a6a2fce0f60a449babbf17 |
| canonicalize.py | e3b0affafba7748c3288c134c1cfd01e74c00deef946225713ab58bc7843404d |
| train_fsl105_v2_aug.py | b03d64c3e21cd0fef5012fabb91084b50182c62ce7635f80effae5815e51b271 |
| finetune_signer.py | a8d8ce33a44d16bb8fca7a00d716143895356cb532d14e46d4980a2cccb5b1a8 |
| extract_fsl105_v2.py | c0e9b5c99039e41617447efc9675e1f2205c103da000b6e239c0206a139dcb6e |
| Sorted held-out indices (int64 LE) | 4286a51bcd83aec93774740d6ea1d032f477541b1fd271b7b845f584071482eb |
| Device dump sidecars (all 1,044, I2) | in `q1_inventory.json`. Three were checked manually: 9b9675c3…, b434e5b9…, ef772214… |

## Verification

- Q5 was computed twice and the score matrices are byte-identical.
- Three dumps (me_back #000, sessionB #129, spotE #201) were read with `struct`. They are byte-equal to both the Q1 reader and `finetune_signer`'s `np.fromfile`, and their I2 hashes match `sha256sum`.
- All reported SHA-256 values were recomputed (table above). The held-out index hash was recomputed independently with Windows Python from `q5_split.json`.
- The repository was searched for files and `__pycache__` folders modified after 06:43 UTC (excluding `.git`): none.
- `.git`: `FETCH_HEAD` and `objects/` mtimes changed at 15:00:02 +08. I ran no fetch; this is probably the editor's auto-fetch. `.git/index` was unchanged.
- `git status --short` is identical at start and end: ` M ml_pipeline/models/train_fsl105_unroll.py`, `?? "Claude outputs/"`, `?? docs/user-manual/USER_MANUAL_v1.0.0_landscape.docx`.

## External writes (outside the repo)

- The scratch folder above: 12 scripts plus `q1_inventory.json`, `q2_result.json`, `q5_split.json`, `q5_test_scores.npz`, `q6_results.json`, and this report.
- `C:\Users\Dan\AppData\Local\Temp\wslver.sh`, from a first Git Bash attempt.
- WSL `/tmp/e1_mpl/fontlist-v390.json`, the matplotlib font cache created by the MediaPipe import during the version check.
- `~/.keras` was unchanged (keras.json dated 2026-03-17).

## Commands run

**Read-only commands:**
- `git status`, `git log`, `git diff`, `git show`, `git ls-files`, `git check-ignore`, `git rev-parse`
- `sha256sum`, `stat`, `ls`, `find`, `grep`, `wc`, `head`, `tail`, `sed -n`, `cat`, `file`, `od`
- Version probes in both Python environments
- `wsl -l -v`
- Reads of every cited file

**Scratch-writing commands (all output in the scratch folder):**
- `run.sh q1_inventory.py` → q1_inventory.json
- `q2_adapt_inputs.py` → q2_result.json
- `q3_cliprez.py` (no output file)
- `q3q4_stats.py` (no output file)
- `q5_eval.py` → q5_split.json, q5_test_scores.npz
- `q7_roundtrip.py` (no output file)
- `q6_synthetic.py` → q6_results.json
- `q3_augjoint.py` (no output file)
- `q4_srcframes.py` (no output file)
- `verify_dumps.py` (no output file)
- `wslver.sh` (no output file)

## Appendix: full text of every scratch script

### run.sh

```bash
#!/bin/bash
# Runs a scratch script read-only against the repo. Usage: run.sh <script.py> [args]
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/tmp/e1_mpl
export TF_CPP_MIN_LOG_LEVEL=2
export CUDA_VISIBLE_DEVICES=""
SCR=/mnt/c/Users/Dan/AppData/Local/Temp/claude/35f9dbe424ef2e84/df340124-9ad9-40eb-86fc-72f80136600b/scratchpad/e1_stage1
cd "$SCR" || exit 1
exec ~/fsl_env/bin/python -B "$@"

```

### wslver.sh

```bash
for p in ~/fsl_env/bin/python ~/enhance-env/bin/python; do
  echo "== $p"
  [ -x "$p" ] || { echo missing; continue; }
  "$p" -B -c "import sys; print('python', sys.version.split()[0])"
  for m in numpy sklearn tensorflow mediapipe; do "$p" -B -c "import $m; print('$m', $m.__version__)" 2>&1 | tail -1; done
done

```

### q1_inventory.py

```python
"""Q1: device dump inventory and identity. Reads the repo only; writes q1_*.json/npz to scratch."""
import os, json, glob, hashlib, collections
import numpy as np

REPO = "/mnt/e/Thesis/Siklab-kumpas"
DEV = os.path.join(REPO, "ml_pipeline/data/device")
OUT = os.path.dirname(os.path.abspath(__file__))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canon_json(obj):
    # sorted keys, compact separators; floats via Python repr (shortest round-trip
    # of the parsed double, so no precision is lost or invented)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=True)


records, failures = [], []
key_sets = collections.Counter()
for jf in sorted(glob.glob(os.path.join(DEV, "*", "tensor_dumps", "*.json"))):
    rel = os.path.relpath(jf, REPO)
    raw = open(jf, "rb").read()
    try:
        j = json.loads(raw.decode("utf-8"))
    except Exception as e:
        failures.append((rel, f"json parse: {e}")); continue
    key_sets[tuple(sorted(j.keys()))] += 1
    if "sequence" in j:
        fmt = "inline"
        arr = np.array(j["sequence"], dtype=np.float32)
        payload = arr.astype("<f4").tobytes()
        binrel = None
    elif "bin" in j:
        fmt = "sidecar"
        bp = os.path.join(os.path.dirname(jf), j["bin"])
        if not os.path.exists(bp):
            failures.append((rel, f"sidecar missing: {j['bin']}")); continue
        payload = open(bp, "rb").read()
        need = int(j["rows"]) * int(j["cols"]) * 4
        if len(payload) != need:
            failures.append((rel, f"sidecar size {len(payload)} != rows*cols*4 {need}")); continue
        arr = np.frombuffer(payload, dtype="<f4").reshape(int(j["rows"]), int(j["cols"]))
        binrel = os.path.relpath(bp, REPO)
    else:
        failures.append((rel, "neither sequence nor bin")); continue
    if not np.all(np.isfinite(arr)):
        failures.append((rel, "non-finite values")); continue
    i1 = sha(raw)
    i2 = sha(payload)
    i3 = sha((i1 + i2).encode())
    meta = dict(j)
    meta.pop("sequence", None)
    if "bin" in meta:
        meta["bin"] = "sha256:" + i2      # replaced, not dropped
    i4 = sha((canon_json(meta) + "|" + i2).encode())
    records.append(dict(path=rel, bin=binrel, folder=rel.split("/")[3], fmt=fmt,
                        base=os.path.basename(jf), I1=i1, I2=i2, I3=i3, I4=i4,
                        meta=meta, shape=list(arr.shape)))

print(f"JSON files: {len(records) + len(failures)}  valid: {len(records)}  failures: {len(failures)}")
for f in failures:
    print("  FAIL", f)
print("formats:", collections.Counter(r["fmt"] for r in records))
print("shapes:", collections.Counter(tuple(r["shape"]) for r in records))
print("key sets:")
for k, n in key_sets.items():
    print(f"  {n:5d}  {k}")
print("per folder:", dict(collections.Counter(r["folder"] for r in records)))
print("modes:", collections.Counter(r["meta"].get("mode") for r in records))
for fld in ("mirror", "hand_block", "canvas_w", "canvas_h", "rows", "cols"):
    print(f"{fld}:", collections.Counter(str(r["meta"].get(fld)) for r in records))

groups_by = {}
for lvl in ("I1", "I2", "I3", "I4"):
    g = collections.defaultdict(list)
    for r in records:
        g[r[lvl]].append(r["path"])
    dup = {k: v for k, v in g.items() if len(v) > 1}
    n_dup_records = sum(len(v) for v in dup.values())
    print(f"{lvl}: total {len(records)}  unique {len(g)}  records in dup groups {n_dup_records}"
          f"  surplus copies {n_dup_records - len(dup)}  dup groups {len(dup)}"
          f"  group sizes {dict(collections.Counter(len(v) for v in dup.values()))}")
    groups_by[lvl] = dup

# folder-pair pattern of duplicate groups
pat = collections.Counter(tuple(sorted(set(p.split('/')[3] for p in v))) for v in groups_by["I2"].values())
print("I2 dup groups by folder set:", dict(pat))
same_base = sum(1 for v in groups_by["I2"].values() if len(set(os.path.basename(p) for p in v)) == 1)
print(f"I2 dup groups whose JSON basenames are identical: {same_base}/{len(groups_by['I2'])}")
within = [v for v in groups_by["I2"].values() if len(set(p.split('/')[3] for p in v)) == 1]
print(f"I2 dup groups entirely within one folder: {len(within)}")

# discrepancies between levels
by_path = {r["path"]: r for r in records}
same_i2_diff_i4 = [v for v in groups_by["I2"].values() if len({by_path[p]["I4"] for p in v}) > 1]
same_i4_diff_i1 = [v for v in groups_by["I4"].values() if len({by_path[p]["I1"] for p in v}) > 1]
print(f"same I2, different I4 (same tensor, different metadata): {len(same_i2_diff_i4)} groups")
for v in same_i2_diff_i4[:50]:
    ms = [by_path[p]["meta"] for p in v]
    keys = sorted(set().union(*ms))
    diff = {k: [m.get(k) for m in ms] for k in keys if len({json.dumps(m.get(k)) for m in ms}) > 1}
    print("   ", v, diff)
print(f"same I4, different I1 (formatting-only JSON diffs): {len(same_i4_diff_i1)} groups")
for v in same_i4_diff_i1[:20]:
    print("   ", v)
# also: same I1 but different I2 (same JSON, different sidecar)
same_i1_diff_i2 = [v for v in groups_by["I1"].values() if len({by_path[p]["I2"] for p in v}) > 1]
print(f"same I1, different I2: {len(same_i1_diff_i2)} groups")

# populations
P_payload = collections.OrderedDict()
for r in records:
    P_payload.setdefault(r["I2"], []).append(r["path"])
P_record = collections.OrderedDict()
for r in records:
    P_record.setdefault(r["I4"], []).append(r["path"])
print(f"P-payload N = {len(P_payload)}   P-record N = {len(P_record)}")

json.dump(dict(records=records, failures=failures,
               dup_groups={k: list(v.values()) for k, v in groups_by.items()},
               P_payload=P_payload, P_record=P_record),
          open(os.path.join(OUT, "q1_inventory.json"), "w"), indent=1)
print("wrote q1_inventory.json (scratch)")

```

### q2_adapt_inputs.py

```python
"""Q2: reconstruct the device records finetune_signer.py consumed in the adapt56h run.

load_dumps and group_by_pauses are COPIED VERBATIM from
ml_pipeline/models/finetune_signer.py (importing that module would import
tensorflow, train_v3 and features_v3 at module level). Reads the repo only.
"""
import os, sys, glob, json, hashlib, itertools, collections
from datetime import datetime
import numpy as np

REPO = "/mnt/e/Thesis/Siklab-kumpas"
DEV = os.path.join(REPO, "ml_pipeline/data/device")
MODELS = os.path.join(REPO, "ml_pipeline/models")
OUT = os.path.dirname(os.path.abspath(__file__))


# ---- verbatim from finetune_signer.py (only the record tuple is extended with
# ---- the file path, appended LAST so sorting/grouping behaviour is unchanged)
def load_dumps(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            j = json.load(open(f, encoding="utf-8"))
            if "sequence" in j:
                seq = np.array(j["sequence"], dtype=np.float32)
            elif "bin" in j:
                binp = os.path.join(d, j["bin"])
                if not os.path.exists(binp):
                    continue
                seq = np.fromfile(binp, dtype=np.float32).reshape(
                    int(j["rows"]), int(j["cols"]))
            else:
                continue
            if seq.shape != (30, 226):
                continue
            stamp = os.path.basename(f).split("_", 2)[2].replace(".json", "")
            t = datetime.strptime(stamp[:19], "%Y-%m-%dT%H-%M-%S")
            out.append((t, seq, j.get("label"), f))
        except Exception:
            continue
    out.sort(key=lambda r: r[0])
    return out


def group_by_pauses(recs, gap_s=8.0):
    groups, cur = [], []
    for i, (t, seq, lab, f) in enumerate(recs):
        if cur and (t - recs[i - 1][0]).total_seconds() > gap_s:
            groups.append(cur)
            cur = []
        cur.append((seq, lab, f))
    if cur:
        groups.append(cur)
    return groups
# ---- end verbatim


inv = json.load(open(os.path.join(OUT, "q1_inventory.json")))
I2_of = {os.path.join(REPO, r["path"]): r["I2"] for r in inv["records"]}

# 1. which folders give the logged capture counts?
counts = {}
for d in sorted(glob.glob(os.path.join(DEV, "*", "tensor_dumps"))):
    counts[d.split("/")[-2]] = len(load_dumps(d))
print("load_dumps counts per folder:", counts)
want = [185, 100, 30, 21]
cands = [[k for k, v in counts.items() if v == w] for w in want]
print("folders matching logged counts 185/100/30/21:", cands)

# 2. group with candidate gaps; compare with the logged group structure
LOG_GROUPS = {   # from adapt56h.log: per session, sizes of accepted groups (None = SKIP)
    "A": [12, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, None, 10, None, 10, 10, 10],
    "C": [10, 10, 10, 10, 11, 11, 10, 10, 8, 10],
    "D": [10, 10, 10],
    "E": [4, 7, 10],
}
LOG_WORDS = ("HELLO GOOD MORNING AFTERNOON DAY HOW YOU ME FINE THANKYOU WATER PLEASE EAT "
             "HANDSOME SKIP WHY SKIP KNOW WE PHONE HELP YES SORRY PIZZA DRINK UPSET SMART "
             "MOTHER FATHER FAMILY KNOW WHY PHONE ME ME PLEASE").split()
assert len(LOG_WORDS) == 36
sess = dict(A="sessionA", C="sessionC", D="sessionD", E="sessionE")
recs = {k: load_dumps(os.path.join(DEV, v, "tensor_dumps")) for k, v in sess.items()}
gap_ok = {}
for k in "ACDE":
    ok = []
    for gap in [5, 6, 7, 8, 9, 10, 12, 14]:
        g = group_by_pauses(recs[k], gap)
        sizes = [len(x) for x in g]
        exp = LOG_GROUPS[k]
        match = len(sizes) == len(exp) and all(e is None or e == s for e, s in zip(exp, sizes))
        if match:
            ok.append(gap)
    gap_ok[k] = ok
    print(f"session {k}: gaps reproducing the logged group sizes: {ok}")
    g8 = group_by_pauses(recs[k], 8.0)
    print(f"   gap 8.0 sizes: {[len(x) for x in g8]}")

# 3. build Xd/yd exactly as main() does, using the logged words and the adapt8 label file
names = {}
for line in open(os.path.join(MODELS, "asl_v3_demo56adapt8_labels.txt"), encoding="utf-8"):
    p = line.rstrip("\n").split(",", 1)
    if len(p) == 2:
        names[p[1]] = int(p[0])
groups = []
for k in "ACDE":
    gap = 8.0 if 8.0 in gap_ok[k] else (gap_ok[k][0] if gap_ok[k] else 8.0)
    groups += group_by_pauses(recs[k], gap)
Xd, yd, fd = [], [], []
for gi, g in enumerate(groups):
    w = LOG_WORDS[gi]
    if w not in names:
        continue
    if LOG_GROUPS["ACDE"[0]] is None:
        pass
    for seq, _, f in g:
        Xd.append(seq); yd.append(names[w]); fd.append(f)
Xd = np.stack(Xd); yd = np.array(yd)
print(f"device examples before holdout: {len(yd)} across {len(set(yd))} words")

for hold in (0.25,):
    rs = np.random.default_rng(0)
    tr_idx, te_idx = [], []
    for c in np.unique(yd):
        idx = np.where(yd == c)[0]
        rs.shuffle(idx)
        k = max(1, int(round(len(idx) * hold)))
        te_idx += list(idx[:k])
        tr_idx += list(idx[k:])
    print(f"holdout {hold}: {len(tr_idx)} train + {len(te_idx)} held out")

# 4. identities on the consumed set
I2s = [I2_of[f] for f in fd]
print(f"consumed records {len(I2s)}, unique I2 {len(set(I2s))}")
tr_h = {I2s[i] for i in tr_idx}; te_h = {I2s[i] for i in te_idx}
print(f"I2 overlap train/held-out: {len(tr_h & te_h)}")
# do consumed payloads also exist in folders NOT used? (identity, not use)
all_dups = inv["dup_groups"]["I2"]
consumed_in_dup = sum(1 for g in all_dups for p in g if os.path.join(REPO, p) in set(fd))
print(f"consumed records that belong to any I2 duplicate group: {consumed_in_dup}")

# 5. near-duplicate check (A8): nearest-neighbour L2, held-out -> train, vs train -> train
F = Xd.reshape(len(Xd), -1).astype(np.float64)
tr = F[tr_idx]; te = F[te_idx]
def nn(a, b, same=False):
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    if same:
        np.fill_diagonal(d, np.inf)
    return d.min(1)
d_te = nn(te, tr); d_tr = nn(tr, tr, same=True)
print(f"NN L2 held-out->train: min {d_te.min():.4f} p5 {np.percentile(d_te,5):.4f} median {np.median(d_te):.4f}")
print(f"NN L2 train->train   : min {d_tr.min():.4f} p5 {np.percentile(d_tr,5):.4f} median {np.median(d_tr):.4f}")
print(f"held-out examples with NN distance < 1e-3: {(d_te < 1e-3).sum()}")

json.dump(dict(counts=counts, gap_ok=gap_ok, n=len(yd), train=len(tr_idx), held=len(te_idx),
               consumed=[os.path.relpath(f, REPO) for f in fd]),
          open(os.path.join(OUT, "q2_result.json"), "w"), indent=1)

```

### q3_cliprez.py

```python
"""Q3 helper: resolution / fps / frame count of FSL-105 source clips (read-only via cv2)."""
import os, glob, collections, cv2
R = "/mnt/e/Thesis/Siklab-kumpas/ml_pipeline/data/raw/fsl_105/fsl_105_dataset/clips"
vids = sorted(p for p in glob.glob(os.path.join(R, "*", "*")) if p.lower().endswith((".mov", ".mp4")))
print("clips:", len(vids))
c = collections.Counter(); fps = collections.Counter()
for p in vids:
    cap = cv2.VideoCapture(p)
    c[(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))] += 1
    fps[round(cap.get(cv2.CAP_PROP_FPS))] += 1
    cap.release()
print("resolutions:", dict(c)); print("fps:", dict(fps))

```

### q3q4_stats.py

```python
"""Q3/Q4: framing, capture-rate and chirality distributions.

FSL training tensors (X.npy, X_canon.npy) vs ASL device dumps (P-payload / P-record from q1).
hand_chirality is imported from ml_pipeline/preprocessing/canonicalize.py (read first: module
level only imports numpy and defines functions; the writer is under __main__ and is not run).
Reads the repo only.
"""
import os, sys, json, collections
import numpy as np

REPO = "/mnt/e/Thesis/Siklab-kumpas"
sys.path.insert(0, os.path.join(REPO, "ml_pipeline/preprocessing"))
from canonicalize import hand_chirality  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(REPO, "ml_pipeline/data/processed/fsl_105_v2")
X = np.load(os.path.join(D, "X.npy"), mmap_mode="r")
XC = np.load(os.path.join(D, "X_canon.npy"), mmap_mode="r")
y = np.load(os.path.join(D, "y.npy"))
inv = json.load(open(os.path.join(OUT, "q1_inventory.json")))
rec = {r["path"]: r for r in inv["records"]}

def load_payload(path):
    r = rec[path]
    return np.fromfile(os.path.join(REPO, r["bin"]), dtype="<f4").reshape(30, 226)

PP = [v[0] for v in inv["P_payload"].values()]     # representative path per unique payload
PR = [v[0] for v in inv["P_record"].values()]
DEVX = np.stack([load_payload(p) for p in PP])
print(f"FSL X {X.shape}  X_canon {XC.shape}  device P-payload {DEVX.shape}  P-record N={len(PR)}")

def q(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return "n=0"
    return (f"n={a.size}  median {np.median(a):.4f}  p5 {np.percentile(a,5):.4f}  "
            f"p95 {np.percentile(a,95):.4f}  min {a.min():.4f}  max {a.max():.4f}")

def shoulder(S):
    """S: (N,30,226). Per frame shoulder width & midpoint, pose-missing -> nan."""
    P = np.asarray(S[:, :, 126:226], dtype=np.float64).reshape(S.shape[0], S.shape[1], 25, 4)
    ls, rs = P[:, :, 11, :2], P[:, :, 12, :2]
    ok = np.any(ls != 0, -1) & np.any(rs != 0, -1)
    w = np.where(ok, np.hypot(*(ls - rs).transpose(2, 0, 1)), np.nan)
    mx = np.where(ok, (ls[..., 0] + rs[..., 0]) / 2, np.nan)
    my = np.where(ok, (ls[..., 1] + rs[..., 1]) / 2, np.nan)
    return w, mx, my, ok

print("\n=== Q3 framing: shoulder width (canvas-normalised, frames with both shoulders) ===")
for name, S in (("FSL X.npy", X), ("FSL X_canon.npy", XC), ("DEVICE P-payload", DEVX)):
    w, mx, my, ok = shoulder(S)
    print(f"{name:18s} pose-missing frames {np.mean(~ok)*100:.2f}%")
    print(f"   width per frame     {q(w)}")
    print(f"   width per sequence  {q(np.nanmedian(np.where(ok, w, np.nan), axis=1))}")
    print(f"   midpoint x          {q(mx)}")
    print(f"   midpoint y          {q(my)}")
assert np.array_equal(np.asarray(X[:, :, 126:]), np.asarray(XC[:, :, 126:])), "pose block differs X vs X_canon"
print("pose block X.npy == X_canon.npy: True")

# per folder device shoulder width (representative of each unique payload)
wdev, _, _, okd = shoulder(DEVX)
fold = [rec[p]["folder"] for p in PP]
print("device shoulder width per folder (frames, P-payload):")
for f in sorted(set(fold)):
    m = np.array([x == f for x in fold])
    print(f"   {f:10s} {q(wdev[m])}")

# hand span of the rh block (wrist-relative), single and two-hand frames
def rh_span(S):
    H = np.asarray(S[:, :, 63:126], dtype=np.float64).reshape(S.shape[0], S.shape[1], 21, 3)
    pres = np.any(H != 0, (-1, -2))
    sp = np.linalg.norm(H[..., :2] - H[..., :1, :2], axis=-1).max(-1)
    return np.where(pres, sp, np.nan)
print("\nrh-block hand span (wrist to farthest landmark, canvas-normalised):")
print(f"   FSL X_canon        {q(rh_span(XC))}")
print(f"   DEVICE P-payload   {q(rh_span(DEVX))}")

# augmentation reach for shoulder width (analytic: width scales by `scale`; frame_s for current code)
print("\n=== Q3.5 augmentation reach (Monte Carlo over FSL train-split per-sequence widths) ===")
from sklearn.model_selection import train_test_split
idx = np.arange(len(y))
tr, tmp = train_test_split(idx, test_size=0.3, random_state=42, stratify=y)
wseq = np.nanmedian(shoulder(XC)[0], axis=1)[tr]
rng = np.random.default_rng(0)
M = 200000
base = rng.choice(wseq, M)
sc = rng.uniform(0.8, 3.0, M)
fr = rng.uniform(0.92, 1.08, M)
old = base * sc                 # c347925 (_augment_one(seq)): pose scaled by `scale` about centroid
cur = base * sc * fr            # current defaults (= FSL_AUG): plus frame_s about canvas centre
dev_seq = np.nanmedian(np.where(okd, wdev, np.nan), axis=1)
lo, hi = np.nanpercentile(dev_seq, 5), np.nanpercentile(dev_seq, 95)
print(f"device per-sequence width p5..p95: {lo:.4f}..{hi:.4f}  median {np.nanmedian(dev_seq):.4f}")
for name, a in (("clean training", wseq), ("aug c347925", old), ("aug current", cur)):
    inband = np.mean((a >= lo) & (a <= hi)) * 100
    print(f"   {name:15s} {q(a)}   in device p5-p95 band: {inband:.1f}%")
print("   (the training set is 1 clean + 3 augmented copies per clip; per-copy `scale` ~ U(0.8, 3.0))")

print("\n=== Q4.1 distinct frames per sequence (consecutive-unique rows) ===")
def distinct(S):
    S = np.asarray(S)
    ch = np.any(S[:, 1:] != S[:, :-1], axis=2)
    return 1 + ch.sum(1)
print(f"FSL X.npy           {q(distinct(X))}")
print(f"FSL X_canon.npy     {q(distinct(XC))}")
print(f"DEVICE P-payload    {q(distinct(DEVX))}")
print("   device distinct-frame histogram:", dict(sorted(collections.Counter(distinct(DEVX).tolist()).items())))
for fld in ("raw_frames", "span_ms", "fps"):
    vals = [rec[p]["meta"].get(fld) for p in PR]
    vals = [v for v in vals if v is not None]
    print(f"DEVICE P-record {fld:10s} {q(vals)}")
rf = np.array([rec[p]["meta"]["raw_frames"] for p in PP]); dd = distinct(DEVX)
print(f"   P-payload: distinct == min(raw_frames,30): {np.mean(dd == np.minimum(rf, 30))*100:.1f}%  "
      f"distinct < min(raw,30): {np.mean(dd < np.minimum(rf, 30))*100:.1f}%")
# training temporal augmentation, as applied
print("augmentation temporal: c347925 keeps frames with P(keep)=1-U(0.1,0.4) of 30 (>=6) w.p. 0.7;"
      " current keeps n~U{18..27} w.p. 0.7")
rng = np.random.default_rng(1)
ks = []
for _ in range(100000):
    if rng.random() < 0.7:
        keep = np.where(rng.random(30) > rng.uniform(0.1, 0.4))[0]
        ks.append(len(keep) if len(keep) >= 6 else 30)
    else:
        ks.append(30)
ks = np.array(ks)
print(f"   c347925 distinct-frame distribution (augmented copies): {q(ks)}  P(<=8)={np.mean(ks<=8)*100:.3f}%")

print("\n=== Q4.2 chirality of the rh block on single-hand frames ===")
def single_mask(S):
    S = np.asarray(S)
    L = S[:, :, 0:63].reshape(S.shape[0], S.shape[1], 21, 3)
    R = S[:, :, 63:126].reshape(S.shape[0], S.shape[1], 21, 3)
    l_real = (L.max(2) - L.min(2)).max(-1) > 1e-6     # lh has spatial extent -> real hand
    r_pres = np.any(R != 0, (-1, -2))
    return r_pres & ~l_real, r_pres & l_real
for name, S in (("FSL X_canon", XC), ("DEVICE P-payload", DEVX)):
    S = np.asarray(S)
    one, two = single_mask(S)
    ch = collections.Counter(hand_chirality(S[i, t, 63:126]) for i, t in zip(*np.where(one)))
    tot = sum(ch.values())
    print(f"{name:18s} single-hand frames {tot}  two-hand frames {two.sum()}  "
          + "  ".join(f"{k:+d}: {v} ({v/tot*100:.1f}%)" for k, v in sorted(ch.items())))
# training: chirality by ORIGINAL block (label) in X.npy, single-hand frames
Xa = np.asarray(X)
L = Xa[:, :, 0:63].reshape(*Xa.shape[:2], 21, 3); R = Xa[:, :, 63:126].reshape(*Xa.shape[:2], 21, 3)
l_real = (L.max(2) - L.min(2)).max(-1) > 1e-6
r_pres = np.any(R != 0, (-1, -2))
for nm, m, blk in (("X.npy rh-only ('Right' label)", r_pres & ~l_real, slice(63, 126)),
                   ("X.npy lh-only ('Left' label)", l_real & ~r_pres, slice(0, 63))):
    ch = collections.Counter(hand_chirality(Xa[i, t, blk]) for i, t in zip(*np.where(m)))
    tot = sum(ch.values())
    print(f"{nm:32s} frames {tot}  " + "  ".join(f"{k:+d}: {v} ({v/max(tot,1)*100:.1f}%)" for k, v in sorted(ch.items())))
print(f"X.npy two-hand frames {(l_real & r_pres).sum()}  no-hand frames {(~l_real & ~r_pres).sum()}")

```

### q5_eval.py

```python
"""Q5: offline FSL-105 evaluation identity + evaluation of the deployed artifact.

Identity checks run first; evaluation only if they pass. Reads the repo only;
writes q5_*.npz/json to scratch. Split reproduced from train_fsl105_v2_aug.py main()
(two train_test_split calls, parameters as written).
"""
import os, sys, json, hashlib, collections, csv, glob
import numpy as np

REPO = "/mnt/e/Thesis/Siklab-kumpas"
OUT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(REPO, "ml_pipeline/data/processed/fsl_105_v2")
DEPLOYED = os.path.join(REPO, "flutter_app/assets/models/fsl105_v2canon.tflite")
PIPECOPY = os.path.join(REPO, "ml_pipeline/models/fsl105_v2canon.tflite")
LABELS = os.path.join(REPO, "flutter_app/assets/labels/fsl105_labels.txt")
LABELS_CSV = os.path.join(REPO, "ml_pipeline/data/raw/fsl_105/fsl_105_dataset/labels.csv")
GATE = 0.6   # inference_service.dart confidenceThreshold (FSL words)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


print("=== 1. source tensors ===")
for f in ("X_canon.npy", "y_canon.npy", "X.npy", "y.npy"):
    p = os.path.join(D, f)
    a = np.load(p, mmap_mode="r")
    print(f"{f:12s} sha256 {sha_file(p)}  shape {a.shape}  dtype {a.dtype}")
X = np.load(os.path.join(D, "X_canon.npy")).astype(np.float32)   # as main() loads it
y = np.load(os.path.join(D, "y_canon.npy"))
y_raw = np.load(os.path.join(D, "y.npy"))
print("y_canon == y.npy:", np.array_equal(y, y_raw))
print("classes:", len(np.unique(y)), " min/max id:", y.min(), y.max())

print("\n=== 2. index selection ===")
from sklearn.model_selection import train_test_split
import sklearn
idx = np.arange(len(y))
# same call signature as main() but on indices, so the selected rows are identifiable
i_tr, i_tmp, y_tr, y_tmp = train_test_split(idx, y, test_size=0.3, random_state=42, stratify=y)
i_va, i_te, y_va, y_te = train_test_split(i_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)
# cross-check: splitting X directly gives the same rows
Xtr2, Xtmp2, _, _ = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
Xva2, Xte2, _, yte2 = train_test_split(Xtmp2, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)
assert np.array_equal(Xte2, X[i_te]) and np.array_equal(yte2, y[i_te])
print(f"sklearn {sklearn.__version__}: train {len(i_tr)} val {len(i_va)} test {len(i_te)}  "
      f"unique test idx {len(set(i_te.tolist()))}")
print("overlaps tr/va/te:", len(set(i_tr) & set(i_va)), len(set(i_tr) & set(i_te)), len(set(i_va) & set(i_te)))
print("test class-count histogram (count -> n classes):",
      dict(sorted(collections.Counter(collections.Counter(y[i_te].tolist()).values()).items())))
print("sha256(sorted test idx, int64 LE):", hashlib.sha256(np.sort(i_te).astype("<i8").tobytes()).hexdigest())
man = [p for p in glob.glob(os.path.join(REPO, "ml_pipeline", "**", "*"), recursive=True)
       if any(k in os.path.basename(p).lower() for k in ("split", "manifest", "indices", "test_idx"))
       and "fsl" in p.lower()]
print("candidate FSL split manifests on disk:", man)

print("\n=== 3. model artifacts ===")
import tensorflow as tf
print("tensorflow", tf.__version__, " numpy", np.__version__)
for p in (DEPLOYED, PIPECOPY):
    st = os.stat(p)
    print(f"{os.path.relpath(p, REPO)}  sha256 {sha_file(p)}  size {st.st_size}")
def make(p):
    it = tf.lite.Interpreter(model_path=p, num_threads=1)
    it.allocate_tensors()
    return it
it = make(DEPLOYED)
ind, outd = it.get_input_details(), it.get_output_details()
print("input :", [(d["name"], d["shape"].tolist(), d["dtype"].__name__) for d in ind])
print("output:", [(d["name"], d["shape"].tolist(), d["dtype"].__name__) for d in outd])
it2 = make(PIPECOPY)
print("pipeline copy input/output:", it2.get_input_details()[0]["shape"].tolist(),
      it2.get_output_details()[0]["shape"].tolist())

print("\n=== 4. class mapping ===")
app = []
for line in open(LABELS, encoding="utf-8").read().strip().split("\n"):
    parts = line.split(",")
    app.append((int(parts[0]), ",".join(parts[1:]).strip()))     # _loadLabels keeps parts[1:]
print("app label rows:", len(app), " ids contiguous 0..104:", [i for i, _ in app] == list(range(105)))
ds = {}
with open(LABELS_CSV, encoding="utf-8-sig") as f:
    rd = csv.reader(f)
    hdr = next(rd)
    for r in rd:
        if len(r) >= 2:
            ds[int(r[0])] = r[1].strip()
print("labels.csv header:", hdr, " rows:", len(ds))
diffs = [(i, a, ds.get(i)) for i, a in app if ds.get(i) != a]
print("app label vs labels.csv differences (id, app, csv):", diffs if diffs else "none")
casefold = [(i, a, ds.get(i)) for i, a in app if (ds.get(i) or "").upper() != a.upper()]
print("differences ignoring case:", casefold if casefold else "none")
print("output width == label rows == n classes:", outd[0]["shape"][-1], len(app), len(np.unique(y)))
NAMES = [a for _, a in app]

print("\n=== 5/6. evaluation of the DEPLOYED artifact (twice) ===")
def run_all(itp, Xs):
    i0, o0 = itp.get_input_details()[0]["index"], itp.get_output_details()[0]["index"]
    out = np.zeros((len(Xs), 105), np.float32)
    for k in range(len(Xs)):
        itp.set_tensor(i0, Xs[k:k + 1].astype(np.float32))
        itp.invoke()
        out[k] = itp.get_tensor(o0)[0]
    return out
Xte, yte = X[i_te], y[i_te]
P1 = run_all(make(DEPLOYED), Xte)
P2 = run_all(make(DEPLOYED), Xte)
print("run1 == run2 bytewise:", P1.tobytes() == P2.tobytes(),
      " sha256 run1 scores:", hashlib.sha256(P1.tobytes()).hexdigest()[:16])

def report(P, yt, tag):
    pred = P.argmax(1); conf = P.max(1)
    corr = pred == yt
    acc = (corr.sum(), len(yt))
    acc_m = conf >= GATE
    print(f"[{tag}] top-1 {corr.mean()*100:.2f}% ({corr.sum()}/{len(yt)})")
    print(f"[{tag}] coverage at gate {GATE}: {acc_m.mean()*100:.2f}% ({acc_m.sum()}/{len(yt)});"
          f" accuracy among accepted {corr[acc_m].mean()*100:.2f}% ({corr[acc_m].sum()}/{acc_m.sum()});"
          f" correct AND accepted {np.mean(corr & acc_m)*100:.2f}% ({(corr & acc_m).sum()}/{len(yt)})")
    rec = {}
    for c in np.unique(yt):
        m = yt == c
        rec[int(c)] = (int(corr[m].sum()), int(m.sum()))
    per = sorted(rec.items(), key=lambda kv: kv[1][0] / kv[1][1])
    macro = np.mean([a / b for a, b in rec.values()]) * 100
    print(f"[{tag}] macro recall {macro:.2f}%  classes at 100%: {sum(1 for a,b in rec.values() if a==b)}/{len(rec)}")
    print(f"[{tag}] weakest classes:", ", ".join(f"{NAMES[c]} {a}/{b}" for c, (a, b) in per[:12] if a < b))
    conf_pairs = collections.Counter((NAMES[t], NAMES[p]) for t, p in zip(yt, pred) if t != p)
    print(f"[{tag}] top confusions:", ", ".join(f"{t}->{p} x{n}" for (t, p), n in conf_pairs.most_common(10)))
    return pred, conf
pred, conf = report(P1, yte, "deployed, test split")
np.savez(os.path.join(OUT, "q5_test_scores.npz"), idx=i_te, y=yte, P=P1)
json.dump(dict(i_tr=i_tr.tolist(), i_va=i_va.tolist(), i_te=i_te.tolist()),
          open(os.path.join(OUT, "q5_split.json"), "w"))

# validation split, for completeness (it drove EarlyStopping/ModelCheckpoint)
Pv = run_all(make(DEPLOYED), X[i_va])
report(Pv, y[i_va], "deployed, val split")

```

### q7_roundtrip.py

```python
"""Q7: round-trip validity of canonicalise_dataset / denormalise_frame on stored tensors.

Imports canonicalize.py functions (module level is imports + defs only; __main__ not run).
Everything is computed in memory. Reads the repo only.
"""
import os, sys, collections
import numpy as np

REPO = "/mnt/e/Thesis/Siklab-kumpas"
sys.path.insert(0, os.path.join(REPO, "ml_pipeline/preprocessing"))
from canonicalize import canonicalise_dataset, canonicalise_frame, denormalise_frame  # noqa

D = os.path.join(REPO, "ml_pipeline/data/processed/fsl_105_v2")
X = np.load(os.path.join(D, "X.npy")).astype(np.float32)
XC = np.load(os.path.join(D, "X_canon.npy"))

print("=== 7.1 canonicalise_dataset(X.npy) vs stored X_canon.npy ===")
C = canonicalise_dataset(X)
d = np.abs(C.astype(np.float64) - XC.astype(np.float64))
fr = np.any(C != XC, axis=2)
print(f"max abs diff {d.max():.3e}   frames differing (any element) {fr.sum()} / {fr.size}   "
      f"bitwise identical: {np.array_equal(C.astype(np.float32), XC)}")


def extent(b):
    p = b.reshape(21, 3)
    return (p.max(0) - p.min(0)).max()


def category(v):
    lh, rh = v[0:63], v[63:126]
    l_real = extent(lh) > 1e-6
    r_pres = np.any(rh != 0)
    if l_real and r_pres:
        return "two hands"
    if r_pres:
        return "right only"
    if l_real:
        return "left only"
    return "no hands"


def renorm(v):
    """Extractor normalisation (extract_fsl105_v2.landmarks_for): subtract rh wrist."""
    v = v.copy()
    w = v[63:66].copy()
    if np.any(w != 0):
        v[0:63:3] -= w[0]; v[1:63:3] -= w[1]; v[2:63:3] -= w[2]
        v[63:126:3] -= w[0]; v[64:126:3] -= w[1]; v[65:126:3] -= w[2]
    return v


print("\n=== 7.2 denormalise_frame -> re-normalise, by category (stored X.npy frames) ===")
stats = collections.defaultdict(lambda: dict(n=0, changed=0, lh_zeroed=0, err=0.0, fail=0,
                                             abs_ok=0))
flat = X.reshape(-1, 226)
for v in flat:
    cat = category(v)
    s = stats[cat]
    s["n"] += 1
    dn = denormalise_frame(v)
    if not np.array_equal(dn, v):
        s["changed"] += 1
    if not np.any(dn[0:63] != 0):
        s["lh_zeroed"] += 1
    rt = renorm(dn)
    e = np.abs(rt.astype(np.float64) - v.astype(np.float64)).max()
    s["err"] = max(s["err"], e)
    if e > 1e-5:
        s["fail"] += 1
    # Did denormalise recover ABSOLUTE rh coordinates? For right-only frames the stored lh
    # block is -rh_wrist tiled, so the true absolute wrist is -lh[0:3].
    if cat == "right only":
        true_w = -v[0:3]
        if np.allclose(dn[63:66], true_w, atol=1e-6) and not np.any(dn[0:63] != 0):
            s["abs_ok"] += 1
for cat in ("two hands", "right only", "left only", "no hands"):
    s = stats[cat]
    if s["n"] == 0:
        print(f"{cat:11s} n=0"); continue
    print(f"{cat:11s} n={s['n']:6d}  denormalise changed frame: {s['changed']}  "
          f"lh block zero after denorm: {s['lh_zeroed']}  round-trip max err {s['err']:.2e}  "
          f"round-trip failures {s['fail']}"
          + (f"  absolute rh recovered: {s['abs_ok']}/{s['n']}" if cat == "right only" else ""))

print("\n=== 7.2b the right-only test inside denormalise_frame ===")
v = next(f for f in flat if category(f) == "right only")
off = -v[0:3]
print("stored lh[0:3] =", v[0:3], " off = -lh[0:3] =", off)
print("test compares v[LH] against tile(off); v[LH] equals tile(-off):",
      np.allclose(v[0:63], np.tile(-off, 21)), " equals tile(off):", np.allclose(v[0:63], np.tile(off, 21)))

print("\n=== 7.2c consequence for canonicalise_dataset: does canonicalising the NON-denormalised")
print("    right-only frame give the same result as canonicalising its true absolute form? ===")
mism = 0; n = 0
for f in flat:
    if category(f) != "right only":
        continue
    n += 1
    w = -f[0:3]
    absf = f.copy(); absf[0:63] = 0.0
    absf[63:126:3] += w[0]; absf[64:126:3] += w[1]; absf[65:126:3] += w[2]
    a = canonicalise_frame(absf); b = canonicalise_frame(denormalise_frame(f))
    if np.abs(a - b).max() > 1e-6:
        mism += 1
print(f"right-only frames: {n}, canonical result differs from the true-absolute path: {mism}")

```

### q6_synthetic.py

```python
"""Q6: SYNTHETIC sensitivity experiments on the Q5 held-out split, deployed artifact.

Q6.1 temporal (independent of Q7).
Q6.2/Q6.3 as prompted (denormalise_frame path) are SKIPPED because Q7 failed.
Design Z (SUBSTITUTE, separately labelled): direct whole-image zoom applied to the
canonical tensor, verified first to commute with canonicalise_frame on real frames.
Reads the repo only; nothing is written to the repo.
"""
import os, sys, json, collections, hashlib
import numpy as np

REPO = "/mnt/e/Thesis/Siklab-kumpas"
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO, "ml_pipeline/preprocessing"))
from canonicalize import canonicalise_frame  # noqa
import tensorflow as tf

D = os.path.join(REPO, "ml_pipeline/data/processed/fsl_105_v2")
X = np.load(os.path.join(D, "X.npy")).astype(np.float32)
XC = np.load(os.path.join(D, "X_canon.npy")).astype(np.float32)
y = np.load(os.path.join(D, "y_canon.npy"))
sp = json.load(open(os.path.join(OUT, "q5_split.json")))
i_te = np.array(sp["i_te"])
MODEL = os.path.join(REPO, "flutter_app/assets/models/fsl105_v2canon.tflite")
NAMES = [l.split(",", 1)[1].strip() for l in open(os.path.join(REPO, "flutter_app/assets/labels/fsl105_labels.txt"), encoding="utf-8").read().strip().split("\n")]
GATE = 0.6
DEV_MEDIAN_W = 0.3945            # q3q4: device P-payload per-frame median shoulder width
DEV_MID = np.array([0.5014, 0.6485])   # q3q4: device P-payload per-frame median shoulder midpoint


def rint_dart(x):                # Dart num.round(): half away from zero (x >= 0 here)
    return np.floor(np.asarray(x) + 0.5).astype(int)


def run(Xs):
    it = tf.lite.Interpreter(model_path=MODEL, num_threads=1); it.allocate_tensors()
    i0, o0 = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    P = np.zeros((len(Xs), 105), np.float32)
    for k in range(len(Xs)):
        it.set_tensor(i0, Xs[k:k + 1].astype(np.float32)); it.invoke(); P[k] = it.get_tensor(o0)[0]
    return P


def summarise(tag, P, yt, extra=""):
    pred, conf = P.argmax(1), P.max(1)
    c = pred == yt; a = conf >= GATE
    cp = collections.Counter((NAMES[t], NAMES[p]) for t, p in zip(yt, pred) if t != p)
    print(f"{tag:34s} acc {c.mean()*100:6.2f}% ({c.sum()}/{len(yt)})  cov {a.mean()*100:6.2f}% "
          f"({a.sum()})  acc|acc'd {(c[a].mean()*100 if a.any() else float('nan')):6.2f}% "
          f"({c[a].sum()}/{a.sum()})  shown {np.mean(c&a)*100:6.2f}% {extra}")
    print(f"{'':34s} top confusions: " + ", ".join(f"{t}->{p} x{n}" for (t, p), n in cp.most_common(6)))
    return dict(acc=[int(c.sum()), len(yt)], cov=int(a.sum()), acc_acc=[int(c[a].sum()), int(a.sum())])


Xte, yte = XC[i_te], y[i_te]
results = {}
print("=== baseline (deployed, clean held-out) ===")
results["baseline"] = summarise("clean", run(Xte), yte)

print("\n=== Q6.1 TEMPORAL (synthetic): pick k of 30 positions, stretch back with the Dart rule ===")
def temporal(S, k):
    if k >= 30:
        return S.copy()
    pick = rint_dart(29 * np.arange(k) / (k - 1))
    back = rint_dart((k - 1) * np.arange(30) / 29)
    return S[:, pick][:, back]
def distinct(S):
    return 1 + np.any(S[:, 1:] != S[:, :-1], axis=2).sum(1)
for k in (3, 4, 5, 6, 8, 10, 12, 30):
    T = temporal(Xte, k)
    results[f"temporal_k{k}"] = summarise(f"k={k}", run(T), yte, f"distinct mean {distinct(T).mean():.1f}")

print("\n=== Q6.2 / Q6.3 as prompted: SKIPPED (Q7: denormalise_frame never denormalises) ===")

print("\n=== DESIGN Z (substitute, separately labelled): direct zoom on canonical tensors ===")
def zoom_abs(v, s, c):
    """Zoom an ABSOLUTE (un-normalised) raw frame: hands and pose x,y about c; z * s."""
    v = v.copy()
    for base in (0, 63):
        b = v[base:base + 63].reshape(21, 3)
        if np.any(b != 0):
            b[:, 0] = c[0] + s * (b[:, 0] - c[0]); b[:, 1] = c[1] + s * (b[:, 1] - c[1]); b[:, 2] *= s
            v[base:base + 63] = b.reshape(-1)
    p = v[126:].reshape(25, 4)
    if np.any(p != 0):
        p[:, 0] = c[0] + s * (p[:, 0] - c[0]); p[:, 1] = c[1] + s * (p[:, 1] - c[1]); p[:, 2] *= s
        v[126:] = p.reshape(-1)
    return v
def extent(b):
    p = b.reshape(21, 3); return (p.max(0) - p.min(0)).max()
def zoom_canon(v, s, c):
    """Direct zoom on a canonical, rh-normalised frame (Design Z)."""
    v = v.copy()
    rh_pres = np.any(v[63:126] != 0)
    lh_real = extent(v[0:63]) > 1e-6
    if rh_pres and not lh_real:
        w = -v[0:3].astype(np.float64)                  # absolute rh wrist, from the -wrist encoding
        w2 = np.array([c[0] + s * (w[0] - c[0]), c[1] + s * (w[1] - c[1]), s * w[2]])
        v[63:126] = s * v[63:126]
        v[0:63] = np.tile(-w2, 21)
    elif rh_pres and lh_real:
        v[0:126] = s * v[0:126]                        # both blocks wrist-relative
    elif lh_real:                                       # cannot occur in canonical data
        raise ValueError("lh-only canonical frame")
    p = v[126:].reshape(25, 4)
    if np.any(p != 0):
        p[:, 0] = c[0] + s * (p[:, 0] - c[0]); p[:, 1] = c[1] + s * (p[:, 1] - c[1]); p[:, 2] *= s
        v[126:] = p.reshape(-1)
    return v.astype(np.float32)

# verification: zoom-then-canonicalise (true absolute path) == canonicalise-then-direct-zoom
s_t, c_t = 1.8, np.array([0.53, 0.43])
flat = X.reshape(-1, 226); flatc = XC.reshape(-1, 226)
rng = np.random.default_rng(7)
cats = collections.Counter(); errs = collections.defaultdict(float)
for i in rng.choice(len(flat), 6000, replace=False):
    v = flat[i].astype(np.float64)
    l_real = extent(v[0:63]) > 1e-6; r_pres = np.any(v[63:126] != 0)
    if l_real and not r_pres:
        cat, absf = "left only", v.copy()                  # stored lh-only frames are absolute
        assumed = [absf]
    elif r_pres and not l_real:
        w = -v[0:3]; absf = v.copy(); absf[0:63] = 0.0
        absf[63:126:3] += w[0]; absf[64:126:3] += w[1]; absf[65:126:3] += w[2]
        cat, assumed = "right only", [absf]
    else:
        # two hands: absolute rh wrist is not stored; the result must not depend on it
        cat, assumed = "two hands", []
        for w in (np.array([0.3, 0.6, 0.0]), np.array([0.7, 0.4, 0.0])):
            a = v.copy()
            a[0:126:3] += w[0]; a[1:126:3] += w[1]; a[2:126:3] += w[2]
            assumed.append(a)
    cats[cat] += 1
    B = zoom_canon(flatc[i], s_t, c_t).astype(np.float64)
    for a in assumed:
        A = canonicalise_frame(zoom_abs(a, s_t, c_t))
        errs[cat] = max(errs[cat], np.abs(A - B).max())
print("commutation check (6000 random stored frames):",
      {k: f"n={cats[k]} max|A-B|={errs[k]:.2e}" for k in cats})

w_te = np.hypot(Xte[:, :, 126 + 44] - Xte[:, :, 126 + 48], Xte[:, :, 126 + 45] - Xte[:, :, 126 + 49])
m_te = np.array([np.median((Xte[:, :, 126 + 44] + Xte[:, :, 126 + 48]) / 2),
                 np.median((Xte[:, :, 126 + 45] + Xte[:, :, 126 + 49]) / 2)])
s = DEV_MEDIAN_W / np.median(w_te)
c2 = (DEV_MID - s * m_te) / (1 - s)
print(f"held-out median shoulder width {np.median(w_te):.4f}, midpoint {m_te.round(4)};  s = {s:.4f}")
print(f"Z1 centre = canvas centre (0.5, 0.5);  Z2 centre solved so the median midpoint maps to the "
      f"device median {DEV_MID}: c = {c2.round(4)}")
for tag, c in (("Z1 zoom about (0.5,0.5)", np.array([0.5, 0.5])), ("Z2 zoom onto device midpoint", c2)):
    Z = np.stack([[zoom_canon(f, s, c) for f in seq] for seq in Xte])
    wz = np.hypot(Z[:, :, 126 + 44] - Z[:, :, 126 + 48], Z[:, :, 126 + 45] - Z[:, :, 126 + 49])
    mz = np.array([np.median((Z[:, :, 126 + 44] + Z[:, :, 126 + 48]) / 2), np.median((Z[:, :, 126 + 45] + Z[:, :, 126 + 49]) / 2)])
    wr = np.concatenate([Z[:, :, 126 + 60:126 + 62], Z[:, :, 126 + 64:126 + 66]], axis=2).reshape(-1, 2)
    out = np.mean(np.any((wr < 0) | (wr > 1), axis=1)) * 100
    results[tag] = summarise(tag, run(Z), yte, f"(width med {np.median(wz):.4f}, mid {mz.round(3)}, pose wrists outside canvas {out:.1f}%)")
    if tag.startswith("Z2"):
        Z2 = Z
print("\n=== DESIGN Z combined (substitute): Z2 framing + device-median distinct frames (k=10) ===")
results["Z2+k10"] = summarise("Z2 + k=10", run(temporal(Z2, 10)), yte)
results["Z2+k6"] = summarise("Z2 + k=6 (device p5)", run(temporal(Z2, 6)), yte)
json.dump(results, open(os.path.join(OUT, "q6_results.json"), "w"), indent=1)

```

### q3_augjoint.py

```python
"""Q3.5 / Q4.1 refinement: apply the augmentation actually recorded closest to the deployed
model (git c347925 _augment_one, copied verbatim below; module-level rng seeded 42 as in the
script) to the real FSL train split, and measure (a) the joint pose framing region and
(b) distinct-frame content. Also the current-code variant. Reads the repo only.
"""
import os, json
import numpy as np

REPO = "/mnt/e/Thesis/Siklab-kumpas"
OUT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(REPO, "ml_pipeline/data/processed/fsl_105_v2")
XC = np.load(os.path.join(D, "X_canon.npy")).astype(np.float32)
sp = json.load(open(os.path.join(OUT, "q5_split.json")))
Xtr = XC[np.array(sp["i_tr"])]
SEQ = 30
HAND = slice(0, 126)
POSE_XYZ = [126 + 4 * k + c for k in range(25) for c in (0, 1, 2)]
rng = np.random.default_rng(42)


# ---- verbatim: git show c347925:ml_pipeline/models/train_fsl105_v2_aug.py  _augment_one
def _augment_one_c347925(seq):
    s = seq.copy()
    live = np.any(s[:, HAND] != 0, axis=1)
    scale = rng.uniform(0.8, 3.0)
    theta = np.deg2rad(rng.uniform(-12, 12))
    tx, ty = rng.uniform(-0.05, 0.05, 2)
    ca, sa = np.cos(theta), np.sin(theta)
    for t in range(SEQ):
        if not live[t]:
            continue
        for base in (0, 63):
            blk = s[t, base:base + 63].reshape(21, 3)
            if not np.any(blk):
                continue
            anchor = blk[0].copy()
            off = blk - anchor
            off[:, :2] *= scale
            off[:, 2] *= scale
            x, y = off[:, 0].copy(), off[:, 1].copy()
            off[:, 0] = x * ca - y * sa
            off[:, 1] = x * sa + y * ca
            blk = anchor + off
            blk[:, 0] += tx
            blk[:, 1] += ty
            s[t, base:base + 63] = blk.reshape(-1)
    pose = s[:, POSE_XYZ].reshape(SEQ, 25, 3)
    nz = np.any(pose != 0, axis=(1, 2))
    if nz.any():
        centre = pose[nz].reshape(-1, 3).mean(axis=0)
        for t in range(SEQ):
            if not nz[t]:
                continue
            p = pose[t] - centre
            p[:, :2] *= scale
            p = p + centre
            p[:, 0] += tx
            p[:, 1] += ty
            pose[t] = p
        s[:, POSE_XYZ] = pose.reshape(SEQ, -1)
    noise = rng.normal(0, 0.004, size=s[:, HAND].shape)
    mask = (s[:, HAND] != 0)
    s[:, HAND] += noise * mask
    if rng.random() < 0.7:
        keep = np.where(rng.random(SEQ) > rng.uniform(0.1, 0.4))[0]
        if len(keep) >= 6:
            idx = np.linspace(0, len(keep) - 1, SEQ).round().astype(int)
            s = s[keep[idx]]
    return s.astype(np.float32)
# ---- end verbatim


A = np.stack([_augment_one_c347925(v) for _ in range(3) for v in Xtr])   # AUG_PER_SAMPLE = 3

def framing(S):
    w = np.hypot(S[:, :, 170] - S[:, :, 174], S[:, :, 171] - S[:, :, 175])
    mx = (S[:, :, 170] + S[:, :, 174]) / 2
    my = (S[:, :, 171] + S[:, :, 175]) / 2
    return np.median(w, 1), np.median(mx, 1), np.median(my, 1)

inv = json.load(open(os.path.join(OUT, "q1_inventory.json")))
rec = {r["path"]: r for r in inv["records"]}
DEV = np.stack([np.fromfile(os.path.join(REPO, rec[v[0]]["bin"]), dtype="<f4").reshape(30, 226)
                for v in inv["P_payload"].values()])
dw, dx, dy = framing(DEV)
band = lambda a: (np.percentile(a, 5), np.percentile(a, 95))
(bw0, bw1), (bx0, bx1), (by0, by1) = band(dw), band(dx), band(dy)
print(f"device per-sequence (P-payload, N={len(DEV)}) p5..p95: width {bw0:.3f}..{bw1:.3f}  "
      f"mid-x {bx0:.3f}..{bx1:.3f}  mid-y {by0:.3f}..{by1:.3f}")
for tag, S in (("clean train", Xtr), ("aug c347925 (3 copies)", A)):
    w, x, yy = framing(S)
    inw = (w >= bw0) & (w <= bw1)
    iny = (yy >= by0) & (yy <= by1)
    inx = (x >= bx0) & (x <= bx1)
    print(f"{tag:24s} N={len(S)}  width med {np.median(w):.3f} [{np.percentile(w,5):.3f},{np.percentile(w,95):.3f}]  "
          f"mid-y med {np.median(yy):.3f} [{np.percentile(yy,5):.3f},{np.percentile(yy,95):.3f}]")
    print(f"{'':24s} in device band: width {inw.mean()*100:.1f}%  mid-y {iny.mean()*100:.1f}%  "
          f"width AND mid-y {np.mean(inw & iny)*100:.2f}%  width AND mid-x AND mid-y {np.mean(inw & iny & inx)*100:.2f}%")
    if tag.startswith("aug"):
        sel = inw
        print(f"{'':24s} among width-matched copies (n={sel.sum()}): mid-y med {np.median(yy[sel]):.3f} "
              f"[{np.percentile(yy[sel],5):.3f},{np.percentile(yy[sel],95):.3f}]  vs device med {np.median(dy):.3f}")

def distinct(S):
    return 1 + np.any(S[:, 1:] != S[:, :-1], axis=2).sum(1)
dA = distinct(A); dC = distinct(Xtr); dD = distinct(DEV)
print(f"\ndistinct frames: clean train med {np.median(dC):.0f} [p5 {np.percentile(dC,5):.0f}, p95 {np.percentile(dC,95):.0f}]  "
      f"aug c347925 med {np.median(dA):.0f} [p5 {np.percentile(dA,5):.0f}, p95 {np.percentile(dA,95):.0f}], min {dA.min()}")
allT = np.concatenate([dC, dA])
for k in (6, 8, 10):
    print(f"  share of the full training set (clean + aug, N={len(allT)}) with <= {k} distinct frames: "
          f"{np.mean(allT <= k)*100:.2f}%   device P-payload: {np.mean(dD <= k)*100:.1f}%")

```

### q4_srcframes.py

```python
"""Q4.1 refinement: distinct SOURCE frames after the c347925 / current temporal augmentation,
counted on clean content (noise excluded). Temporal ops copied from the two script versions;
the RNG is independent of the spatial draws (same distribution). Reads the repo only."""
import os, json
import numpy as np
REPO = "/mnt/e/Thesis/Siklab-kumpas"; OUT = os.path.dirname(os.path.abspath(__file__))
XC = np.load(os.path.join(REPO, "ml_pipeline/data/processed/fsl_105_v2/X_canon.npy"))
Xtr = XC[np.array(json.load(open(os.path.join(OUT, "q5_split.json")))["i_tr"])]
SEQ = 30
def distinct(s): return 1 + int(np.any(s[1:] != s[:-1], axis=1).sum())
def old(s, rng):     # c347925
    if rng.random() < 0.7:
        keep = np.where(rng.random(SEQ) > rng.uniform(0.1, 0.4))[0]
        if len(keep) >= 6:
            idx = np.linspace(0, len(keep) - 1, SEQ).round().astype(int)
            s = s[keep[idx]]
    return s
def cur(s, rng):     # current defaults: keep_frames=(18,27), drop_prob=0.7
    if rng.random() < 0.7:
        n = int(rng.integers(18, 28))
        if n < SEQ:
            pick = np.linspace(0, SEQ - 1, n).round().astype(int)
            back = np.linspace(0, n - 1, SEQ).round().astype(int)
            s = s[pick][back]
    return s
rng = np.random.default_rng(42)
clean = np.array([distinct(s) for s in Xtr])
for name, f in (("c347925", old), ("current", cur)):
    d = np.array([distinct(f(s, rng)) for _ in range(3) for s in Xtr])
    allT = np.concatenate([clean, d])
    print(f"{name:8s} aug copies: median {np.median(d):.0f} p5 {np.percentile(d,5):.0f} p95 {np.percentile(d,95):.0f} min {d.min()}"
          + "".join(f" | <= {k}: {np.mean(allT <= k)*100:.2f}%" for k in (6, 8, 10)) + "  (share of clean+aug)")
print(f"clean    median {np.median(clean):.0f} p5 {np.percentile(clean,5):.0f} p95 {np.percentile(clean,95):.0f} min {clean.min()}")

```

### verify_dumps.py

```python
"""Verification: 3 device dumps read manually (struct, independent of numpy) vs the loaders' arrays."""
import os, json, struct, hashlib
import numpy as np
REPO = "/mnt/e/Thesis/Siklab-kumpas"; OUT = os.path.dirname(os.path.abspath(__file__))
inv = json.load(open(os.path.join(OUT, "q1_inventory.json")))
recs = inv["records"]
for r in (recs[0], recs[500], recs[-1]):
    raw = open(os.path.join(REPO, r["bin"]), "rb").read()
    manual = struct.unpack("<%df" % (len(raw) // 4), raw)
    a_q1 = np.frombuffer(raw, dtype="<f4").reshape(30, 226)                 # q1 loader
    a_ft = np.fromfile(os.path.join(REPO, r["bin"]), dtype=np.float32).reshape(30, 226)  # finetune_signer.load_dumps
    m = np.array(manual, dtype=np.float32).reshape(30, 226)
    print(r["path"], "bytes", len(raw),
          "| manual==q1 bytes:", m.tobytes() == a_q1.tobytes(),
          "| manual==load_dumps bytes:", m.tobytes() == a_ft.tobytes(),
          "| I2 recomputed matches:", hashlib.sha256(raw).hexdigest() == r["I2"],
          "| sha256:", r["I2"][:16])
import sys, sklearn, cv2, tensorflow as tf, mediapipe as mp
print("versions: python", sys.version.split()[0], "numpy", np.__version__, "sklearn", sklearn.__version__,
      "tensorflow", tf.__version__, "mediapipe", mp.__version__, "opencv", cv2.__version__)

```
