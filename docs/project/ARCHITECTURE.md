# Architecture: per-mode recognition pipeline contract

Purpose: what each recognition mode does to a camera frame before the model sees it, with the file and symbol for every stage.
Last updated: 2026-12-07
Source of truth / see also: the code itself (this file is an index into it). Product overview, setup and repo layout: [README.md](../../README.md). Accuracy figures: [EXPERIMENTS.md](EXPERIMENTS.md). Known defects and open hypotheses: [ISSUES.md](ISSUES.md).

Status tags: VERIFIED = read in the code or hashed by Role B on 2026-12-07. HISTORICAL = taken from an earlier report or comment, not re-checked. Line numbers are for the file versions hashed in section 5 and are a convenience; the symbol is the reference.

Paths used below:
- `MainActivity.kt` = `flutter_app/android/app/src/main/kotlin/com/siklabkumpas/siklab_kumpas/MainActivity.kt`
- `inference_service.dart` = `flutter_app/lib/services/inference_service.dart`

## 1. Modes

`enum SignMode { aslWords, letters, fslWords }` (`inference_service.dart:24`); the default is `aslWords` (`:367`). VERIFIED.

## 2. Pipeline, stage by stage

| # | Stage | ASL words | FSL words | FSL letters | File + symbol | Status |
|---|---|---|---|---|---|---|
| 1 | Camera input | `ResolutionPreset.medium`, YUV420, rotation = `CameraService.sensorOrientation` | same | same | `flutter_app/lib/services/camera_service.dart:54, 85-87` | VERIFIED |
| 2 | Dart to Kotlin call | Method channel `com.siklabkumpas/inference`, with `mirror`, `lettersMode`, `handBlock`, `debug` | same | same | `inference_service.dart` `processFrame` (`:816-832`); `MainActivity.kt` `CHANNEL` (`:34`) | VERIFIED |
| 3 | Upright and mirror | Rotate by `rotation`; mirror only if `mirror` is true. `effectiveMirror = isLettersMode && mirrorInput`, so words are never mirrored | same as ASL | mirrored when `mirrorInput` is true (default true) | `MainActivity.kt` `buildCanvas` (`:515-519`); `inference_service.dart` `effectiveMirror` (`:448`), `mirrorInput` (`:419`) | VERIFIED |
| 4 | Canvas, letterbox, signer crop | 480×360 canvas. If the previous frame's pose gave a shoulder width, crop the upright frame so that shoulder width / crop width = `TARGET_SHOULDER` (0.40), clamped to `[1.6 × shoulder px, frame width]`, smoothed by `CROP_SMOOTH` (0.15), biased upward by 12% of the crop width. Otherwise letterbox. After more than `CROP_GRACE_FRAMES` (3) lost frames the crop widens by `CROP_RELAX` (1.18) per frame back to the letterbox | identical to ASL (no mode test other than `lettersMode`) | Letterbox only: letters mode resets `signerShoulder` and `cropW` every frame | `MainActivity.kt` `CANVAS_W/H` (`:64-65`), `TARGET_SHOULDER` (`:125`), `buildCanvas` (`:503-642`), reset in `extractLandmarks` (`:923-931`) | VERIFIED |
| 5 | MediaPipe hands | `HandLandmarker`, `RunningMode.IMAGE`, 2 hands, detection / presence / tracking confidence 0.5, one full-canvas pass | same | Same landmarker, plus a hand re-crop: tracked rectangle (`cropFromRect`, re-acquired every `REACQUIRE_EVERY_N` = 6 frames) or `cropAroundHand` (`LETTER_TARGET_SPAN` = 0.67) | `MainActivity.kt` `initMediaPipe` (`:380-437`), `extractLandmarks` (`:811-855`) | VERIFIED |
| 6 | MediaPipe pose | `PoseLandmarker` (`pose_landmarker_full.task`), `RunningMode.VIDEO` via `detectForVideo`, confidences 0.5, run concurrently with hands; first 25 landmarks as x, y, z, visibility | same | not run; pose block stays zero | `MainActivity.kt` `detectPose` (`:193-222`), `extractLandmarks` (`:796-801, 921-950`) | VERIFIED |
| 7 | Delegate | GPU first, CPU fallback, chosen at init; the choice is not recorded anywhere | same | same | `MainActivity.kt` `initMediaPipe` (`:389`) | VERIFIED |
| 8 | Label-to-block mapping | `handBlock` = `wordHandBlock`, default `auto`: MediaPipe label "Left" goes to lh, "Right" to rh. `swap` inverts the label (UI toggle) | same | `letterHandBlock`, default `auto`; `left` / `right` pin one block | `MainActivity.kt` `extractLandmarks` (`:883-914`); `inference_service.dart` `activeHandBlock` (`:478-483`) | VERIFIED |
| 9 | Kotlin output | `DoubleArray(228)`: the 226 features plus two diagnostic slots (`[226]` hand extent in px, `[227]` hand-from-tracker flag). Dart trims to 226 | same | same; slot 226 is used to arm letter inference | `MainActivity.kt` (`:772, 977-983`); `inference_service.dart` (`:850-858`) | VERIFIED |
| 10 | Canonicalisation | `_canonicaliseHands`: two hands are ordered by wrist x (leftmost to lh); a single hand in lh is moved to rh and mirrored about its wrist; a single hand already in rh is left as is. The single-hand case is decided by block (so by MediaPipe's label), not by geometry | same | `_canonicaliseLetterHand`: geometric chirality (`_handChirality`), mirrored to one convention, placed in rh, lh zeroed | `inference_service.dart` (`:902-906, 1176-1260`) | VERIFIED |
| 11 | Normalisation | Subtract the rh wrist from indices 0–125 if the rh wrist is non-zero; no fallback. Pose (126–225) is never normalised and stays in canvas coordinates | same | same (pose block is zero) | `inference_service.dart` `processFrame` (`:912-922`) | VERIFIED |
| 12 | Buffering and segmentation | Frames with no hand are not buffered. A sign ends when hands are gone ≥ `wordEndSilenceMs` (800), or posture is below `postureExit` (−1.5) for `postureExitMs` (1000) after having been raised above `postureRaised` (−1.45), or the buffer spans `wordMaxDurationMs` (5000). Needs `wordMinFrames` (4) | same | none: single-frame model; inference is armed when the hand extent ≥ `minLetterExtentPx` (62) | `inference_service.dart` (`:262-297, 924-1000, 1071-1135`) | VERIFIED |
| 13 | Resampling to sequence length | 30 indices `round((n−1)·i/29)` over the buffer (nearest neighbour; Dart rounds half away from zero) | same | not applicable | `inference_service.dart` `_decideWord` (`:1376-1383`) | VERIFIED |
| 14 | Feature transform | `FeaturesV3.build(FeaturesV3.trimIdle(sequence))`, output width `FeaturesV3.dim` = 754 | none: the 30×226 tensor is the model input | none | `inference_service.dart` `_runWordInference` (`:1341-1343`); `flutter_app/lib/services/features_v3.dart` (`:23, 85, 117`) | VERIFIED |
| 15 | Model asset | `assets/models/asl_demo50.tflite` | `assets/models/fsl105_v2canon.tflite` | `assets/models/fsl_letters_canon.tflite`, input one 226-d frame, 26 outputs | `inference_service.dart` `initialize` (`:741-777`), `runLettersInference` (`:1487`) | VERIFIED |
| 16 | Confidence gate | `aslConfidenceThreshold` 0.35 | `confidenceThreshold` 0.6 | `_stableLetter`: `letterVotesRequired` (4) of `letterVoteWindow` (5) within `letterVoteMaxAgeMs` (1500) and mean confidence ≥ `letterConfidenceThreshold` (0.82) | `inference_service.dart` (`:55, 68-77, 136, 1403, 1448-1478`) | VERIFIED |
| 17 | Output | Label returned to the UI; phrase building and speech are downstream (see README) | same | letter appended to the spelled word | `inference_service.dart` `_decideWord` (`:1418-1430`) | VERIFIED |

Debug tensor dump (words modes only): when `dumpTensors` is true (default false, toggled in `recognition_view.dart:726-731`), `_dumpSequence` writes the 30×226 tensor before the feature transform and before the gate, as a `.f32` sidecar (float32, row-major) plus a JSON with 14 metadata keys (`inference_service.dart:517, 538-594, 1391-1394`). VERIFIED. It records the top-1 label and confidence only; see ISSUES F10.

## 3. Per-frame feature layout (226 values)

| Indices | Content | Notes | Status |
|---|---|---|---|
| 0–62 | lh block: 21 hand landmarks × (x, y, z) | After normalisation: relative to the rh wrist. If there is no left hand but a right hand, every landmark holds −(absolute rh wrist), not zero | VERIFIED (`MainActivity.kt:977`, `inference_service.dart:916-921`; the −wrist fill follows from subtracting from a zero block) |
| 63–125 | rh block: 21 hand landmarks × (x, y, z) | rh wrist (63–65) is the origin after normalisation | VERIFIED (`MainActivity.kt:978`) |
| 126–225 | pose: first 25 pose landmarks × (x, y, z, visibility) | Canvas-normalised absolute coordinates, never wrist-normalised. Shoulders are landmarks 11 and 12 (indices 170–171 and 174–175 for x, y). Visibility is every 4th value; NaN is replaced by 1 | VERIFIED (`MainActivity.kt:209-221, 955-956, 979`) |

Sequence shape for the word models: 30 × 226 (`sequenceLength`, `landmarkDim`, `inference_service.dart:53-54`). VERIFIED. Model input and output shapes read from the `.tflite` files themselves: FSL input [1, 30, 226] float32, output [1, 105] — HISTORICAL ([E1_stage1_report.md](E1_stage1_report.md), section A); the ASL and letters model shapes were not read from the artifacts in this session.

## 4. Python-side counterparts and parity tests

| Function | Python | Dart / Kotlin | Parity test | Status |
|---|---|---|---|---|
| FSL extraction (letterbox to 640×480, hands IMAGE / 2 hands, pose IMAGE, label "Left"→lh / "Right"→rh, rh-wrist normalisation, keep hand-present frames, resample to 30) | `ml_pipeline/preprocessing/extract_fsl105_v2.py` (`letterbox`, `landmarks_for`, `process_video`, options at `:221-228`) | `MainActivity.kt` `buildCanvas`, `extractLandmarks`; `inference_service.dart` `processFrame`, `_decideWord` | none | VERIFIED (no test found in `flutter_app/test/`) |
| Words canonicalisation | `ml_pipeline/preprocessing/canonicalize.py` `canonicalise_frame` | `inference_service.dart` `_canonicaliseHands` | none | VERIFIED |
| Letters canonicalisation | `canonicalize.py` `canonicalise_letter_frame`, `hand_chirality`, `mirror_block` | `inference_service.dart` `_canonicaliseLetterHand`, `_handChirality` | none | VERIFIED |
| ASL feature transform | `ml_pipeline/preprocessing/features_v3.py` `build`, `trim_idle` | `flutter_app/lib/services/features_v3.dart` `FeaturesV3.build`, `FeaturesV3.trimIdle` | `flutter_app/test/features_v3_test.dart` against `features_v3_golden.json` (tolerance 1e-5 for `trimIdle`, 1e-4 for `build`) | VERIFIED that the test exists and what it asserts; it was not run in this session |
| FSL training (random stratified clip split 70/15/15, `random_state=42`; augmentation on the training split only; LSTM 128 → LSTM 64, `unroll=True`; fp16 TFLite) | `ml_pipeline/models/train_fsl105_v2_aug.py` (`_augment_one`, `augment_set`, `build_model`, `main`) | not applicable | not applicable | VERIFIED for the script as it is now; the script version that trained the shipped model is not recorded (ISSUES F4) |
| Stored-tensor re-canonicalisation | `canonicalize.py` `denormalise_frame`, `canonicalise_dataset` | no device counterpart | none | VERIFIED that it exists; it has a defect (ISSUES F5) |

Known differences between the training path and the device path that this table makes visible (each is tracked in [ISSUES.md](ISSUES.md), none is established as a cause):
- Canvas 640×480 in extraction against 480×360 on device (same 4:3 aspect). VERIFIED.
- No signer crop in extraction; the crop runs on device in both words modes. VERIFIED.
- Pose in IMAGE mode in extraction, VIDEO mode on device. VERIFIED.
- Python MediaPipe package version at extraction time is not recorded; Android uses `com.google.mediapipe:tasks-vision:0.10.0` (`flutter_app/android/app/build.gradle.kts:95`). VERIFIED.

## 5. Assets actually loaded

`flutter_app/pubspec.yaml:46-50` bundles whole directories: `assets/models/`, `assets/labels/`, `assets/icons/`, `assets/avatar/clips/`. VERIFIED. Everything present in `assets/models/` at build time is packaged, whether the app loads it or not.

| Asset (under `flutter_app/assets/`) | Loaded by | SHA-256 | Same bytes as | Status |
|---|---|---|---|---|
| `models/fsl105_v2canon.tflite` | `Interpreter.fromAsset`, `inference_service.dart:741` | `95ad9179fe188536302cd3268380ce40527c447ea82e95c149bd3c5cdde7eccd` | `ml_pipeline/models/fsl105_v2canon.tflite` | VERIFIED |
| `models/fsl_letters_canon.tflite` | `Interpreter.fromAsset`, `:749` | `24ce5129c2106431ca727f6597267896c472b3b98ade07e737abe1feda7d0caa` | `ml_pipeline/models/fsl_letters_canon.tflite` | VERIFIED |
| `models/asl_demo50.tflite` | `Interpreter.fromAsset`, `:774` | `aeb4a86d656896a18a899e16340dd6cb8eec6929312b0e9a006ce56d6cfb1432` | `ml_pipeline/models/asl_v3_demo56adapt8.tflite` and `ml_pipeline/models/SHIPPED_adapt8.tflite` | VERIFIED |
| `models/hand_landmarker.task` | `copyAssetToFile`, `MainActivity.kt:383` | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` | `ml_pipeline/preprocessing/hand_landmarker.task` | VERIFIED |
| `models/pose_landmarker_full.task` | `copyAssetToFile`, `MainActivity.kt:384` | `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad` | `ml_pipeline/preprocessing/pose_landmarker_full.task` | VERIFIED |
| `labels/fsl105_labels.txt` | `_loadLabels`, `:779` | `69ad30cb9b2a062d2fd5bbbb34385896cfcfa2e162fcf75e0049deea663f22df` | — (105 rows) | VERIFIED |
| `labels/asl_demo50_labels.txt` | `_loadLabels`, `:780` | `ebdd9d3925cafdf40f3e195a1d7df4c77c0399392161f08e1cacd3b53e5fca0e` | Differs from `ml_pipeline/models/asl_v3_demo56adapt8_labels.txt` in one row (ISSUES I-012). 57 rows; the last is `56,` with an empty name | VERIFIED |
| `labels/fsl_letters_labels.txt` | `_loadLabels`, `:782` | `7378b18b8504cb2c56a084d1d260d084fe0fa321089e3e9535919efb51d9ddac` | — (26 rows) | VERIFIED |

Tracked by Git in `assets/models/` (`git ls-files`): the three `.tflite` files above, the two `.task` files and `vosk-model-small-en-us-0.15.zip`. VERIFIED.

Present locally in `assets/models/` but untracked (matched by the `*.tflite` rule at `.gitignore:21`) and not loaded by the app: `asl_525.tflite`, `asl_core200.tflite`, `asl_v4.tflite`, `asl_v5.tflite`, `fsl105.tflite`, `fsl105_v2.tflite`, `fsl_letters.tflite`. VERIFIED. A build from this working tree packages them; a build from a clean clone does not.

Tracked in `assets/labels/` but not loaded: `asl_525_labels.txt`, `asl_core200_labels.txt`, `asl_v4_labels.txt`, `asl_v5_labels.txt`. VERIFIED.

`_loadLabels` keeps a row only if it has a comma, and takes everything after the first comma, trimmed (`inference_service.dart:791-802`). VERIFIED. It calls `raw.trim()` first, so the trailing `56,` row of the ASL file becomes `56,` with an empty label and is kept as a 57th entry.

Source file hashes at the time of writing (to tell whether line numbers above are still valid): `MainActivity.kt` `3eab6b4ab26fb42da7e3acdc110340aed25e8c58173add01ffc8639f5419112c`; `inference_service.dart` `978a8a4eb85ff927159333ceb0cec9263b778f96f5a6a2fce0f60a449babbf17`; `canonicalize.py` `e3b0affafba7748c3288c134c1cfd01e74c00deef946225713ab58bc7843404d`; `extract_fsl105_v2.py` `c0e9b5c99039e41617447efc9675e1f2205c103da000b6e239c0206a139dcb6e`; `train_fsl105_v2_aug.py` `b03d64c3e21cd0fef5012fabb91084b50182c62ce7635f80effae5815e51b271`. VERIFIED. These equal the hashes recorded in the E1 report's provenance table, so the report's line references apply to the same file versions.
