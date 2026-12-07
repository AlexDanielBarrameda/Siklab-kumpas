---
name: siklab-ml-audit
description: Siklab-Kumpas ML audit checklist. Use when work involves dataset preparation or extraction, MediaPipe landmark generation, the per-frame feature representation, canonicalisation or normalisation, temporal sampling or segmentation, data augmentation, model training, model evaluation or reported metrics, TFLite conversion, label assets, or Android on-device inference. Do not use for UI, theming, avatar, speech-to-text, text-to-speech, or documentation-only work unless that work reports or changes an ML result.
---

# Siklab-Kumpas ML Audit — Version 1.0 (approved 2026-12-01)

A checklist for two recurring failure classes in this project: evaluation numbers that do not measure what they are quoted for, and training and on-device pipelines that silently diverge. This skill is a list of checks. It is NOT a workflow that authorises any action.

## 0. Permissions — read first

**This skill does not authorise any repository modification, command that changes project state, or Git operation.** Permission comes only from the user, per task, with an explicit scope. Project instructions (CLAUDE.md and the user's prompt) override this skill and every other skill.

### Role A — Independent QA and planning model (permanently read-only)
May: read code, docs, logs and artifacts; analyse datasets and evaluation methodology; run commands that are demonstrably read-only; report findings; recommend changes; write implementation prompts.
Must never: create or modify project files; add instrumentation, tests or scripts to the repo; change datasets, models or labels; run commands that write to the project tree or change Git state.
When a check needs new code (a reader, a golden test, extra logging), Role A writes it as a proposed task for Role B. It does not perform it.

### Role B — VS Code implementation model (modifies only with approval)
May modify files only inside a task and file scope the user has explicitly approved. Must: inspect before changing; stay in scope; ask before widening scope; run the relevant verification; report every changed file and the actual results; follow the project's Git restrictions (no stage, commit, push, merge, rebase, stash or branch change without explicit approval).

### Both roles
- A script that writes anything (np.save, open(..., "w"), model.save, converters, log files, caches) is not read-only. Read it before running it. Role A does not run it. Role B runs it only if the approved scope covers its outputs.
- Never alter ml_pipeline/data/, model artifacts, or label files without approval for that exact change.
- Do not recommend retraining or an architecture change until sections B and C have been checked for the failure in question.
- Read metric values from logs, outputs or recomputation, never from memory or from this file.
- Never raise a claim's status without new evidence.

## 1. Choose the sections that apply

| The work involves | Sections |
|---|---|
| A reported metric, split, cross-validation, results chapter | A |
| Extraction, features, canonicalisation, normalisation, augmentation | A6, B, C |
| Kotlin/Dart preprocessing, camera, crop, mirror, segmentation | B, C |
| A new or replaced model, label file, threshold or voting rule | D, plus A for its metric |
| A device-vs-offline disagreement | C, D |

State which sections were skipped and why.

## 2. Status vocabulary

Claims: VERIFIED (with evidence) · HISTORICAL (from an earlier run or report, not re-checked) · HYPOTHESIS · UNSUPPORTED · INCORRECT.
Decisions: PROPOSED · APPROVED · REJECTED · SUPERSEDED.

## A. Evaluation integrity

A1 Name the split type for every number: random clip split; official dataset split (e.g. FSL-105 train.csv / test.csv); signer-disjoint split; session-disjoint split; device-held-out evaluation; cross-validation (state k, stratification, grouping). A number with no split type is UNSUPPORTED.

A2 Unit of analysis. State what one sample is (clip, sign attempt, frame, window) and what an independent unit is (signer, session, recording). Samples from one signer or one session are not independent evidence of generalisation.

A3 Signer and session provenance. Do not conclude a dataset cannot support signer-disjoint evaluation just because one file lacks signer IDs. Check all accompanying metadata, filenames and folder structure, the dataset card, and the source paper before concluding. Record what was checked.

A4 Selection contamination. Determine whether the reported set was used for checkpoint selection (e.g. ModelCheckpoint, EarlyStopping on it), hyperparameter or augmentation tuning, or choosing between experiment runs. If so, it is a validation estimate, not an untouched final test estimate, and must be labelled that way.

A5 Reporting. Include correct predictions / denominator; per-class results and the main confusion pairs; macro and micro metrics where class sizes differ; confidence-threshold coverage (fraction accepted); rejected or unrecognised samples (counted, not dropped); and accuracy among accepted predictions. Flag per-class claims resting on very few samples per class.

A6 Order of operations. Grouping and splitting must happen before augmentation, overlapping-window generation, resampling into multiple sequences, or any step that could spread related samples across training and evaluation. Augmentation applies to training data only.

A7 Operating conditions. Compare augmentation and evaluation conditions with measured device conditions: framing scale, distinct frames per sign, segmentation behaviour. Cite actual parameter values and actual device measurements, not assumed ones.

A8 Near-duplicates. Investigate when the generation process makes them plausible: repeated takes, overlapping windows, re-captured or copied device dumps, derived tensors saved under several names. Use exact hashes plus a nearest-neighbour distance check across splits.

A9 Provenance of the number. Identify the script, input file, seed, TensorFlow and MediaPipe versions, and a log or output that contains the number. With no log or output it is HISTORICAL at most.

## B. Feature and preprocessing integrity

Verify every item against the current code. Earlier findings are leads, not facts.

B1 Feature layout and order in each stage: extractor, canonicaliser, Android output, Dart buffer, model input. At last review the layout was left hand, right hand, pose (63 + 63 + 100 = 226). Re-confirm it.
B2 Sequence length, tensor shape and dtype at every boundary (Python float32 vs Dart double, the model's declared input).
B3 Missing hand and missing pose, before AND after every transform (normalisation, canonicalisation, augmentation). Do not assume an empty block stays numerically zero. Check whether liveness tests and noise masks treat the transformed missing value as intended.
B4 Coordinate origins and normalisation anchors for each block. For pose, establish whether values are canvas-relative, anchor-relative or otherwise transformed before claiming that framing reaches the model input.
B5 Visibility values: which indices, and that no spatial transform or augmentation alters them.
B6 Handedness and chirality: per mode, the label-to-block mapping and mirror setting; whether canonicalisation decides by MediaPipe label or by geometry; the chirality distribution after canonicalisation, training vs device.
B7 Framing and cropping per recognition mode: canvas size and aspect, letterbox, any signer-tracking or hand crop, its target values, and which modes run it, compared against the training corpus of the model that mode uses.
B8 Temporal processing: frame sampling, segmentation rule, resampling method, and distinct frames per sign measured on device vs in training data and augmentation.
B9 MediaPipe: model-file hashes, library versions (Python package vs Android tasks-vision), running mode (IMAGE / VIDEO / LIVE_STREAM), confidence thresholds, number of hands. Unknown versions are reported as unknown.
B10 Training vs deployment augmentation: anything the device does that training never simulated, and anything training simulated that the device never does.
B11 Derived datasets: any denormalise / re-canonicalise or similar round-trip is tested on real stored tensors, covering two-hand, one-hand and no-hand frames, before results derived from it are trusted.

## C. Python <-> Android parity

C1 For each function that shapes the model input, name every implementation (Python, Dart, Kotlin) with file and symbol.
C2 Any pair that must produce equivalent model inputs needs a golden test: fixed inputs covering edge cases (no hand, one hand in each block, two hands, missing pose), stored reference outputs, and an assertion in the other language.
C3 Comparison standard. When comparing the exact same serialized input and the exact same artifact, prefer byte-level equality where possible (e.g. matching SHA-256 of the serialized bytes). When comparing outputs across different numeric representations or runtime implementations (float32 vs float64, float16 models, Python vs Dart), use justified numerical tolerances and report them explicitly. Compare intermediate tensors after each stage, not only final predictions.
C4 Device dumps: read the CURRENT dump writer to establish schema, metadata fields, mode tag, and how the tensor is stored (inline or sidecar, dtype, byte order, shape). Older dumps may use another format. The reader must handle exactly the formats present and reject anything else loudly.
C5 Offline vs Android inference: use the exact same input tensor (byte-level identical where possible) and the exact same model artifact (hash-verified).
C6 Compare raw model outputs (the full score vector) before argmax, class mapping, voting, confidence filtering or display. If the device does not record raw outputs, say so; capturing them is a Role B task needing approval.
C7 If outputs differ, investigate each candidate before concluding: tensor serialisation or reconstruction; input preprocessing; model artifact identity; interpreter or runtime (delegates, threads, quantisation); invocation and sequence handling (window construction, ordering); output decoding; label mapping; thresholds and voting. A prediction mismatch does not identify its cause; establish the cause with evidence.
C8 Keras vs TFLite: first confirm both come from the same trained weights and the intended conversion settings; then report max/mean absolute output difference, top-1 agreement rate, and any class whose decisions flip.

## D. Deployment integrity

D1 Identify the model, label and MediaPipe assets Android actually loads.
D2 Trace the full path: source artifact, copy into the app asset folder, build asset configuration (e.g. pubspec.yaml asset entries), runtime load call, loaded file. A grep hit alone is not proof. Note bundled-but-unused and locally-present-but-untracked assets, because they change what a clean clone builds.
D3 Compare SHA-256 of source and shipped artifacts.
D4 Confirm output width, class-index order and label semantics against the label file and training label IDs. Flag blank, extra or reordered rows.
D5 Record confidence thresholds, voting/segmentation gates and their definitions for each recognition mode.
D6 Never report an experimental artifact's evaluation as the shipped model's evaluation. Tie every quoted metric to an artifact hash.

## E. Known risk patterns (re-check every time; none is assumed current)

From earlier investigations. Treat each as a HYPOTHESIS to revalidate against current code and evidence; do not record any as a defect without fresh evidence.

| Pattern | What to check | Sections |
|---|---|---|
| A crop or framing rule tuned for one corpus applied in another mode | Which modes run the crop; its target vs each corpus's measured distribution | B4, B7 |
| Capture-rate mismatch | Distinct frames per sign on device vs training and augmentation settings | A7, B8 |
| Handedness decided by label rather than geometry | Label mapping, canonicalisation rule, chirality distributions | B6 |
| Dump format drift | Writer vs reader formats; mode filtering | C4 |
| Round-trip transforms | Denormalise / re-canonicalise correctness on real tensors | B3, B11 |
| Duplicated device captures across folders | Hash-level de-duplication before any statistic or split | A8 |

Add new patterns only when evidence supports them. Mark resolved ones with the evidence that resolved them; do not delete them silently.

## 3. Report format

| ID | Section | Severity | Observation / claim | Status | Evidence | Split, unit, N | Falsified by | Proposed next action (and which role) |

Severity: Critical (invalidates a result or breaks core function), High, Medium, Low. Evidence: file:line, command plus output excerpt, or artifact hash. Write metrics as: X% (correct/N, split type, unit).

Then list: skipped sections and why; every command run, marked read-only or writing (with outputs written); items that could not be established and what would establish them; questions requiring the user's decision.

## 4. Related skills

- scientific-critical-thinking: general claim appraisal. Use its workflow, not its clinical frameworks (GRADE, RoB). Never add its citation to project documents unasked.
- systematic-debugging: use its phases once a divergence is found. In ML, reproduce means a distribution-level measurement. Role A performs only its investigation phases.
- verification-before-completion: required before stating that any check here passed. Verification never implies permission to commit.
- receiving-code-review: Role B applies it to findings from this audit. QA findings relayed by the user are external review: verify each one, and implement only approved items.

## 5. Reference locations (verified 2026-12-01; re-verify before relying)

| Concern | Example location |
|---|---|
| Android landmark extraction, canvas, crop | flutter_app/android/app/src/main/kotlin/com/siklabkumpas/siklab_kumpas/MainActivity.kt |
| Dart preprocessing, segmentation, inference, dumps | flutter_app/lib/services/inference_service.dart |
| ASL feature transform (Dart / Python) | flutter_app/lib/services/features_v3.dart, ml_pipeline/preprocessing/features_v3.py |
| Existing golden-test precedent | flutter_app/test/features_v3_test.dart |
| Canonicalisation (Python) | ml_pipeline/preprocessing/canonicalize.py |
| Extraction scripts | ml_pipeline/preprocessing/extract_*.py |
| Training / CV / conversion | ml_pipeline/models/ |
| Device-tensor tooling | ml_pipeline/eval/ |
| Device captures | ml_pipeline/data/device/*/tensor_dumps/ |
| Bundled assets and their declaration | flutter_app/assets/, flutter_app/pubspec.yaml |
