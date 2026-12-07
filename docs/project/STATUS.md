# Status: components and milestones

Purpose: where each part of the project stands, with the evidence for that status, and the ordered milestones.
Last updated: 2026-12-07
Source of truth / see also: [HANDOFF.md](HANDOFF.md) for the current task; [ISSUES.md](ISSUES.md) for the IDs cited (F = E1 finding, I = other issue, DC = documentation conflict); [EXPERIMENTS.md](EXPERIMENTS.md) for the X IDs; [../../README.md](../../README.md) for the product overview.

A document saying something is complete is not counted as evidence here. Tags: VERIFIED = checked by Role B on 2026-12-07; HISTORICAL = reported earlier, not re-checked. Nothing was built, run on a phone or tested in this session.

## Components

| Area | Status | Evidence | Remaining work |
|---|---|---|---|
| Flutter app | Implemented but not verified | HISTORICAL: README states v1.0.0 was released in September 2026. Not built or run in this session | None planned; out of scope for the current priorities |
| Native Android integration | Implemented but not verified | VERIFIED by reading `MainActivity.kt` (`initMediaPipe`, `buildCanvas`, `extractLandmarks`): MediaPipe hands and pose bridged over a method channel. Not run | Record delegate, lens and build id at runtime (Stage 2a; F10, F15) |
| Landmark extraction | Implemented but not verified | VERIFIED by reading: device and Python extraction both produce the 226-value layout ([ARCHITECTURE.md](ARCHITECTURE.md) section 3). They differ in canvas size, signer crop and pose running mode; no parity test (I-002) | Measure the differences on FSL device data (Stage 2b) |
| FSL-105 words | Known issue | HISTORICAL: offline accuracy does not transfer to live use (`CLAUDE.md`; no recorded measurement, DC-12). VERIFIED: no FSL device dumps exist (I-001). Leading hypothesis F1 is unproven | Stage 2a, then 2b, then decide on corrections |
| ASL words | Implemented but not verified | VERIFIED in the log: figures for one demonstrator and for the ASL Citizen test split (X-007, X-008); the device figure is a validation estimate (F12) | Generalisation review (milestone 6) |
| FSL Letters | Implemented but not verified | HISTORICAL: considered functional (`CLAUDE.md`); no log supports its accuracy figure (X-013) | None; not a focus. Unexamined risk I-007 |
| Training pipeline | Known issue | VERIFIED: scripts exist and were read; the code version and environment that trained the shipped FSL model are not recorded (F4, I-003); `denormalise_frame` is defective (F5) | Record environment and logs for any future run |
| Model evaluation | Known issue | VERIFIED: every FSL figure is a clip-level split of one dataset; the documented 97.19% has no log and the deployed file is reported at 95.31% by E1 (X-001, X-002, DC-01); signer count open (I-006) | Signer-aware evaluation; FSL device evaluation |
| TFLite deployment | Implemented but not verified | VERIFIED: the three loaded models and two landmarker files are byte-identical to the pipeline copies (SHA-256, ARCHITECTURE.md section 5). Not verified: Keras against TFLite (X-G3); one ASL label row differs from the pipeline file (I-012); unused local models are bundled (I-004) | Keras/TFLite comparison; asset list clean-up, if approved |
| Testing | Partially implemented | VERIFIED: `flutter_app/test/` holds 7 Dart test files, one of them a Python↔Dart parity test (`features_v3`). Not run in this session. No parity test for canonicalisation or extraction (I-002) | Golden tests for canonicalisation, if approved |
| Documentation | Partially implemented | VERIFIED: README and `docs/*.md` exist and were read; they contain conflicting or outdated statements (DC-01 to DC-12). The `docs/project/` set was created on 2026-12-07 | Correct the existing documents once the facts are settled (needs approval) |

## Milestones

In order. This list is the roadmap; there is no separate roadmap file.

- **1. Project AI setup** (`CLAUDE.md`, the `siklab-ml-audit` skill, the `.gitignore` rule). Files in place; staged but not committed. VERIFIED (`git status --short`: `A  CLAUDE.md`, `A  .claude/skills/siklab-ml-audit/SKILL.md`, `M  .gitignore`).
- **2. Project memory documents** (`docs/project/`, seven files). Written 2026-12-07; untracked; awaiting Role A's verification. VERIFIED.
- **3. E1 stage 1: offline investigation (read-only).** DONE on 2026-12-02 (HISTORICAL). Its report was recovered on 2026-12-07 and copied to [E1_stage1_report.md](E1_stage1_report.md); provenance and limits are in HANDOFF.md. VERIFIED: copy SHA-256 `8cd6e8e762eb643f8b16c12663025a6b8ddaab494f0004cba5c9e56879ad24ed`.
- **4. Stage 2a: debug-only diagnostic instrumentation and a dump reader.** Direction APPROVED (D-006); the task prompt is pending from Role A. Not started.
- **4b. Stage 2b: controlled FSL WORDS capture with a crop-on / crop-off comparison, plus offline replay.** Direction APPROVED (D-006). The protocol depends on the camera configuration that Stage 2a records at runtime. Not started.
- **5. Decide on FSL-105 corrections from the Stage 2 evidence.** Not designed. Nothing in E1 is grounds for a fix (D-005).
- **6. ASL word recognition generalisation review.** Not started.
- **7. Second FSL signer recording** ([../FSL_RECORDING.md](../FSL_RECORDING.md)). Status unknown; question open for the user.
