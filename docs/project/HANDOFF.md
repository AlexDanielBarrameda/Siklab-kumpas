# Handoff: current task

Purpose: what the next session needs to know to continue; the only file that holds task-level detail.
Last updated: 2026-12-07
Source of truth / see also: [STATUS.md](STATUS.md) (components, milestones), [DECISIONS.md](DECISIONS.md), [ISSUES.md](ISSUES.md), [EXPERIMENTS.md](EXPERIMENTS.md), [ARCHITECTURE.md](ARCHITECTURE.md). Working rules: [../../CLAUDE.md](../../CLAUDE.md).

## Current task

Stage 2a: debug-only diagnostic instrumentation and a dump reader (D-006). Its prompt comes from Role A after this project-memory set has been verified. Until that prompt arrives there is no approved file list, so nothing may be changed.

## Scope and approval state

- APPROVED as a direction only: Stage 2a and Stage 2b (D-006).
- NOT approved: any fix, retraining, re-extraction, model or label change, or edit to existing documents. E1 results are not grounds for a fix (D-005).
- Git: read-only commands only. Nothing has been committed by Role B.
- One writing session at a time (D-008). Investigation outputs go to `E:\Thesis\siklab_evidence\<task>\` (D-007).

## Done

| Item | Date | Status |
|---|---|---|
| Role A read-only audit | 2026-12-01 | HISTORICAL (source of the seed items for these documents) |
| E1 stage 1 offline investigation | 2026-12-02 | HISTORICAL; report: [E1_stage1_report.md](E1_stage1_report.md), 15 findings F1–F15 |
| Bootstrap: `CLAUDE.md`, `.claude/skills/siklab-ml-audit/SKILL.md`, `.gitignore` rule | 2026-12-07 | VERIFIED present; **staged, not committed** (`git status --short`) |
| E1 evidence recovery | 2026-12-07 | VERIFIED: `E:\Thesis\siklab_evidence\e1_stage1\` with `RECOVERY_NOTE.md` |
| Project memory documents (this set, seven files) | 2026-12-07 | VERIFIED written; untracked; not yet reviewed by Role A |

## E1 evidence: provenance (read before citing the report)

- `docs/project/E1_stage1_report.md` is a copy of the **recovered** version of the E1 stage 1 report: 86,856 bytes, SHA-256 `8cd6e8e762eb643f8b16c12663025a6b8ddaab494f0004cba5c9e56879ad24ed`. The copy was checked against the evidence-folder file on 2026-12-07 (same hash, `cmp` clean). VERIFIED.
- That hash identifies the recovered version. It does not identify the historical file written on 2026-12-02, whose SHA-256 was never recorded. The recovered report must not be described as a guaranteed exact reproduction of that file.
- The scratch folder that held the report and its scripts was deleted before archival. The report body was rebuilt from the Stage 1 session's recorded file operations (one Write, one Edit). Its appendix was rebuilt by replaying the recorded append step on the recovered scripts. HISTORICAL (`RECOVERY_NOTE.md`).
- Independent corroboration: all 13 recovered files (the report and 12 scripts) match the byte sizes Role A recorded from the scratch folder on 2026-12-02, and Role A read four of the scripts in full that day. HISTORICAL (Role A, relayed in the task prompt). The 13 file sizes in the evidence folder today match `RECOVERY_NOTE.md`. VERIFIED.
- Result files, status taken from `RECOVERY_NOTE.md`: `q6_results.json` is a supplementary RECONSTRUCTED artifact, rebuilt from values Role A printed on 2026-12-02; its 1,333-byte size matches the size listed that day. `q1_inventory.json`, `q2_result.json`, `q5_split.json` and `q5_test_scores.npz` are NOT RECOVERED. No E1 analysis was re-run during recovery or while writing these documents.
- The source files the report cites (`MainActivity.kt`, `inference_service.dart`, `canonicalize.py`, `train_fsl105_v2_aug.py`, `extract_fsl105_v2.py`, `finetune_signer.py`) have the same SHA-256 today as in the report's provenance table, so its line references still apply. VERIFIED.

## In progress

Nothing. This memory task is complete pending Role A's verification.

## Blocked

- Stage 2a: waiting for Role A's prompt.
- Stage 2b: waiting for Stage 2a (it needs the extended dump and the reader, and its protocol follows from the camera configuration recorded at runtime).

## Next action

1. User and Role A: verify this document set, then issue the Stage 2a prompt.
2. User: decide whether to commit the bootstrap files and `docs/project/` (Role B does not commit without explicit approval).

## Open questions for the user

- Second FSL signer recording ([../FSL_RECORDING.md](../FSL_RECORDING.md)): has any of it been recorded? Status unknown.
- FSL-105 signer count (ISSUES I-006): documents say one signer; an earlier session noted four. Is a read-only check wanted before Stage 2b?
- ASL label row 45 (`THANK YOU` in the app, `THANKYOU` in the pipeline file; ISSUES I-012): intentional?
- The camera: no open question. Stage 2a records the camera at runtime and Stage 2b's protocol follows from that.

## Working-tree notes (not from this task)

`git status --short` showed these before the task started and they are unchanged: ` M ml_pipeline/models/train_fsl105_unroll.py` (an uncommitted edit of unknown origin), `?? "Claude outputs/"`, `?? docs/user-manual/USER_MANUAL_v1.0.0_landscape.docx`. VERIFIED.

## Evidence links

- E1 report (recovered version): [E1_stage1_report.md](E1_stage1_report.md)
- Evidence folder (outside the repo, read-only): `E:\Thesis\siklab_evidence\e1_stage1\` (`RECOVERY_NOTE.md`, 12 scripts, `q6_results.json`)
- Deployed FSL model: `flutter_app/assets/models/fsl105_v2canon.tflite`, SHA-256 `95ad9179fe188536302cd3268380ce40527c447ea82e95c149bd3c5cdde7eccd`
- CV report: `ml_pipeline/models/cv_report.txt`; ASL adapt log: `ml_pipeline/models/adapt56h.log`
- ASL operating-point evaluation: [../EVALUATION.md](../EVALUATION.md)
