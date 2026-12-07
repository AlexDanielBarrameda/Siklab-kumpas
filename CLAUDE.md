# Siklab-Kumpas — Claude Code project instructions

## What this project is
An offline Android app (Flutter) for conversations between signers and hearing
people. The camera recognises signs (FSL words, ASL words, FSL letters) and
outputs text and speech; speech or typed text is played back as ASL avatar
clips. Undergraduate thesis project. Product overview, setup and repository
layout: `README.md`.

## Stack
- App: Flutter / Dart (`flutter_app/`)
- Native: Kotlin MediaPipe bridge (`flutter_app/android/.../MainActivity.kt`)
- ML: Python, TensorFlow / Keras, MediaPipe (`ml_pipeline/`)
- On-device inference: TensorFlow Lite via `tflite_flutter`

## Current priorities
1. FSL-105 word recognition on device. Offline accuracy does not transfer to
   live use; the cause is under investigation.
2. ASL word recognition generalisation.
FSL Letters is considered functional. Do not change it unless the task
explicitly says so.

## Your role
Two AI roles work on this project. You are **Role B, the implementation
model**. Role A is a separate, read-only QA model whose findings reach you
through the user. Treat those findings as external review: verify each one
against the code before acting, and push back with evidence if one is wrong.

## Load context in this order
1. This file.
2. `docs/project/HANDOFF.md` — the current task.
3. `docs/project/STATUS.md` — component status and milestones.
4. Only what the task needs:
   - `docs/project/ARCHITECTURE.md` — per-mode pipeline contract
   - `docs/project/DECISIONS.md` — approved, rejected and superseded decisions
   - `docs/project/EXPERIMENTS.md` — reported results with split, unit and evidence
   - `docs/project/ISSUES.md` — known issues and open hypotheses
   - `docs/EVALUATION.md` — ASL operating-point evaluation
   - `docs/FSL_RECORDING.md` — second-signer recording plan
If a listed file does not exist, say so and continue. Do not create it unless
it is in the task's approved file list.

## Modifying files
- Change only the files explicitly listed in the approved task. Nothing else.
- Inspect before changing. Ask before widening scope. Preserve working behaviour.
- Never, without explicit approval for that exact action: retrain,
  re-extract, re-canonicalise or reconvert models; replace or edit model
  artifacts, `.task` files, label files, or anything under
  `ml_pipeline/data/`; edit training or extraction scripts.
- A script that writes anything (np.save, model.save, converters, logs) is not
  read-only. Read it before running it, and run it only if its outputs are
  within the approved scope.

## Git
Allowed: read-only commands (`git status`, `git diff`, `git log`, `git show`,
`git check-ignore`). Not allowed without explicit approval in the current
task: stage, commit, push, pull, fetch, merge, rebase, stash, reset, checkout,
switch, branch changes, tags, or Git config changes.

## ML work
For datasets, landmark extraction, features, canonicalisation, temporal
processing, augmentation, training, evaluation, TFLite conversion, labels or
Android inference, use the `siklab-ml-audit` skill
(`.claude/skills/siklab-ml-audit/SKILL.md`). It is a checklist; it never
grants permission to change anything. Write every metric as
"X% (correct/N, split type, unit)".

## Verification
- Run the verification relevant to the change and report the actual output.
  Never write "should pass".
- Dart changes: `flutter analyze` and `flutter test` from `flutter_app/`.
- Python: run only scripts that are read-only or whose outputs are approved.
- Use `verification-before-completion` before any completion claim. It never
  authorises a commit.

## Uncertain or contradictory information
- Precedence: current code and artifacts, then project documents, then
  memory or earlier conversation.
- When sources conflict (for example, two accuracy figures for one model),
  do not pick one silently. Report the conflict with both sources.
- Tag claims VERIFIED (with evidence), HISTORICAL, HYPOTHESIS, UNSUPPORTED or
  INCORRECT. Never upgrade a hypothesis without new evidence.

## Skill precedence
Project rules override any skill's workflow:
- No Git write operations, PRs or GitHub comments without explicit approval,
  whatever a skill says.
- QA findings relayed by the user are external review: verify each before
  implementing; implement only approved items.
- Diagnostic instrumentation, tests and revert/restore cycles only within the
  approved scope and files.
- ML issues are reproduced with distribution-level measurements, not single
  examples.
- Never add citations or references to thesis documents unless asked.

## Reporting completed work
End every task with:
1. Changed files (path and one line each), or "none".
2. Commands run and their actual results.
3. Decisions made and any deviation from the instructions.
4. Limitations, remaining risks and open questions.
5. Recommended next step.
Update `docs/project/HANDOFF.md` only when it is in the task's file list.
