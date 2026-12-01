# Project: Offline Signature Verification on Mobile

The full brief is in @docs/brief.md. It is the source of truth for requirements, evaluation, and deliverables. Re-read it when unsure.

## Goal
Writer-independent signature verification. The user enrolls exactly 3 genuine signatures, then a new signature is compared against them and the app shows a similarity decision with a confidence score. Arabic and English, fully on-device, no network calls, graceful handling of bad input.

## Workflow rules
- Work one phase at a time (Phase 1: planning/literature, 2: data + baseline, 3: model + evaluation, 4: mobile app, 5: report/presentation). Never jump ahead.
- At the start of each phase: state the plan, the design choices, and the alternatives considered with reasons for rejecting them (the brief requires this). Then wait for my confirmation before coding.
- Use plan mode for design decisions. Commit to git after each finished step with a clear message.
- If something is unclear (GPU, deadline, team size, framework), ask me briefly instead of assuming.

## Hard constraints
- Split data BY PERSON (train/val/test, zero overlap). Add an automated test that asserts no person leakage.
- Threshold and model selection on VALIDATION only. The test set is used once, for the final report.
- Preprocessing must be deterministic and give identical results in Python and in the app. Produce a numeric parity check (report max difference).
- Store embeddings, not raw images, in the app. The UI must say the result is a decision aid, not proof of identity.
- Report EER (3-reference protocol, unseen people) separately for skilled and random forgeries, plus FAR/FRR at the app threshold, cross-dataset results, real phone photo results, model size, and inference time.
- Be honest about weak results and failure cases. Never hide them.

## Code standards
- Fixed seeds, requirements.txt, README with exact reproduce commands.
- Separate modules: data/, models/, training/, evaluation/, export/, app/.
- Clean, commented, readable code.

## Current status
Phase: 1 (plan drafted in docs/phase1_plan.md, waiting for approval)
