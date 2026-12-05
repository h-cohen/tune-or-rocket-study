# Task: fix review blocker for E4 (round 2 of max 2)
Read `experiments/reviews/e4_r1.md` item 1 only. Fix the attribution foot-gun: `tor/signal/pilot.py` default
`--impl-model/--review-model` must not silently record phase-1 models for E4 (make the flags required for
`--arms minirocket_ridge`, or default to opencode-go/deepseek-v4.1-flash#high impl and opencode-go/mimo-v2.6-pro review),
and print the exact final launch command with real slugs. Also add the ~7 core-hour estimate to the E4 report notes.
Run the affected tests. Do NOT launch. Report <= 8 lines, commit with a plain message (no trailers).
