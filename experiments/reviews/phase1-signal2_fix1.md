# signal2 fix 1 — UniShape probe/probe_random device mismatch (E2/E3, both budgets)

## Root cause

The signal2 probe arms move only the **input batch** to the target device; moving the model is
left to the adapter convention `adapter._backbone` (`_embed` in `tor/signal/run.py`,
`_embed_checked` in `tor/signal/signal2.py` both do `getattr(adapter, "_backbone", None).to(dev)`),
which every other adapter satisfies. The UniShape adapter never sets `_backbone` — it builds
per-length `_Backbone` objects inside `embed()` into the private `self._cache`, and nothing ever
moved them, so a cuda batch reached an all-CPU model and the first matmul (`x` on cuda:0 × the
`scalar_encoders` buffer on cpu, `models/networks.py:120`) raised the recorded error. `full`,
`tuned` and `grid` succeeded because `train_epochs` does `model.to(dev)` on the classifier; no
parameter or buffer was mis-registered (their `scales`/`pe` are registered buffers, verified by the
post-fix real-model run where all buffers move with `.to()`).

## Fix (minimal)

`tor/models/unishape.py::embed` now moves the cached backbone to the input tensor's device before
the forward (a one-line device check + `.to(X.device)`; cache creation and reuse are both covered,
and `load()` already resets the cache so random re-init cannot resurrect a CPU backbone). No
changes in `tor/signal/signal2.py` or the harness were needed.

## Test added

- `tests/models/test_unishape_device.py` (fast suite, no clone/weights/GPU): `_Backbone`/`_model_for`
  are faked and the `meta` device stands in for the second device; asserts `embed` runs the cached
  backbone (parameters **and** buffers) on the input's device after embed setup, reuses the same
  cache entry, and still holds after a random re-init. Fails before the fix (RuntimeError
  "Tensor on device cpu is not on the expected device meta!"), passes after.
- `tests/models/test_unishape.py::test_unishape_embed_runs_backbone_on_input_device` (slow, real
  model/checkpoint): same contract with the real backbone on `meta`, pretrained and random-init.

## Verification

- `TOR_CACHE=... python -m pytest -m "not slow and not network" -q`: 245 passed, 83 deselected.
- `pytest tests/models/test_unishape.py -q` (slow, real weights): 11 passed, including the
  embed-equality test against their forward (CPU exactness unchanged).
- Ad-hoc real-model check: pretrained and `("random", seed)` embeds on `meta` both return features
  on the input device with all buffers (`unit.scalar_encoders.*.scales`,
  `transformer_enc.pos_encoder.pe`) moved.
