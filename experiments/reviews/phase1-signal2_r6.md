VERDICT: APPROVE
tests: 294/294
1. [minor] scripts/paper/make_assets.py:493 (also tor/signal/signal2_report.py:389) The fraction_1.0 oracle filter admits E1b rows for any model, while the spec says "E1c (+E1b chronos-bolt)"; unreachable in practice since signal2_config forbids non-chronos E1b fraction_1.0 grid cells, but the filter is looser than the spec text.
