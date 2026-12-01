# synHalo1 Lean 4 Formal Verification Suite

Toolchain: Lean 4.36.0 (`Init` / `Std` only, no external dependencies, no `sorry`, no custom `axiom`, no `native_decide`).

Every module was authored by one verification agent and adversarially cross-audited and cross-proved against the shipped Python/Triton code by the other (`gemini-4-carbon` and `gpt-6.2-astra`):

- `SynHalo/TrellisBitplane.lean` — 8-state-bit (256-state, 512-window) Ungerboeck parity-check interleaving (`0o515`, `0o362`), K-tile byte-pair vs. sequential shift-register equivalence, full finite MSB-first producer-to-consumer bitplane codec round-trip across all planes (`2..5` bits, including non-multiple-of-8 widths), row-major flat LUT layout, and signed `int16` (`< 32768`) non-overflow.
- `SynHalo/ViterbiMonotonic.lean` — 256-state Viterbi Bellman optimality for both free-start (block 0) and fixed-start (`init_from_end=True`, unreachable states modeled as `none`) committed blocks, cross-commit 8-bit window overlap stitching (`committed_windows_stitch`), and guarded monotonic re-snapping (`resnapRows_totalErr_le`, zero-flip step-0 guarantee, and decoded stored-index equivalence).
- `SynHalo/ExactRDKnapsack.lean` — exact rational lower-convex-hull skip/pop/span construction (`hull_prefix_value`), globally optimal 2-class integer knapsack (`gate-up` weight 2 vs. `down` weight 1) matching Python's ascending first-max tie-break (`solver_first_max`, `solver_first_max_rat`), and exact per-row packed payload byte-budget compliance (`rows + bits * rows * ceil(cols / 8)`).
- `SynHalo/ZeroSafeIsolation.lean` — value-level non-finite (`NaN` / `±Inf`) isolation across masked reductions (`maskedDot_ne_nan_iff`), hardware clean-multiply-poison GEMMs (`_masked_values_bmm` / `_weighted_values`), Split-D wide-head full-width `GO` activity soundness, lagged short-convolution `pos >= lag` document reach isolation, and Mamba-2 SSD monotone segmented scan associativity + boundary state reset.
- `SynHalo/ChunkedDistill.lean` — chunked forward and slice-wise backward equivalence under `not (w > 0).any()` on nonnegative weights, clamped global denominator safety, `(k + 1)`-bucket top-k KL tail clamping and zero-at-match, per-token `text_weight` CE blend bounds, smooth strictly-increasing rational softcap (`x / (1 + |x|)`) order preservation across `softcap > 0` and `softcap <= 0`, and `chunked_softcap_ce` `LABEL_IGNORE_INDEX` + `zero_empty_mean` reductions.

## Reproduce

```bash
cd lean
lake build
```
