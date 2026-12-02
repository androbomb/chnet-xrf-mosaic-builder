# Agent kickstart — FASE II: optimise placing inception + tests

**START ONLY AFTER Phase I's clean baseline and exit gate.** Do not intertwine the Phase-I fixes with the registration feature. Base your branch on the audited baseline SHA; record it in the new report.

Read `PHASE2_REGISTRATION_BENCHMARK.md`, `PHASE2_FEATURE_INCEPTION.md`, `pair_results.json` and `benchmark_registration.py`. Benchmark script is a *separate numerical prototype*, not a ready-to-merge production engine. The supplied original tiles are an exploratory real dataset, **not ground truth**.

Implement stages with a stop/go after each:

1. `processing/registration.py`: pure, testable extraction/cache of 2D numerical features over the **same calibrated keV windows**; valid mask. No full 3D rebin per candidate and no display PNG-based matching.
2. Pairwise matcher: integer x/y shifts only; keep user `rot90/flip` fixed; masked multi-feature NCC with a bounded ±R search, prefilter by informative overlap, coarse-to-fine if needed. Validate top distinct candidates using withheld spectral windows / sampled spectra. Annotate x/y uncertainty separately. The real pair shows a broad high-scoring x ridge around `Δy=-14`; **do not auto-apply a unique x movement solely from maximum NCC**.
3. Graph: pair constraints -> robust weighted global solve on x/y with fixed anchor, disconnected/ambiguous components untouched, each tile constrained by R from its start. Include Selected tile mode (others frozen) using the same engine. Round shifts to integer and recheck overlap quality. Target CPU-first bounded runtime.
4. Dash integration: `Optimise placing`, `Undo optimise` with atomic session snapshots, mode selector Selected/All, anchor selector, radius, diagnostics. Add native-resolution `Inspect overlap` independent of optimisation; no Before/After. Verify browser event/session concurrency so a long optimization cannot overwrite later manual edits.
5. Tests/benchmarks: compare total-only, multi-channel NCC, multi-channel + spectral finalist validation; exact synthetic shift recovery under manual rotations/flips, masks, Poisson noise, ambiguous or disconnected graphs, contradictory loops, rollback, output invariants. Report cold/warm feature cache time, matching time, graph time, peak RSS, correctness and rejected cases.

**Implementation style:** lean NumPy/SciPy core if already available; reuse existing conventions and tests. Introduce FFT, GPU, extra caches or additional dependencies only if measurements demonstrate a clear need.

**Delivery:** `REGISTRATION_METHODS.md`, `REGISTRATION_BENCHMARKS.md`, `REGISTRATION_TEST_REPORT.md`, one minimal changeset per milestone; no release or push without user's explicit approval. If results on real pair remain ambiguous, report that explicitly and show inspector/diagnostics instead of guessing the alignment.
