# Agent kickstart — FASE I ONLY: Ponytail audit + fix + baseline

Repo: <https://github.com/androbomb/chnet-xrf-mosaic-builder>  
Package reference: `xrf-mosaic` v0.1.0, 2026-12-02.

Read `docs/AGENTS.md` in your own repo and `PHASE1_PONYTAIL_AUDIT.md` in this evidence package **completely** before editing. Follow Ponytail-review: smallest safe change, no broad refactor, report only HIGH/MEDIUM issues. The user wants an audit whose scientific claims are backed by code/tests.

**STRICT SCOPE: Do not implement registration, optimise placing, graph optimisation or new UI in this phase.** Make a dedicated branch `audit/pre-registration-baseline`; record original Git SHA, Python/package versions, baseline test run and benchmark.

1. Reproduce / falsify the audit findings from `PHASE1_PONYTAIL_AUDIT.md` using failing, targeted tests. HIGH-01 rebin-per-band and memory cap, HIGH-02 metadata-only performing full merge, MEDIUM-03 coordinate coercion and partial transform mutation, MEDIUM-04 provenance orientation and per-source energy edges; MEDIUM-05 FITS precision contract only if tests demonstrate a problematic claim.
2. Implement minimal, local fixes. Preserve **exact** numerical merge/count/mask semantics; do not casually change `conservative_rebin` or rounding. Metadata-only may not pretend to know `n_events` if it has not computed the output.
3. Run all preexisting unit tests + relevant browser E2E, and add narrow tests covering these bugs and regressions. Use synthetic asymmetric patterns, different calibration slopes, multiple row bands, mask with measured zero counts and high-value FITS integers.
4. Benchmark pre/post merge with tight row-band budgets; report peak RSS and time on at least 2 input sizes. Avoid timing only a no-op case.
5. Produce `AUDIT_PHASE_1.md`, `FIXES_PHASE_1.md`, `BASELINE_BENCHMARKS.md` with status of each finding, precise code references, all test commands and results, known limits. Commit/label a clean baseline separate from any feature branch.

**Gate to Phase II:** no HIGH/MEDIUM finding left without written waiver; regression suite and E2E green; baseline SHA and performance recorded. Do not silently skip failed tests. Do not push or release without explicit approval from the user.

The provided real TIFF/NPZ should remain in local `test_data/` (gitignored); never commit scans, credentials, personal paths or output data. No need to fetch online datasets.
