# Registration benchmarks — Phase II (M4)

Measured with `audit/phase2_20261202/benchmark_registration.py` (single file,
project venv, no extra dependencies — the landscape PNG is written with a
self-contained stdlib PNG writer because matplotlib is not in the venv).

- Run: 2026-12-02, WSL2 x86_64, Python 3.12.16, NumPy 2.5.5
- Wall time: **104.6 s**, peak RSS **275.5 MB**
- Artifacts: `out/bench_results.json` (all numbers below), `out/real_pair_landscape.png`
- Raw log: `out_run.log`

## 1. Synthetic exact-recovery grid (no ground truth ambiguity by construction)

Design: two 120×90×100 crops of one infinite 3-D scene (absolute scene
coordinates); B is the crop shifted by the **truth (7, −5)** while the manual
base is offset by `(19, −14)`, so the expected correction is exactly
**(−12, 9)**. Scene = 4-term axis-aligned incommensurate brightness texture ×
spatial blend of two Gaussian material profiles (31.2 / 33.8 keV) over a
background — the spectral shape therefore varies with position, so the
spectral-cosine diagnostic is non-degenerate. Counts are a Poisson
realisation per pixel. Grid: **8 orientations** (rot90×flip combinations,
applied to B with the same `orient` transform the production code uses) ×
**intensity scale 0.5/1/2** on B × **hole (masked quarter) yes/no** ×
**features {total, multi}**, `radius = 32`, multi windows 31.0/32.5/34.0 keV
(kept in the common range by construction, `m=0.05 keV/chn`, `q=30.0 keV`).

| Feature set | n | Exact recovery | Mean score at truth | Spectral sep (best − manual) |
|---|---|---|---|---|
| total | 96 | **96/96** | 0.9965 | n/a |
| multi (3 keV windows) | 96 | **96/96** | 0.9581 | **+0.0379** |

- Every configuration recovers the exact integer correction, including all 8
  orientations, 2× intensity ratio, and the masked-hole case.
- The mean score at truth is slightly lower for multi (0.958) than total
  (0.997) because window sums have less total signal per pixel — the price of
  the additional, sharper texture; exact recovery is unaffected.
- Spectral separation is null for `total` by design (no per-pixel spectrum in
  the diagnostic) and **+0.0379** for multi: the aligned overlap scores higher
  spectral shape agreement than the misaligned manual position. The absolute
  values (~0.99 vs ~0.95) reflect Poisson noise on the √-counts spectra; the
  diagnostic is a shape check, not a probability (see METHODS §4).

## 2. Graph solve — three documented regimes (2×4 grid + disconnected tile)

8-tile 2×4 grid, truth spacing 92/88 px horizontal, 90 px vertical, plus one
disconnected tile; manual positions offset by `(2, −1)`. Weights: horizontal
edges 0.6, vertical 0.8, `radius = 32`.

| Regime | Outcome |
|---|---|
| Consistent graph (10 edges, exact truth diffs) | **exact recovery, max deviation 0 px**, 0 rejected, anchor fixed, disconnected tile untouched (solve 1.36 ms) |
| Gross outlier: one edge +50 px (weight 0.5) | outlier **rejected** (residual 50.0 px), rest of graph **exact, 0 px** deviation (solve 0.25 ms) |
| Distributed loop: 4-cycle, one edge off by 20 px | no edge rejected (each edge residual ≈5 px < 6 px gate); max displacement 10 px — the loop error is **distributed, documented** (solve 0.11 ms) |

This matches the M2 contract: the per-edge residual gate (6 px) is designed
for gross single-edge outliers; a closure error spread over a cycle is
reported as displacement, not as a rejection.

**Solve timing vs N** (chain graph, best of 11 runs, µs):

| N | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| µs | 52.1 | 72.4 | 103.3 | 175.9 |

Sub-linear per tile (pure Python, integer variables); at N = 16 the full solve
is well under 0.2 ms, so the pairwise `match_pair` cost dominates any realistic
session.

## 3. Real pair — `ragazzo_triste` (area1 altosx × area2 tris altodx)

- Provenance: both tile npz files' sha256 **match the mosaic OME-TIFF
  provenance inputs** (checked in the run); orientations from provenance,
  base from provenance transforms: **base = (−123, 5)**.
- Shapes (oriented): A 140×277×500, B 142×175×500 (500 energy channels);
  read time 0.305 s.
- Feature windows auto-chosen (pair-level, common range): **10.632 / 15.603 /
  18.089 keV**; search ±32 px, 4152 of 4225 shifts scored (overlap/mask).

| | total only | multi |
|---|---|---|
| best shift | (−24, −14) | (−25, −14) |
| best score | 0.9000 | 0.8719 |
| baseline (manual) score | 0.1402 | 0.3972 |
| x ridge width / identifiable | 46 px / **False** | 65 px / **False** |
| y ridge width / identifiable | 1 px / **True** | 1 px / **True** |
| cold feature ms | 11.1 | 15.1 |
| cold / warm match ms | 332.6 / 330.2 | 667.5 / 772.0 |

- **The Phase I finding is reproduced:** the landscape is a broad ridge in x
  (ridge width 46 px total / 65 px multi — far above the 9 px identifiability
  threshold) and a sharp 1-px peak in y. The figure (`real_pair_landscape.png`)
  shows the flat x-plateau directly: the six top candidates all share
  `sy = −14` with scores within 0.024 of each other.
- **No unambiguous exact x shift is claimed** — there is no ground truth
  supplied with the data, and the data do not locate x. The y correction
  (sy = −14 relative to base `(−123, 5)`) is identifiable and stable between
  feature sets.
- The multi windows sharpen the y peak but cannot sharpen x: the ambiguity is
  in the data (horizontal repetition of the painting texture), not in the
  feature choice.
- Spectral cosine at the top candidate: 0.9265 (multi) vs 0.9157–0.9171 for
  runners-up — consistent with a shared composition over the overlap; it does
  not resolve the x ambiguity, as expected.
- **Timing note:** the "warm" multi match (772 ms) ran slower than the cold
  one (667.5 ms) in this run — shared WSL CPU, no persistent cache exists in
  the pure core (caching is a UI-session concern). Cold feature build is
  15.1 ms, negligible against the 4152-shift exhaustive search.

## 4. Regression suite (in-run)

`pytest tests/ -q`: **169 passed, 1 skipped in 18.05 s** (skipped: optional
real-files reader test, data not present in the benchmark environment).

## 5. Interpretation

- The production core is **exact on everything it can be exact on** (96/96
  synthetic, exact graph recovery, outlier rejection) and **honest where the
  data are ambiguous** (real pair x-axis flagged non-identifiable, no claim).
- Costs are dominated by the exhaustive ±R pairwise search (~0.3–0.8 s per
  pair on these tile sizes); the graph layer adds ≤1.4 ms.
- Nothing in the benchmark requires GPU; peak RSS 275 MB includes the two
  oriented real cubes (~35 MB each) plus the 65×65×(2 feature sets) search.