# MA-XRF mosaicing — scientific conventions

Status: **numerical definitions implemented in `processing/`; actual instrument
files and all serializations NOT YET VERIFIED.** User choices recorded 2026-11-28.

## 1. Coordinates and orientation

A raw cube has `(Y,X,D)` shape; `Y` is row (top -> bottom), `X` is column
(left -> right), `D` is the ADC/spectral axis. Calibration and rebinning do not
alter Y/X axes. Apply `np.rot90(cube,k,axes=(0,1))`, then `np.flip(axis=1)` if
flip-x, then `np.flip(axis=0)` if flip-y. Apply the identical operations to the
acquisition mask. No interpolation and no fractional pixels. `k` is in 0..3.

Transformed cube `i` is placed with **top-left** at `(x_i, y_i)` on a global
integer grid. Let `x_min=min_i x_i`, `y_min=min_i y_i`; output coordinates are
`X'=X-x_min`, `Y'=Y-y_min` and
`W_f=max_i(x_i+W'_i)-x_min`, `H_f=max_i(y_i+H'_i)-y_min`.
The global origin `(x_min,y_min)` is provenance metadata.

## 2. Energy grids

For tile `i`, `E_i[k]=m_i*k+q_i` (keV, zero-based channel k, `m_i>0`). The
physical meaning of **bin counts** is not the count at a point: source bin k
represents `[q_i+(k-1/2)m_i, q_i+(k+1/2)m_i]`.

Target bin edges are `linspace(min_i first_edge_i, max_i last_edge_i, D+1)`,
where `D` is the shared input depth. This covers the UNION of the source
energy ranges, avoiding truncated-bin losses. This choice may make target bins
coarser, diluting effective spectral resolution; do not claim resolution is
preserved. Store the target energy vector and derived `(m_f,q_f)`.

Let source bin `a` have count C_a and width w_a. Target bin `b` gets
`C_a * |intersection(bin_a, bin_b)| / w_a`. Sum over source bins. This is a
**piecewise-uniform photon density assumption inside each channel**; it is
conservative in total count to floating point precision. If the source
calibrations were already identical, no actual redistribution is required.
Do not apply rounding to intermediate rebinned cubes.

A calibration edit MUST invalidate cached integrated maps/spectra and any
previous alignment/export preview. Calibration status may become invalid even
when the original file had metadata m/q.

## 3. Masks and overlaps

`M_i[y,x]` is Boolean measured/unmeasured after orientation and placement.
Define `K(y,x)=sum_i M_i(y,x)` and `R_i(y,x,d)` as the count-conservingly
rebinned spectrum. The mosaic is

```
C_f(y,x,d) = 0                                       if K = 0
C_f(y,x,d) = floor(0.5 + sum_i(M_i*R_i)/K)           if K > 0
mask_f(y,x) = (K > 0)
```

The half-up rounding convention is deliberate (e.g., 0.5 -> 1, 2.5 -> 3).
The average is unweighted as requested. The source's acquisition mask, NOT
`R_i > 0`, controls coverage. `coverage` may be serialized separately from
mask when supported by the output schema; never replace the scientific mask
with a criterion based on XRF counts.

**Count conservation statement:** The rebin is conservative for each source
spectrum in floating precision; the subsequent **mean** and **round** need
not preserve total source or averaged counts exactly. This is not a bug.

## 4. Calibration against references

UI: m and q may come from supported metadata (edited only explicitly) or user
reference pairs `(ADC_peak, E_reference_keV)`. Two distinct pairs uniquely
fix m, q; for N>=3 use least squares and display residuals / fit quality.
Reject duplicate ADC references yielding singular slope. Reject m<=0 and
out-of-range/non-finite inputs. Preserve provenance: source metadata vs manual
vs reference-fit, numeric units and reference labels. No guessed energies.

A select-line menu and integration width in keV should use the common energy
bin grid once the datasets are harmonized. For partial intersection at line
window boundaries, choose either fractional edge integration (preferred and
consistent with rebinning) or explicitly document channel-centre selection.
Plotting an integrated preview never changes source cube or export counts.

## 5. General caveats

- Equal pixel pitch is assumed, not automatically verified without metadata.
- Independent acquisitions may differ in dwell time, detector response or
  incident flux. Plain count averaging is not exposure-normalized and should
  carry a note when acquisition metadata suggests different conditions.
- Source energy ranges may barely overlap, making union-grid spectral
  resolution poor. Warn about large bin-width changes; do not silently crop.
- Canvas colors/log intensity/opacity are visual only; they do not affect
  the output counts.
- `Tile` and `merge_tiles` in the template are a small-volume reference
  implementation; final big-data export MUST be bounded/chunked.
