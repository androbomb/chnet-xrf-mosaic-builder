# Fase II — Feature inception proposta (DOPO gate Fase I)

## 1. Contratto immutabile

- L'utente definisce `rot90`, `flip_x/y`, e la posizione iniziale `(x,y)`; il registratore modifica solo x/y **interi**.
- Due modalità con un'unica implementazione numerica: **Selected tile** (una tile mobile, altre fisse) e **All tiles** (anchor fisso, altre tile connesse mobili).
- Raggio massimo per ciascun tile rispetto alla posizione iniziale, default ±32 px; opzioni ±16/±32/±64/±128. Nessuna correzione out-of-range.
- La UI offre `Optimise placing`, `Undo optimise` e **Inspect overlap** indipendente con ROI a risoluzione nativa (non PNG upscalato); no Before/After.
- La funzione Python pura restituisce una **proposta** e diagnostics: mai mutare la sessione dentro il solver.

## 2. Algorithmic MVP — sviluppare incrementalmente

**F2.1: cached 2D numeric features**. Usare intensità totale e 3–5 finestre in keV con buona varianza/contrasto comuni ai tile. Caching invalidato al cambio di calibrazione. Non scrivere copie ricampionate dei cubi interi. Mask di acquisizione separata: acquisito=0 counts è comunque valido.

**F2.2: local pairwise search**. Generare archi solo fra bounding boxes che possono sovrapporsi entro il raggio. Scartare overlap non informativo. Per tile piccoli: esaustivo ±R su 2D numeric arrays, masked multi-channel NCC. Per tile grandi: coarse-to-fine su ROI. Mantenere i top-K massimi spazialmente distinti; controprova spettrale su candidati finalisti. Pesi tra canali parametrizzati e normalizzati; evitare che il solo canale totale domini.

**F2.3: confidence non fittizia**. Verificare overlap effettivamente acquisito, varianza delle feature, distanza fra massimi distinti, stabilità dei risultati al cambiare delle feature e gradiente/curvatura della score landscape in x e y separatamente. La prova reale fornita mostra **ambiguity in x, better identifiability in y**; la feature non deve auto-spostare assi non identificabili senza informare l'utente. No percentuali tipo 95% se non calibrate empiricamente.

**F2.4: grafo**. Costruire vincoli di traslazione relativi per coppie affidabili; unico solve robust weighted least squares sulle variabili `(x_i,y_i)`, anchor fisso. Penalizzare grandi scostamenti dal posizionamento manuale (prior). Rifiutare archi inconsistente e componenti senza anchor. Arrotondare a pixel interi e verificare score finale prima dell'applicazione. Fino a un secondo refinement solo con evidenza di guadagno. La per-tile bound R deve essere verificata **dopo** il solve, non soltanto durante la ricerca delle coppie.

**F2.5: UI and Undo**. Scope selector Selected tile / All tiles; fixed anchor or moving tile; radius; progress status; status per tile `[dx,dy], overlap, confidence, accepted/rejected reason`. `Undo optimise` salva/restore in modo atomico snapshot completo dei transforms e z-order dove opportuno. Se l'utente muove manualmente un tile dopo l'ottimizzazione, definire esplicitamente la cronologia per evitare Undo che sovrascriva modifiche successive. Inspector separato: ROI a risoluzione pixel nativa, colormap/energia sincronizzate con canvas, pannello resize/zoom 1×/2×/4×/8×.

## 3. Minimal integration points

```text
src/xrf_mosaic/processing/registration.py  # pure feature extraction, match, graph solve
src/xrf_mosaic/ui/logic.py                 # calculate proposal, apply proposal, Undo
src/xrf_mosaic/ui/app.py                   # scoped controls, inspector, status
# assets/align.js only if existing JS cannot support inspector ROI natively
```

Keep result format explicit:

```python
RegistrationProposal(
    initial_positions={0: (0, 0), 1: (50, 20)},
    proposed_positions={0: (0, 0), 1: (48, 23)},
    anchor=0, scope='all',
    accepted_edges=[...], rejected_edges=[...],
    per_tile_quality={...}, diagnostics={...},
)
```

Example illustrates structure only — not a computed result from the supplied data.

## 4. Acceptance tests

1. Synthetic shifts known exactly, x/y translations only, with fixed manual orientations and flips.
2. Identical pixel size, counts integrated in identical keV windows despite per-scan different calibrated ADC grids.
3. Masks: acquired zero counts included, non-acquired excluded; low-overlap and flat/periodic regions rejected.
4. Poisson noise/intensity scaling robustness; compare total-only, 3-feature NCC and full-spectral finalist validation.
5. Real pair supplied: score landscape exhibits horizontal ambiguity; do not silently claim an unambiguous exact x shift.
6. Multi-node synthetic graph with cycles: exact recovery if edges consistent; robust handling of outliers, disconnections and integer rounding; anchor fixed.
7. Selected vs All modes use same solver and have correct fixed-node constraints; every correction bounded by R.
8. Browser E2E: mouse interaction, widget change, native ROI inspector, progress, Undo, race conditions, session isolation.
9. CPU wall time and peak RSS cold vs warm on representative data. Aspirational, not guaranteed: 1–3 s selected, 5–15 s all for ~8 tile with cache ready.
10. Existing merger/scientific export regression suite remains green; registration does not modify spectra or cubi.

## 5. Risk register

- **HIGH scientific:** high NCC on narrow overlap, ridge/weakly identifiable shift; prevent false confident auto-placement.
- **MEDIUM:** spectral similarity dominated by repeated pigment composition and background; require spatial texture and held-out spectral features.
- **MEDIUM:** source large: feature extraction / I/O could dominate; cache and never rebin entire cubes per candidate.
- **MEDIUM UI:** stale transform state during async run / subsequent manual edits; snapshot/version check before apply and Undo.

**Stop/go:** no production work before completion of Phase I.
