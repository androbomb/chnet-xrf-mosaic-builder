# Fase II-A — Benchmark di ricerca locale su una coppia MA-XRF reale

**Stato:** eseguito il 2026-12-02 con uno script numerico standalone. Non è stato applicato alcuno spostamento al mosaico. **La correttezza dell'allineamento non è stata validata contro una ground truth.**

## File verificati e prerequisiti

- Area 1 NPZ: `(140,277,500)` `float32`, solo campo `img`.
- Area 2 NPZ: `(142,175,500)` `float32`, solo campo `img`.
- Mosaico OME-TIFF: `(500,542,441)` in ordine TIFF `CYX`, che rappresenta un cubo spaziale `(542,441,500)` in `YXC`.
- Entrambi gli hash SHA-256 dei tile corrispondono alla provenienza integrata nel mosaico.
- Le calibrazioni usate nel mosaico sono `m_1≈0.07537362637, q_1≈0.5263076923` e `m_2=0.0753736, q_2=0.526308` keV/canale.
- Entrambi i tile hanno orientamento manuale `rot90=2`; le posizioni iniziali in coordinate globali sono A=(527,416) e B=(404,421). Offset di B relativo ad A = `(-123,+5)` px, overlap iniziale = **7020 pixel**.
- I file NPZ non dispongono di mask: la provenienza del mosaico dice esplicitamente "fully acquired (no mask in file)". Per questi benchmark si assume quindi mask interamente acquisita. La produzione dovrà rispettare maschere reali.

## Metodo testato (non proposta automatica di correzione)

- Rotazioni applicate come metadata, mai ottimizzate.
- Mappe `float32` estratte da conteggi **originali**, in finestre comuni calibrate: `total`, circa `10.48 keV` e `12.51 keV` (semiampiezza 0.20 keV).
- Score = media del Pearson NCC sulle tre mappe, calcolato nella regione d'intersezione dipendente dalla traslazione candidata.
- Ricerca di tutte le traslazioni intere `(dx,dy)` entro ±32 px dalla posizione iniziale; almeno 2500 pixel in overlap. Il totale dei candidati validi dipende dagli extent.
- Test indipendente sui finalisti usando mappe attorno a 3.69 e 6.41 keV e mean cosine degli spettri con radice quadrata dei conteggi su fino a 512 pixel.

## Risultati realmente misurati

| Operazione (CPU ambiente di verifica) | Tempo (s) |
|---|---:|
| Lettura XML TIFF (solo metadata), NPZ e due SHA-256 | 0.280 |
| Costruzione delle 5 mappe spettrali | 0.031 |
| Ricerca locale NCC 3 feature | **0.566** |
| Validazione dei 8 massimi distinti | 0.062 |

Numeri di una singola esecuzione (variabili con la macchina; non è il tempo end-to-end di Dash). `pair_results.json` contiene i valori esatti. Il nucleo numerico richiede poco tempo per questa coppia; non dimostra scalabilità a tile da milioni di pixel o al grafo con decine di tile.

| Posizione candidata Δ(x,y) rispetto alla manuale | NCC training | Overlap | NCC su feature tenute fuori |
|---|---:|---:|---:|
| (0,0) | 0.413 | 7020 | n.d. |
| **(-24,-14)** | **0.924** | **3724** | **0.974** |
| (+3,-14) | 0.888 | 7315 | 0.774 |
| (-6,-14) | 0.888 | 6118 | 0.820 |
| (+9,-14) | 0.886 | 8113 | 0.741 |

**Rischio scientifico importante:** la score landscape ha una fascia (*ridge*) quasi orizzontale: tutti i 65 valori esplorati di `Δx` a `Δy=-14` presentano NCC entro **0.05** dal massimo. Il risultato è assai più discriminante per `y` che per `x`. La differenza fra prima e seconda soluzione a x distante è modesta; il massimo assoluto favorisce una regione con overlap più piccolo. La validazione su picchi non utilizzati nel fitting è coerente con la prima candidata, ma non fornisce ground truth geometrica.

**Conseguenza per l'algoritmo:** non equiparare NCC alto a confidence alta; penalizzare o segnalare overlap insufficiente e soprattutto distinguere l'incertezza su x rispetto a quella su y. Un ottimizzatore che applicasse automaticamente (-24,-14) soltanto perché massimizza NCC sarebbe prematuro. Questa coppia è un test ideale di `ambiguous horizontal matching`.

## Prestazioni e impostazione lean

- Per tile di queste dimensioni basta già una ricerca locale 2D esaustiva e *warm-cache*; non introdurre GPU/JAX/FFT senza un benchmark favorevole.
- Per tile grandi: filtrare il grafo degli overlap, downsampling del **dato numerico** per la ricerca coarse, poi raffinamento su piccole ROI native. Non utilizzare la preview colorata del canvas.
- L'ottimizzazione di grafo è piccola rispetto al matching: lavorare sui vettori di shift stimati, non sugli interi cubi 3D.
- Regola CPU-first: costo di feature/cold-cache separato dal costo dei matching/warm-cache, e misure RSS per scalabilità.

## Limiti del test

- Solo due scansioni: non è verificabile alcun ciclo di grafo.
- Nessuna verifica dell'allineamento reale contro coordinate certificate dall'operatore.
- La validazione spettrale su un sottoinsieme non costituisce un criterio probabilistico di confidenza calibrato.
- Maschere assenti nei file originali: il loro caso è coperto da test sintetico, non da file reali.
- Non si è misurato un ricampionamento spettrale non identico: le calibrazioni della coppia sono quasi uguali.

**Raccomandazione:** usare i dati per prototipare il matching a coppie e la politica di rifiuto; richiedere 1–2 ulteriori scan originali prima dei test su loop closure del grafo.
