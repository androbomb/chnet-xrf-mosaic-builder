# Fase I — Audit Ponytail essenziale (pre-feature)

**Data:** 2026-12-02  
**Target:** `xrf-mosaic` 0.1.0, repository <https://github.com/androbomb/chnet-xrf-mosaic-builder>  
**Stato:** audit statico mirato su codice pubblico, verificato incrociando i metadati OME-TIFF reali; **fix non applicati al repository**, full suite e browser E2E non eseguiti. Severity: soltanto HIGH / MEDIUM. Le osservazioni non sono tutte bug riprodotti in un checkout.

## HIGH-01 — Ricampionamento 3D ripetuto e cap di memoria incompleto

File `src/xrf_mosaic/processing/mosaic.py`, `merge_tiles()`, circa righe 66–140.

Nel loop sugli output row bands, alla riga 121 il codice invoca `conservative_rebin(cube, edges, target)` **sull'intero input 3D**, prima di usare `rebinned[s0:s1]`. Per un input che interseca B bande, il ricampionamento del cubo completo viene rifatto fino a B volte e i temporanei sono proporzionali al cubo intero. Il modello di memoria del commento e del preflight (righe 74–103) conta l'output e una banda di accumulatore, ma non questi temporanei, né tutte le copie per media/rounding.

**Minimal fix:** calcolare prima `a0/a1/s0/s1`, quindi effettuare il rebin di `cube[s0:s1]` soltanto. Ove possibile, sfruttare operazioni in-place per media, rounding e maschera; rendere onesto/conservativo il budget di allocazione. Verificare che non si ricampioni una tile fuori dalla banda. Non introdurre multiprocessing/GPU in Fase I.

**Gate:** confronto bitwise del mosaico prima/dopo su tile piccoli con calibrazioni differenti, orientamenti, mask e overlap; misura RSS e timing su input che intersecano almeno 5 row-bands; prova cap basso che fallisce prima di allocazioni non ammesse.

## HIGH-02 — "Metadata only" calcola il mosaico completo

File `src/xrf_mosaic/ui/logic.py`, `export_metadata()`, circa righe 516–537: chiama `merge_tiles(tiles)` per ottenere shape, griglia, origine e conteggi. Il pulsante di sola esportazione metadati può quindi consumare risorse come l'export 3D completo e fallire con `MemoryError`, anche se basterebbe calcolare gli extent delle bounding box e gli energy edges.

**Minimal fix:** separare il calcolo della *geometria e griglia* dal merging effettivo, riusando l'helper per export reale e metadata-only. Il valore `n_events` esatto non è derivabile dai soli metadati geometrici quando ci sono overlap e rounding: segnalarlo come **unknown/None** nella modalità metadata-only; mai inventare uno zero o sommare i totali sorgente. Non creare buffer 3D per questa operazione.

**Gate:** `export_metadata` su stub con `merge_tiles` che lancia intenzionalmente: il metadata-only deve riuscire comunque. Test di congruenza tra geometria/griglia di JSON e output vero; assenza di 3D allocations monitorata; policy `n_events` esplicita.

## MEDIUM-03 — Parsing e mutazione non atomica delle trasformazioni

File `src/xrf_mosaic/ui/logic.py`, `set_transform()`, circa righe 282–305. Per `x/y`, `int(patch[key])` precede la verifica di interezza: `2.7 -> 2`, senza errori. `bool('false')` diventa `True` se un valore testuale arriva alla funzione. Se una patch ha più campi e il successivo è invalido, i precedenti vengono già scritti nel dict: la funzione può ritornare un errore lasciando lo stato parzialmente mutato. `float('nan')` per opacity passa il confronto `0 <= value <= 1` solo come `False` in Python; l'attuale check con `not` lo rifiuta, ma la validazione esplicita della finitezza rende il contratto robusto.

**Minimal fix:** convertire e validare tutti i campi in un **dict candidato** prima del commit; accettare per x/y solo numeri finiti matematicamente interi (anche stringhe numeriche integrali, se la UI le usa); richiedere booleani veri per flag, evitare coerzioni implicite; aggiornare `sess.transforms[i]` una sola volta.

**Gate:** `x=2.7` rifiutato, x invariato; `patch={'x':7,'opacity':2}` rifiutato, x invariato; falsi booleani non accettati come `True`; `NaN/inf` rifiutati; input JSON Dash validi invariati.

## MEDIUM-04 — Provenienza geometrica e spettrale semanticamente errata

File `src/xrf_mosaic/ui/logic.py`, `_build_metadata()`, circa righe 342–366, e `src/xrf_mosaic/processing/mosaic.py`, `_oriented()`, righe 38–45.

Il messaggio `recreate` descrive `rot90` **clockwise** e flip **pre-rotate**; il codice reale usa `numpy.rot90`, cioè **CCW**, seguito da flip sulle coordinate trasformate. Inoltre `source_energy_edges` viene popolato con estremi di `result.energy_edges` (griglia target), non con gli estremi effettivi della griglia energetica sorgente calcolata dalla calibrazione individuale.

**Minimal fix:** metadata conformi alle operazioni reali (`rot90` CCW, `flip_x/y` post-rotation). Per ogni input: `source_edges = energy_bin_edges(D, t.m, t.q)`, con estremi specifici di quella scansione, non di `result`. Test di ricostruzione da provenienza per tutte le 4 rotazioni e 4 combinazioni di flip su pattern asimmetrici, più calibrazioni differenti. La convenzione va anche chiarita nella UI se il comando manuale dichiara rotazione oraria.

**Osservazione sui dati reali:** lo stesso messaggio `recreate` errato è presente nei metadati OME-TIFF forniti. Le due scansioni caricate hanno entrambe `rot90=2`; a 180° il verso non è distinguibile, quindi per dimostrare la discrepanza servono pattern asimmetrici a 90°.

## MEDIUM-05 — FITS float32: precisione intera non garantita per conteggi grandi

`generate_mosaic()` verifica correttamente il round-trip e restituisce warning se i conteggi sono diversi; tuttavia il formato FITS è dichiarato in lettura/scrittura come `float32`. Sopra **2^24** un intero non è in generale rappresentabile esattamente. È un limite di contratto da rendere esplicito, non necessariamente un difetto nuovo del writer `xrfraw`.

**Gate:** test input con 16_777_217 conteggi, esportazione FITS e NPZ, verifica che il primo non venga etichettato come esatto e che la UI mostri correttamente il warning; impedire l'impressione che `FITS` sia lossless per tutti gli `uint32`. Se l'UX è già inequivocabile, registrare il limite senza refactoring.

## Esclusioni Ponytail

- Non modificare layout, naming, formattazione, import o backend se non necessari ai finding.
- Non sviluppare auto-registration nella stessa branch/PR della Fase I.
- Non cambiare la semantica scientifica: media sui pixel **acquisiti** inclusi zero veri, rebin conservativo prima del round-half-up finale, rot/flip solo manuali.

## Exit gate (NON ANCORA SUPERATO)

- Fix HIGH/MEDIUM applicati con unit regression tests.
- Test esistenti, test browser E2E e benchmark di memoria/verifica export eseguiti nel vero checkout.
- Esito prima/dopo e commit/tag baseline identificati; nessuna modifica della feature nella branch.

**Sorgenti consultate:**

- <https://raw.githubusercontent.com/androbomb/chnet-xrf-mosaic-builder/master/src/xrf_mosaic/processing/mosaic.py>
- <https://raw.githubusercontent.com/androbomb/chnet-xrf-mosaic-builder/master/src/xrf_mosaic/processing/calibration.py>
- <https://raw.githubusercontent.com/androbomb/chnet-xrf-mosaic-builder/master/src/xrf_mosaic/ui/logic.py>
- <https://pypi.org/project/xrf-mosaic/>
