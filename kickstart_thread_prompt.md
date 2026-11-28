# Kickstart prompt — paste directly into your coding agent

Edit only `«PROJECT_ROOT»`; if it is the current working directory, replace
`«PROJECT_ROOT»` with the actual path. Paths to sample data or local checkouts
are optional: the agent must report missing references rather than inventing
them. This prompt asks **first for M0** and, after user approval, for M1-M5.

---

```text
Voglio realizzare MA-XRF Mosaic Builder, una nuova applicazione Dash/Jupyter
basata sul template di questo repository.

Working directory: «PROJECT_ROOT». Verificala con pwd/ls/stat prima di tutto.
Leggi integralmente AGENTS.md, operational_plan.md, scientific_notes.md,
docs/data_contract.md, docs/ui_spec.md, docs/test_plan.md, README.md,
to_do.md e timeline.md. NON trattare il codice scaffold come un'app finita.

Obiettivo scientifico: da N cubi MA-XRF (Y_i,X_i,D), spazialmente diversi ma
con lo stesso D, ricostruire un cubo unico (Y_f,X_f,D). Le trasformazioni
consentite sono traslazioni intere, rotazioni 0/90/180/270 e flip X/Y;
risoluzione spaziale uguale. Le calibrazioni E_i[k]=m_i*k+q_i possono essere
diverse. Armonizza gli spettri con rebin energetico conservativo per overlap
fra bin su griglia di destinazione D-bin che copra l'UNIONE degli intervalli.
Mantieni una mask di acquisizione separata dai conteggi. Nelle zone non
misurate output 0, nelle zone con 1 mappa usa il conteggio, negli overlap
usa media aritmetica sulle sole mappe che hanno misurato quel pixel,
con arrotondamento finale half-up a intero e controlli di overflow.

UI: stesso stile di dash-xrf-visualizer (dbc DARKLY, #4196B4), usabile in
Jupyter, quattro sezioni verticali/collassabili:
(1) path locale o directory WebDAV con username/password facoltativi,
    Fetch data con SOLA lista metadata dei file compatibili;
(2) checklist dei file inizialmente tutti selezionati, Open selected data;
(3) per ogni cubo: mappa totale | spettro totale | m/q e selezione dei
    riferimenti per calibrazione, badge All calibrated: True/False aggiornato,
    Align maps attivo solo se tutte le calibrazioni sono valide;
(4) canvas ampio con movimenti/rotazioni/flip delle singole mappe, selettore
    di riga caratteristica XRF + finestra energetica in keV, opacità, reset,
    output NPZ/H5/OME-TIFF/FITS (default OME-TIFF), pulsante Generate single
    MA-XRF. N deve essere arbitrario: non codificare 4 tiles nel canvas.

Formato dati: (Y,X,D) in .npz, .h5, .ome.tif[f], .fits.
Preferisci le API di chnet-xrf-raw-data-converter (xrfraw >=0.1.4) per
lettura/scrittura e i componenti verificati di dash-xrf-visualizer per
righe XRF e reference-point calibration. CHerakoi è solo riferimento UX.
Non duplicare parser/serializer senza un motivo verificato. Niente JAX
obbligatorio. I cubi restano server-side: al browser trasferisci solo
preview 2D. Sicurezza: credenziali WebDAV mai in dcc.Store/client storage,
log o manifest; verifica HTTPS/redirect/SSRF e limiti su download/directory.

Riferimenti pubblici:
- https://github.com/androbomb/dash-xrf-visualizer
- https://github.com/androbomb/chnet-xrf-raw-data-converter
- https://github.com/cherakoi/cherakoi.github.io

I file in src/xrf_mosaic/processing/ e i test attuali costituiscono il
riferimento numerico per piccoli cubi, NON il writer streaming definitivo.
Leggili e correggi solo eventuali problemi dimostrabili dai test.

M0, per adesso SOLO AUDIT IN LETTURA:
1. Esamina le API pubbliche e, se accessibili, le sorgenti dei 3 progetti;
   produci KEEP/ADAPT/ADD/DEFER e verifica license e compatibilità versioni.
2. Specifica un adapter minimo ai Dataset di xrfraw e ai 4 formati, con
   metadati m/q/mask; segnala esplicitamente eventuali API non verificabili.
3. Valuta l'interazione del canvas (Plotly o JS minimale, giustifica), lo
   schema di sessione multiutente e la strategia di writer a chunk.
4. Controlla le invarianti scientifiche, i test sintetici e gli aspetti
   ambigui dei file reali (se presenti solo metadata/piccoli campioni).
5. Proponi piano M1-M5 con file, modifiche, test, criteri di accettazione,
   gestione risorse e rischi. Aggiorna il piano solo dopo mia approvazione.

Quando avrai esposto l'M0, FERMATI e presentami il piano. Dopo il mio via,
implementa per milestone, mantieni to_do/timeline ed esegui test reali.
Nessuna pubblicazione PyPI, nessun push remoto, nessuna cancellazione dei
riferimenti senza mia autorizzazione esplicita.
```
