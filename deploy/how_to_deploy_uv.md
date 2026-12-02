# MA-XRF Mosaic Builder — uv / local venv

**Status: NOT TESTED here.** This builds/launches the **M0 visual scaffold only**, not the complete interactive mosaic application. Real file access, four-format export and session isolation remain M1-M5 work.

```bash
uv sync
uv run python -m pytest -q
uv run python -m xrf_mosaic
```

After M1-M5, verify on target host: Python version, mounted server-visible data directories, HTTPS and restricted WebDAV network destinations, per-user session isolation, Jupyter inline behavior (where relevant), bounded memory, four-format round-trip and numerical parity. Mark VERIFIED only after recording command, date and outcome in `docs/to_do.md`.