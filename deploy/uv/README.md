# uv setup — M0 development scaffold

NOT TESTED in host environment. No JAX requirement.

```bash
uv sync
uv run python -m pytest -q
uv run python -m ipykernel install --user --name xrf-mosaic --display-name "Python (xrf-mosaic)"
```

The graphical scaffold is intentionally non-functional until M1-M5.
`uv run python -m xrf_mosaic` serves the disabled-action layout for visual QA.
Production deployment must additionally audit authentication, filesystem
access, large-cube RAM/disk, installed xrfraw writer APIs and session isolation.
