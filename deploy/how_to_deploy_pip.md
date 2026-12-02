# Deploy with pip / PyPI

**Status: v0.1.0 (2026-12-02).** Distribution name: `xrf-mosaic`; import
name: `xrf_mosaic`; console command: `xrf-mosaic`. Publication is via GitHub
Actions Trusted Publishing (OIDC) — see `.github/workflows/publish.yml` and
`publish-testpypi.yml`. PyPI versions are **immutable**: a published number
is never republished.

## End-user install

```bash
python -m venv .venv
# Linux/macOS
. .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install xrf-mosaic               # core
python -m pip install "xrf-mosaic[webdav]"     # + WebDAV data source
python -m pip install ipykernel                # only for the Jupyter kernel
python -m ipykernel install --user --name xrf-mosaic \
  --display-name "Python (xrf-mosaic)"
```

Run:

```bash
xrf-mosaic               # serves the UI on 0.0.0.0:8765
# or: python -m xrf_mosaic (identical)
```

Then open `http://localhost:8765` in a browser. For a Jupyter-inline session,
select the `xrf-mosaic` kernel and open `example.ipynb` (self-contained
walkthrough on synthetic tiles).

- core deps: `numpy`, `dash`, `plotly`, `dash-bootstrap-components`,
  `chnet-xrf-raw-data-converter[fits]` (xrfraw readers/writers);
- extra `[webdav]`: `requests` (WebDAV source in stage 1). Without it the
  package still imports; only the WebDAV path requires it;
- `ipykernel` is separate, only for the named Jupyter kernel.

From a uv project: `uv add xrf-mosaic` (or `xrf-mosaic[webdav]`), then
`uv run xrf-mosaic`.

## Release procedure (per version)

Agent side (in the repo):

1. Bump `version` in `pyproject.toml` and `CITATION.cff`
   (`version` + `date-released`).
2. `uv lock` (CI gates on `uv sync --locked`).
3. Full test suite green.
4. Commit `release: bump to X.Y.Z`, push `master`, tag `vX.Y.Z` on the bump
   commit, push the tag.

User side (GitHub web UI, in order):

5. Actions tab → **Publish to TestPyPI** → Run workflow → input
   `tag: vX.Y.Z`.
6. Agent verifies the TestPyPI artifact in a scratch venv (install + smoke).
7. Actions tab → **Publish to PyPI** → Run workflow → same tag.
8. Agent verifies the PyPI artifact, then cuts the GitHub Release
   (`## Novità` + `## Install` notes).

## One-time Trusted Publishing setup (user, web UI)

TODO once (before the first dispatch):

1. `https://pypi.org/manage/project/xrf-mosaic/publishing/` → add a GitHub
   App publisher: repo `androbomb/chnet-xrf-mosaic-builder`, environment
   `pypi`.
2. Same on `https://test.pypi.org/manage/project/xrf-mosaic/publishing/`,
   environment `testpypi`.
3. GitHub repo → Settings → Environments → create `pypi` and `testpypi`
   (no protection rules needed).

## Verification on a target host

Install into a scratch venv, then: `python -c "import xrf_mosaic"` (version
print), `xrf-mosaic` (serves on 8765), open the four stages in a browser,
round-trip one mosaic (NPZ / HDF5 / OME-TIFF / FITS) and check the read-back
provenance. Mark VERIFIED only after recording command, date and outcome in
`docs/to_do.md`.