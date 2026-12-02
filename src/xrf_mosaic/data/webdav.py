"""Server-side WebDAV access: metadata-only listing and bounded fetch (M1).

Security model (docs/data_contract.md):
- only http(s) URLs; https required unless ``allow_http=True`` (local LAN);
- credentials only via arguments, never parsed from the URL, and a redirect
  to a different host while authenticated is refused (credentials never
  follow cross-host redirects);
- ``list_directory`` issues PROPFIND Depth:1 and parses only metadata — it
  never opens or downloads cube bytes;
- bounded listing (max_entries, response bytes) and bounded fetch
  (max_bytes, timeout); downloads stream to a temp file and rename
  atomically, so a refused/failed fetch leaves no partial file.

The ``session`` argument is dependency-injected for testing; when omitted a
``requests.Session`` is used (``requests`` is the optional ``webdav`` extra).
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse, urljoin

DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_FILE_BYTES = 2 * 1024 ** 3
DEFAULT_MAX_LISTING_BYTES = 20 * 1024 ** 2
DEFAULT_MAX_ENTRIES = 10_000

_DAV = "{DAV:}"
_PROPFIND_BODY = (
    b'<?xml version="1.0"?>'
    b'<d:propfind xmlns:d="DAV:"><d:prop>'
    b'<d:resourcetype/><d:getcontentlength/>'
    b'</d:prop></d:propfind>'
)


@dataclass(frozen=True)
class WebdavEntry:
    """One listed resource: name, absolute URL, size (None for dirs), kind."""

    name: str
    href: str
    size: int | None
    is_directory: bool


def _check_url(url: str, allow_http: bool) -> urlparse:
    p = urlparse(url)
    if p.scheme == "https":
        pass
    elif p.scheme == "http" and allow_http:
        pass
    else:
        hint = "" if allow_http else " (https required; allow_http=True for local http)"
        raise ValueError(f"WebDAV URL must be http(s) with a host, got {url[:60]!r}{hint}")
    if not p.hostname:
        raise ValueError(f"WebDAV URL has no host: {url[:60]!r}")
    if p.username or p.password:
        raise ValueError("do not embed credentials in the URL; use username/password arguments")
    return p


def _default_session():
    import requests
    return requests.Session()


def _basic_auth(username: str | None, password: str | None):
    if not username and not password:
        return None
    import requests
    return requests.auth.HTTPBasicAuth(username or "", password or "")


def _chunks(resp):
    if hasattr(resp, "iter_content"):
        return resp.iter_content(chunk_size=65536)
    return [resp.content]


def _read_bounded(resp, max_bytes: int, what: str) -> bytes:
    out, total = [], 0
    for chunk in _chunks(resp):
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"WebDAV {what} exceeds {max_bytes // (1024 * 1024)} MB limit")
        out.append(chunk)
    return b"".join(out)


def list_directory(url: str, *, username: str | None = None, password: str | None = None,
                   session=None, timeout: float = DEFAULT_TIMEOUT,
                   max_entries: int = DEFAULT_MAX_ENTRIES,
                   max_bytes: int = DEFAULT_MAX_LISTING_BYTES,
                   allow_http: bool = False) -> list[WebdavEntry]:
    """PROPFIND Depth:1 listing: metadata only, never opens cube bytes.

    Returns regular files and subdirectories (flagged), excluding the base
    collection itself. Raises ValueError/PermissionError with an actionable
    message on rejected URLs, auth failures, non-207 or malformed responses.
    """
    _check_url(url, allow_http)  # validation only; parsed result unused here
    sess = session if session is not None else _default_session()
    auth = _basic_auth(username, password)
    resp = sess.request("PROPFIND", url, data=_PROPFIND_BODY,
                        headers={"Depth": "1", "Content-Type": "application/xml"},
                        timeout=timeout, auth=auth, allow_redirects=False)
    if 300 <= resp.status_code < 400:
        raise ValueError("PROPFIND redirect refused (credentials never follow redirects)")
    if resp.status_code in (401, 403):
        raise PermissionError(f"WebDAV: HTTP {resp.status_code} — check URL and credentials")
    if resp.status_code != 207:
        raise ValueError(f"WebDAV: expected 207 Multi-Status, got HTTP {resp.status_code}")
    try:
        root = ET.fromstring(_read_bounded(resp, max_bytes, "listing response"))
    except ET.ParseError as e:
        raise ValueError(f"WebDAV: malformed multistatus XML: {e}") from e

    base_href = url.rstrip("/")
    entries: list[WebdavEntry] = []
    for response in root.findall(f"{_DAV}response"):
        href_el = response.find(f"{_DAV}href")
        if href_el is None or not (href_el.text or "").strip():
            continue
        abs_href = urljoin(url, unquote(href_el.text.strip()))
        if abs_href.rstrip("/") == base_href:  # the base collection itself
            continue
        is_dir, size = False, None
        propstat = response.find(f"{_DAV}propstat")
        prop = propstat.find(f"{_DAV}prop") if propstat is not None else None
        if prop is not None:
            rt = prop.find(f"{_DAV}resourcetype")
            is_dir = rt is not None and rt.find(f"{_DAV}collection") is not None
            gl = prop.find(f"{_DAV}getcontentlength")
            if gl is not None and (gl.text or "").strip().isdigit():
                size = int(gl.text.strip())
        name = unquote(urlparse(abs_href).path).rstrip("/").rsplit("/", 1)[-1] or abs_href
        entries.append(WebdavEntry(name=name, href=abs_href, size=size, is_directory=is_dir))
        if len(entries) > max_entries:
            raise ValueError(f"WebDAV listing exceeds {max_entries} entries (bounded listing)")
    return entries


def fetch_file(url: str, dest: str | Path, *, username: str | None = None,
               password: str | None = None, session=None, timeout: float = DEFAULT_TIMEOUT,
               max_bytes: int = DEFAULT_MAX_FILE_BYTES,
               allow_http: bool = False) -> Path:
    """GET one file to ``dest`` (streamed, bounded, atomic rename).

    Raises ValueError on rejected URLs, non-200 responses, oversize
    downloads, or a cross-host redirect while authenticated.
    """
    p = _check_url(url, allow_http)
    sess = session if session is not None else _default_session()
    auth = _basic_auth(username, password)
    resp = sess.get(url, auth=auth, stream=True, timeout=timeout)
    if auth is not None:
        for prev in getattr(resp, "history", ()):
            if urlparse(str(getattr(prev, "url", ""))).hostname != p.hostname:
                raise ValueError("refusing to send credentials to a different host after redirect")
    if resp.status_code != 200:
        raise ValueError(f"WebDAV fetch failed: HTTP {resp.status_code} for {url[:60]!r}")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=dest.name + ".", suffix=".part", dir=dest.parent)
    total = 0
    try:
        with os.fdopen(fd, "wb") as f:
            for chunk in _chunks(resp):
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"WebDAV download exceeds {max_bytes // (1024 * 1024)} MB limit")
                f.write(chunk)
        os.replace(tmp, dest)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return dest