"""M1 WebDAV tests: mocked HTTP only (no network). T14.

The session is dependency-injected; a fake records the calls and returns
canned PROPFIND/GET responses, so credential handling, bounds, redirect
policy and malformed-input behavior are all exercised offline.
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import pytest

from xrf_mosaic.data import fetch_file, list_directory

BASE = "https://dav.example.com/dav/files/ scans/"


class FakeResponse:
    def __init__(self, status, content=b"", history=()):
        self.status_code = status
        self.content = content
        self.history = list(history)

    def iter_content(self, chunk_size):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i:i + chunk_size]


class FakeSession:
    def __init__(self, handler):
        self.calls = []
        self._handler = handler

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        return self._handler(method, url, kw)

    def get(self, url, **kw):
        return self.request("GET", url, **kw)


def multistatus(*flat):
    entries = [flat[i:i + 3] for i in range(0, len(flat), 3)]
    parts = []
    for href, is_dir, size in entries:
        rt = ("<d:resourcetype><d:collection/></d:resourcetype>" if is_dir
              else "<d:resourcetype/>")
        gl = f"<d:getcontentlength>{size}</d:getcontentlength>" if size is not None else "<d:getcontentlength/>"
        parts.append(f"<d:response><d:href>{href}</d:href><d:propstat>"
                     f"<d:status>HTTP/1.1 200 OK</d:status>"
                     f"<d:prop>{rt}{gl}</d:prop></d:propstat></d:response>")
    return ('<?xml version="1.0"?><d:multistatus xmlns:d="DAV:">'
            + "".join(parts) + "</d:multistatus>").encode()


def make_list_session(body, status=207):
    sess = FakeSession(lambda method, url, kw: FakeResponse(status, body))
    return sess


def test_listing_success_with_dirs_and_relative_hrefs():
    body = multistatus(BASE, True, None,
                       BASE + "a.ome.tiff", False, 1234,
                       BASE + "b.fits", False, 5678,
                       "subdir/", True, None)
    sess = make_list_session(body)
    entries = list_directory(BASE, username="u", password="p", session=sess)
    names = [e.name for e in entries]
    assert names == ["a.ome.tiff", "b.fits", "subdir"]  # base collection excluded
    assert [e.size for e in entries] == [1234, 5678, None]
    assert [e.is_directory for e in entries] == [False, False, True]
    method, url, kw = sess.calls[0]
    assert method == "PROPFIND" and kw["headers"]["Depth"] == "1"
    assert kw["auth"] is not None  # basic auth actually sent
    assert entries[0].href == BASE + "a.ome.tiff"  # relative href resolved absolute


def test_listing_empty_folder():
    sess = make_list_session(multistatus(BASE, True, None))
    assert list_directory(BASE, session=sess) == []


def test_listing_401_and_403_are_permission_errors():
    for status in (401, 403):
        sess = make_list_session(b"", status=status)
        with pytest.raises(PermissionError, match=str(status)):
            list_directory(BASE, session=sess)


def test_listing_non_207_rejected():
    sess = make_list_session(b"<html>error</html>", status=500)
    with pytest.raises(ValueError, match="207"):
        list_directory(BASE, session=sess)


def test_listing_redirect_refused():
    sess = make_list_session(b"", status=302)
    with pytest.raises(ValueError, match="redirect"):
        list_directory(BASE, session=sess)


def test_listing_malformed_xml():
    sess = make_list_session(b"this is not xml")
    with pytest.raises(ValueError, match="malformed"):
        list_directory(BASE, session=sess)


def test_listing_bounded_entries():
    body = multistatus(BASE, True, None, BASE + "a.fits", False, 1,
                       BASE + "b.fits", False, 1, BASE + "c.fits", False, 1)
    sess = make_list_session(body)
    with pytest.raises(ValueError, match="entries"):
        list_directory(BASE, session=sess, max_entries=2)


def test_listing_bounded_response_bytes():
    sess = make_list_session(multistatus(BASE, True, None, BASE + "a.fits", False, 1))
    with pytest.raises(ValueError, match="MB limit"):
        list_directory(BASE, session=sess, max_bytes=10)


def test_fetch_success_writes_bytes_atomically(tmp_path):
    payload = b"fits-payload" * 100
    sess = FakeSession(lambda method, url, kw: FakeResponse(200, payload))
    dest = Path(tmp_path) / "sub" / "out.fits"
    result = fetch_file(BASE + "a.fits", dest, session=sess)
    assert result == dest and dest.read_bytes() == payload
    assert not list(Path(tmp_path).glob("*.part"))  # no temp leftovers


def test_fetch_oversize_leaves_no_file(tmp_path):
    sess = FakeSession(lambda method, url, kw: FakeResponse(200, b"x" * 1000))
    dest = tmp_path / "big.fits"
    with pytest.raises(ValueError, match="exceeds"):
        fetch_file(BASE + "a.fits", dest, session=sess, max_bytes=100)
    assert not dest.exists() and not list(tmp_path.glob("*.part"))


def test_fetch_http_error(tmp_path):
    sess = FakeSession(lambda method, url, kw: FakeResponse(404, b"nope"))
    with pytest.raises(ValueError, match="404"):
        fetch_file(BASE + "missing.fits", tmp_path / "x.fits", session=sess)


def test_fetch_cross_host_redirect_with_credentials_refused(tmp_path):
    class H:
        url = "https://other.example/steal"
    sess = FakeSession(lambda method, url, kw: FakeResponse(200, b"ok", history=(H(),)))
    with pytest.raises(ValueError, match="different host"):
        fetch_file(BASE + "a.fits", tmp_path / "x.fits", session=sess,
                   username="u", password="p")


def test_fetch_same_host_redirect_with_credentials_ok(tmp_path):
    class H:
        url = "https://dav.example.com/redirected/a.fits"
    sess = FakeSession(lambda method, url, kw: FakeResponse(200, b"ok", history=(H(),)))
    dest = fetch_file(BASE + "a.fits", tmp_path / "x.fits", session=sess,
                      username="u", password="p")
    assert dest.read_bytes() == b"ok"


@pytest.mark.parametrize("url", [
    "ftp://dav.example.com/dav",
    "https://",
    "https://user:pass@dav.example.com/dav",
])
def test_url_guards(url):
    with pytest.raises(ValueError):
        list_directory(url, session=make_list_session(b""))


def test_http_requires_allow_http():
    sess = make_list_session(multistatus("http://lan.local/dav/", True, None))
    with pytest.raises(ValueError, match="https required"):
        list_directory("http://lan.local/dav/", session=sess)
    assert list_directory("http://lan.local/dav/", session=sess, allow_http=True) == []