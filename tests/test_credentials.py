"""T20: credentials never leave the server.

The WebDAV password/username are stored only in the server-side Session.
These tests run the real callback-level logic (``logic.fetch_listing``)
against an injected fake HTTP session — no network — and assert that the
returned payload (the only thing that reaches the browser) and the error
strings contain no credential material, and that sessions are isolated.
"""
from __future__ import annotations

import json

import pytest

from xrf_mosaic.ui import logic
from xrf_mosaic.ui.session import Session, SessionStore

PASSWORD = "***"
USER = "alice"
URL = "https://dav.example.com/dav/scans/"


class FakeResponse:
    def __init__(self, status, content=b""):
        self.status_code = status
        self.content = content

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


def multistatus(*flat):
    entries = [flat[i:i + 3] for i in range(0, len(flat), 3)]
    parts = []
    for href, is_dir, size in entries:
        rt = ("<d:resourcetype><d:collection/></d:resourcetype>" if is_dir
              else "<d:resourcetype/>")
        gl = (f"<d:getcontentlength>{size}</d:getcontentlength>" if size is not None
              else "<d:getcontentlength/>")
        parts.append(f"<d:response><d:href>{href}</d:href><d:propstat>"
                     f"<d:status>HTTP/1.1 200 OK</d:status>"
                     f"<d:prop>{rt}{gl}</d:prop></d:propstat></d:response>")
    return ('<?xml version="1.0"?><d:multistatus xmlns:d="DAV:">'
            + "".join(parts) + "</d:multistatus>").encode()


def test_success_payload_carries_no_credentials():
    body = multistatus(URL, True, None, URL + "a.ome.tiff", False, 100)
    http = FakeSession(lambda m, u, kw: FakeResponse(207, body))
    s = Session()
    out = logic.fetch_listing(s, None, URL, USER, PASSWORD, session=http)
    assert out["status"] == "ok"
    # credentials are kept server-side in the session ...
    assert s.webdav_password == PASSWORD
    assert s.webdav_username == USER
    # ... and never appear in the client-facing payload
    blob = json.dumps(out)
    assert PASSWORD not in blob
    assert USER not in blob
    # the stored entries (consumed by later stages) hold no credential keys
    for e in s.entries:
        assert set(e) <= {"name", "href", "size"}
        assert PASSWORD not in json.dumps(e)


def test_auth_failure_message_carries_no_credentials():
    http = FakeSession(lambda m, u, kw: FakeResponse(401, b"<html>Unauthorized</html>"))
    s = Session()
    out = logic.fetch_listing(s, None, URL, USER, PASSWORD, session=http)
    assert out["status"] == "error"
    blob = json.dumps(out) + str(s.fetch_error)
    assert PASSWORD not in blob
    assert USER not in blob


def test_sessions_are_isolated():
    store = SessionStore(ttl=60)
    s1, _ = store.get_or_create(None)
    s1.webdav_password = PASSWORD
    s1.webdav_username = USER
    s2, _ = store.get_or_create("another-client-token")
    assert s2 is not s1
    assert s2.webdav_password is None
    assert s2.webdav_username is None
    assert s2.cubes == []


def test_switching_to_local_source_clears_stored_credentials(tmp_path):
    (tmp_path / "x.npz").write_bytes(b"")  # listing is metadata-only; content unused
    s = Session()
    s.webdav_url, s.webdav_username, s.webdav_password = URL, USER, PASSWORD
    out = logic.fetch_listing(s, str(tmp_path), None, None, None)
    assert out["status"] == "ok"
    assert s.webdav_password is None
    assert s.webdav_username is None
    assert s.webdav_url is None


def test_local_listing_payload_carries_no_credentials(tmp_path):
    (tmp_path / "x.npz").write_bytes(b"")
    s = Session()
    out = logic.fetch_listing(s, str(tmp_path), None, None, None)
    assert out["status"] == "ok"
    assert PASSWORD not in json.dumps(out)
    assert USER not in json.dumps(out)