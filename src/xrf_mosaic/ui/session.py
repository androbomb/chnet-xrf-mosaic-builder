"""Server-side session state (M4).

One :class:`Session` per browser tab, keyed by an unguessable token issued
on first contact. All state — including WebDAV credentials — lives in
process memory only and expires after ``ttl`` seconds of inactivity; client
components receive non-secret identifiers and small rendering values only
(ui_spec: "client stores contain only non-secret small identifiers").

No shared state: two sessions never see each other's cubes, credentials or
transforms (T20).
"""
from __future__ import annotations

import secrets
import threading
import time

DEFAULT_TTL = 3600.0


class Session:
    """All per-user state. Mutate only through logic functions (single
    process; callbacks run in worker threads, so store-level ops are
    lock-protected but Session fields are touched by one callback at a
    time per session by Dash's per-callback dispatch)."""

    def __init__(self) -> None:
        self.id: str = secrets.token_urlsafe(16)
        self._created = time.monotonic()
        self.last_seen = self._created

        # --- stage 1: data access -------------------------------------
        self.webdav_url: str | None = None
        self.webdav_username: str | None = None
        self.webdav_password: str | None = None
        self.local_directory: str | None = None
        self.allow_http: bool = False
        self.entries: list[dict] = []      # {name, href, size, is_directory}
        self.fetch_status: str | None = None  # "ok" | "error"
        self.fetch_error: str | None = None

        # --- stage 2: loaded cubes ------------------------------------
        self.cubes: list = []              # XrfCube, in selection order
        self.cube_names: list[str] = []
        self.cube_errors: dict[str, str] = {}  # name -> error message

        # --- stage 3: calibration -------------------------------------
        # per tile index: {"m": float|None, "q": float|None, "provenance": str,
        #                  "residual": float|None, "n_points": int|None}
        self.cal: dict[int, dict] = {}

        # --- stage 4: alignment + export ------------------------------
        # per tile index: {"x": int, "y": int, "rot90": int, "flip_x": bool, "flip_y": bool,
        #                  "visible": bool, "opacity": float}
        self.transforms: dict[int, dict] = {}
        self.align_ready: bool = False
        self.window: tuple | None = None   # (line_name, E_centre_keV, width_keV) or None
        self.window_ver: int = 0           # bumped on every window change (canvas repaint)
        self.export_status: dict | None = None
        # last generated mosaic file: (file name, absolute path), for /download
        self.last_output: tuple[str, str] | None = None
        self.last_meta: tuple[str, str] | None = None

        # --- stage 4 (phase2 M3): registration bookkeeping -------------
        # Bumped by every accepted transform change (set_transform, apply,
        # undo). An optimise_placing proposal stores the version it was
        # computed from; apply is refused if the version has moved, so a
        # slow run can never silently overwrite a concurrent user edit.
        self.transforms_ver: int = 0
        # Atomic deep copy of all transforms captured right before an
        # Optimise placing is applied; the single Undo target. Cleared by
        # any manual placement edit (x/y/rot90/flip) or by Undo itself.
        self.undo_snapshot: dict[int, dict] | None = None
        # Pure result of the last optimise_placing run (never mutates tile
        # placements); consumed by apply_proposal.
        self.pending_proposal: dict | None = None

    def touch(self) -> None:
        self.last_seen = time.monotonic()


class SessionStore:
    """Thread-safe token -> Session map with TTL expiry."""

    def __init__(self, ttl: float = DEFAULT_TTL) -> None:
        self.ttl = ttl
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get_or_create(self, token: str | None) -> tuple[Session, bool]:
        """Return (session, is_new). Unknown/None tokens create a session.

        A stale client token (server restarted, state wiped) is REUSED for the
        fresh session so the client keeps working with its stored identifier
        instead of leaking a new session per callback.
        """
        self._purge()
        with self._lock:
            if token and token in self._sessions:
                s = self._sessions[token]
                s.touch()
                return s, False
            s = Session()
            if token and len(token) == len(s.id):
                s.id = token
            self._sessions[s.id] = s
            return s, True

    def get(self, token: str | None) -> Session | None:
        if not token:
            return None
        with self._lock:
            s = self._sessions.get(token)
        if s is None:
            return None
        s.touch()
        return s

    def _purge(self) -> None:
        now = time.monotonic()
        with self._lock:
            dead = [t for t, s in self._sessions.items() if now - s.last_seen > self.ttl]
            for t in dead:
                del self._sessions[t]

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)