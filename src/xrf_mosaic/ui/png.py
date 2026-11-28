"""Minimal PNG encoder (grayscale/RGB(A) uint8), stdlib only.

The preview pipeline must not pull in matplotlib/PIL; a 4-chunk PNG writer
is the cheapest correct way to send server-rendered 2D previews to the
browser (ui_spec: no raw cubes to client).
"""
from __future__ import annotations

import struct
import zlib

import numpy as np

__all__ = ["write_png"]


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(arr: np.ndarray) -> bytes:
    """Encode a uint8 HxW (gray), HxWx3 (RGB) or HxWx4 (RGBA) array as PNG."""
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        raise ValueError(f"write_png expects uint8, got {a.dtype}")
    if a.ndim == 2:
        color_type, channels = 0, 1
    elif a.ndim == 3 and a.shape[2] == 3:
        color_type, channels = 2, 3
    elif a.ndim == 3 and a.shape[2] == 4:
        color_type, channels = 6, 4
    else:
        raise ValueError(f"write_png supports HxW, HxWx3 or HxWx4, got {a.shape}")
    h, w = a.shape[:2]
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))  # filter type 0 per scanline
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(raw, 6))
            + _chunk(b"IEND", b""))