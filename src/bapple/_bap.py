"""The `.bap` container: a fixed header followed by one zlib stream of frames.

A frame is `rows * cols` cells in row-major order. A cell is two bytes,
`(attrs, code)`: `attrs` holds the `ATTR_*` bits and `code` is the byte sent to
the terminal, either GL `0x20..0x7E` / GR `0xA1..0xFF` from ISO Latin-1 or, with
`ATTR_DEC_GRAPHICS`, a GL byte from the DEC Special Graphics set.

Frames are stored whole rather than as deltas so a player that falls behind can
skip any of them; zlib's 32 KiB window still sees the previous frame and keeps
the file small.

The header layout is load-bearing for every file on disk: bump `_VERSION` when
changing it.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

ATTR_REVERSE = 0x01
ATTR_DEC_GRAPHICS = 0x02
CELL_BYTES = 2

_MAGIC = b"BAPL"
_VERSION = 1
# magic, version, screen cols/rows, left, top, cols, rows, fps numerator/denominator
_HEADER = struct.Struct("<4sHHHHHHHII")
_READ_CHUNK_BYTES = 1 << 16
_COMPRESSION_LEVEL = 9


class BapError(Exception):
    """A `.bap` file is malformed."""


@dataclass(frozen=True)
class Layout:
    """Where the video sits on the terminal screen, in 0-based cells."""

    screen_cols: int
    screen_rows: int
    left: int
    top: int
    cols: int
    rows: int

    def __post_init__(self) -> None:
        """Reject a video rectangle that is empty or does not fit on the screen."""
        if self.cols < 1 or self.rows < 1:
            msg = f"video area must be at least 1x1 cells, got {self.cols}x{self.rows}"
            raise ValueError(msg)
        if self.left + self.cols > self.screen_cols or self.top + self.rows > self.screen_rows:
            msg = (
                f"video area {self.cols}x{self.rows} at column {self.left}, row {self.top} "
                f"does not fit a {self.screen_cols}x{self.screen_rows} screen"
            )
            raise ValueError(msg)

    @property
    def frame_bytes(self) -> int:
        """Size of one encoded frame."""
        return self.cols * self.rows * CELL_BYTES


@dataclass(frozen=True)
class Header:
    """Everything a player needs before the first frame."""

    layout: Layout
    fps: Fraction


def write(out: BinaryIO, header: Header, frames: Iterable[bytes]) -> int:
    """Write a `.bap` file to `out`, returning the number of frames written."""
    layout = header.layout
    out.write(
        _HEADER.pack(
            _MAGIC,
            _VERSION,
            layout.screen_cols,
            layout.screen_rows,
            layout.left,
            layout.top,
            layout.cols,
            layout.rows,
            header.fps.numerator,
            header.fps.denominator,
        )
    )
    compressor = zlib.compressobj(_COMPRESSION_LEVEL)
    count = 0
    for frame in frames:
        if len(frame) != layout.frame_bytes:
            msg = f"frame {count} is {len(frame)} bytes, expected {layout.frame_bytes}"
            raise ValueError(msg)
        out.write(compressor.compress(frame))
        count += 1
    out.write(compressor.flush())
    return count


def read(src: BinaryIO) -> tuple[Header, Iterator[bytes]]:
    """Parse the header of `src` and return it with a lazy iterator over the frames.

    The iterator raises `BapError` when the frame stream is corrupt or truncated.
    """
    raw = src.read(_HEADER.size)
    if len(raw) != _HEADER.size:
        msg = f"file is {len(raw)} bytes, shorter than the {_HEADER.size}-byte header"
        raise BapError(msg)
    magic, version, *geometry, fps_num, fps_den = _HEADER.unpack(raw)
    if magic != _MAGIC:
        msg = f"not a .bap file: magic is {magic!r}, expected {_MAGIC!r}"
        raise BapError(msg)
    if version != _VERSION:
        msg = (
            f".bap version {version} is not supported, expected {_VERSION}; re-run `bapple encode`"
        )
        raise BapError(msg)
    if fps_num == 0 or fps_den == 0:
        msg = f"frame rate {fps_num}/{fps_den} is not positive"
        raise BapError(msg)
    try:
        layout = Layout(*geometry)
    except ValueError as exc:
        msg = f"bad layout: {exc}"
        raise BapError(msg) from exc
    return Header(layout, Fraction(fps_num, fps_den)), _frames(src, layout.frame_bytes)


def _frames(src: BinaryIO, frame_bytes: int) -> Iterator[bytes]:
    decompressor = zlib.decompressobj()
    pending = bytearray()
    while chunk := src.read(_READ_CHUNK_BYTES):
        try:
            pending += decompressor.decompress(chunk)
        except zlib.error as exc:
            msg = f"frame stream is corrupt: {exc}"
            raise BapError(msg) from exc
        while len(pending) >= frame_bytes:
            yield bytes(pending[:frame_bytes])
            del pending[:frame_bytes]
    if not decompressor.eof or pending or decompressor.unused_data:
        msg = (
            f"frame stream is truncated or has trailing data "
            f"({len(pending)} stray bytes, {len(decompressor.unused_data)} past the end)"
        )
        raise BapError(msg)
