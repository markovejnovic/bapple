"""Byte streams that redraw a VT320 from one frame to the next.

`Screen` remembers what the terminal shows and emits only the cells that
change. It sticks to what a VT320 implements: CUP and CUF to move, SGR 7 for
reverse video, DECTCEM to hide the cursor, and SO/SI to flip GL between ASCII
(G0) and DEC Special Graphics (G1), with ISO Latin-1 designated into G2 and
locked into GR. Autowrap is off while playing so a write to the last column
never scrolls.

`Utf8Encoding` swaps the Latin-1/SO/SI byte layer for UTF-8 so the same stream
can be previewed on a modern terminal.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from bapple._bap import ATTR_DEC_GRAPHICS, ATTR_REVERSE, CELL_BYTES

if TYPE_CHECKING:
    from bapple._bap import Layout

_ESC = b"\x1b"
_CSI = _ESC + b"["
_SO = b"\x0e"
_SI = b"\x0f"
_SPACE = 0x20
_GR_FIRST = 0xA0
_BLANK_CELL = bytes((0, _SPACE))
# CUF is at least 4 bytes (`ESC [ 2 C`), so re-sending up to 3 unchanged cells to
# step over them is never longer unless one of them toggles reverse or charset.
_REWRITE_GAP_CELLS = 3

# DEC Special Graphics for GL 0x5F..0x7E; 0x21..0x5E are the same as ASCII.
_DEC_GRAPHICS_FIRST = 0x5F
_DEC_GRAPHICS_UNICODE = "\u00a0◆▒␉␌␍␊°±␤␋┘┐┌└┼⎺⎻─⎼⎽├┤┴┬│≤≥π≠£·"


class Vt320Encoding:
    """Raw 8-bit ISO Latin-1, with DEC Special Graphics reached through SO/SI."""

    # G0 = ASCII, G1 = DEC Special Graphics, G2 = ISO Latin-1 supplemental,
    # GR = G2 (LS2R), GL = G0 (SI).
    setup = _ESC + b"(B" + _ESC + b")0" + _ESC + b".A" + _ESC + b"}" + _SI
    teardown = _SI

    def __init__(self) -> None:
        """Start with GL on G0, as `setup` leaves it."""
        self._shifted_out = False

    def glyph(self, attrs: int, code: int) -> bytes:
        """Return the bytes that draw `code`, shifting GL first if needed."""
        # Space is outside every 94-character set and GR bytes never pass through
        # GL, so neither cares which set GL holds.
        if code == _SPACE or code >= _GR_FIRST:
            return bytes((code,))
        want_dec = bool(attrs & ATTR_DEC_GRAPHICS)
        if want_dec == self._shifted_out:
            return bytes((code,))
        self._shifted_out = want_dec
        return (_SO if want_dec else _SI) + bytes((code,))


class Utf8Encoding:
    """UTF-8 with DEC Special Graphics mapped to their Unicode equivalents."""

    setup = b""
    teardown = b""

    def glyph(self, attrs: int, code: int) -> bytes:
        """Return the UTF-8 for `code`."""
        index = code - _DEC_GRAPHICS_FIRST
        if attrs & ATTR_DEC_GRAPHICS and 0 <= index < len(_DEC_GRAPHICS_UNICODE):
            return _DEC_GRAPHICS_UNICODE[index].encode()
        return chr(code).encode()


type Encoding = Vt320Encoding | Utf8Encoding


class Screen:
    """The cells a terminal shows inside `layout`, and the state that drew them.

    Call `setup` before the first `draw` and `teardown` after the last one; the
    stream assumes nothing else writes to the terminal in between.
    """

    def __init__(self, layout: Layout, encoding: Encoding) -> None:
        """Model a terminal that `setup` has not reached yet."""
        self._layout = layout
        self._encoding = encoding
        self._cells = bytearray(_BLANK_CELL * (layout.cols * layout.rows))
        # (row, col) inside the video area; None when the terminal's is unknown.
        self._cursor: tuple[int, int] | None = None
        self._reverse = False

    def setup(self) -> bytes:
        """Return the bytes that blank the screen and put the terminal in a known state."""
        self._cells[:] = _BLANK_CELL * (self._layout.cols * self._layout.rows)
        self._cursor = None
        self._reverse = False
        return _CSI + b"?25l" + _CSI + b"?7l" + _CSI + b"m" + self._encoding.setup + _CSI + b"2J"

    def teardown(self) -> bytes:
        """Return the bytes that restore the terminal and park the cursor below the video."""
        self._cursor = None
        self._reverse = False
        park_row = min(self._layout.top + self._layout.rows + 1, self._layout.screen_rows)
        return (
            _CSI
            + b"m"
            + self._encoding.teardown
            + _CSI
            + b"?7h"
            + _CSI
            + b"?25h"
            + _CSI
            + b"%d;1H" % park_row
        )

    def draw(self, frame: bytes) -> bytes:
        """Return the bytes that change the screen to show `frame`."""
        if len(frame) != len(self._cells):
            msg = f"frame is {len(frame)} bytes, expected {len(self._cells)}"
            raise ValueError(msg)
        out = bytearray()
        row_bytes = self._layout.cols * CELL_BYTES
        for row in range(self._layout.rows):
            start = row * row_bytes
            new_row = frame[start : start + row_bytes]
            if self._cells[start : start + row_bytes] != new_row:
                self._draw_row(out, row, new_row)
        return bytes(out)

    def _draw_row(self, out: bytearray, row: int, new_row: bytes) -> None:
        base = row * self._layout.cols * CELL_BYTES
        for col in range(self._layout.cols):
            offset = col * CELL_BYTES
            cell = new_row[offset : offset + CELL_BYTES]
            if self._cells[base + offset : base + offset + CELL_BYTES] == cell:
                continue
            self._move(out, row, col)
            self._put(out, row, col, cell[0], cell[1])

    def _move(self, out: bytearray, row: int, col: int) -> None:
        cursor = self._cursor
        if cursor == (row, col):
            return
        if cursor is None or cursor[0] != row or cursor[1] > col:
            out += _CSI + b"%d;%dH" % (self._layout.top + row + 1, self._layout.left + col + 1)
            self._cursor = (row, col)
            return
        gap = col - cursor[1]
        if gap > _REWRITE_GAP_CELLS:
            out += _CSI + b"%dC" % gap
            self._cursor = (row, col)
            return
        for skipped in range(cursor[1], col):
            offset = (row * self._layout.cols + skipped) * CELL_BYTES
            self._put(out, row, skipped, self._cells[offset], self._cells[offset + 1])

    def _put(self, out: bytearray, row: int, col: int, attrs: int, code: int) -> None:
        reverse = bool(attrs & ATTR_REVERSE)
        if reverse != self._reverse:
            out += _CSI + (b"7m" if reverse else b"m")
            self._reverse = reverse
        out += self._encoding.glyph(attrs, code)
        offset = (row * self._layout.cols + col) * CELL_BYTES
        self._cells[offset] = attrs
        self._cells[offset + 1] = code
        # Past the last column the terminal's cursor stays put rather than moving
        # to col + 1, but every later move on this row goes left, which is a CUP.
        self._cursor = (row, col + 1)
