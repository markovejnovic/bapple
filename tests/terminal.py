"""Just enough of a VT320 to check what `bapple` streams do to a real one.

Written from the VT320 programmer reference, not from `bapple._vt320`, so the
two only agree when the stream is right. Anything outside the subset the
player is meant to use fails loudly instead of being ignored.
"""

from __future__ import annotations

from bapple._bap import ATTR_DEC_GRAPHICS, ATTR_REVERSE, Layout

_ESC = 0x1B
_SO = 0x0E
_SI = 0x0F
_SPACE = 0x20
_ASCII = "B"
_DEC_GRAPHICS = "0"
_LATIN1 = "A"


class Terminal:
    """A monochrome VT320 screen fed raw 8-bit bytes."""

    def __init__(self, cols: int, rows: int) -> None:
        """Power up blank, with autowrap on, the cursor shown and DEC MCS in GR."""
        self.cols = cols
        self.rows = rows
        self.cells = [[(0, _SPACE)] * cols for _ in range(rows)]
        self.row = 0
        self.col = 0
        self.reverse = False
        self.autowrap = True
        self.cursor_visible = True
        self.charsets = [_ASCII, _ASCII, "DEC MCS", "DEC MCS"]
        self.gl = 0
        self.gr = 2

    def feed(self, data: bytes) -> None:
        """Interpret `data`, failing on anything outside the expected subset."""
        i = 0
        while i < len(data):
            byte = data[i]
            if byte == _ESC:
                i = self._escape(data, i + 1)
                continue
            if byte == _SO:
                self.gl = 1
            elif byte == _SI:
                self.gl = 0
            elif 0x20 <= byte <= 0x7E or 0xA0 <= byte <= 0xFF:
                self._print(byte)
            else:
                msg = f"unexpected control byte {byte:#04x} at offset {i}"
                raise AssertionError(msg)
            i += 1

    def area(self, layout: Layout) -> bytes:
        """Return the cells inside `layout` in `.bap` frame format."""
        return bytes(
            byte
            for row in self.cells[layout.top : layout.top + layout.rows]
            for cell in row[layout.left : layout.left + layout.cols]
            for byte in cell
        )

    def _print(self, byte: int) -> None:
        if byte >= 0xA0:
            charset = self.charsets[self.gr]
            if charset != _LATIN1:
                msg = f"GR byte {byte:#04x} sent while GR holds {charset!r}, not ISO Latin-1"
                raise AssertionError(msg)
            attrs = 0
        else:
            charset = self.charsets[self.gl]
            attrs = ATTR_DEC_GRAPHICS if charset == _DEC_GRAPHICS and byte != _SPACE else 0
        if self.col == self.cols - 1 and self.autowrap:
            msg = "wrote the last column with autowrap on, which scrolls on a real VT320"
            raise AssertionError(msg)
        self.cells[self.row][self.col] = (attrs | (ATTR_REVERSE if self.reverse else 0), byte)
        self.col = min(self.col + 1, self.cols - 1)

    def _escape(self, data: bytes, i: int) -> int:
        lead = chr(data[i])
        if lead == "[":
            return self._csi(data, i + 1)
        if lead in "()":
            self.charsets["()".index(lead)] = chr(data[i + 1])
            return i + 2
        if lead == ".":
            self.charsets[2] = chr(data[i + 1])
            return i + 2
        if lead == "}":
            self.gr = 2
            return i + 1
        msg = f"unexpected escape sequence ESC {lead!r}"
        raise AssertionError(msg)

    def _csi(self, data: bytes, i: int) -> int:
        end = i
        while not 0x40 <= data[end] <= 0x7E:
            end += 1
        params, final = data[i:end].decode(), chr(data[end])
        private = params.startswith("?")
        args = [int(p) if p else 0 for p in params.removeprefix("?").split(";")]
        match (private, final):
            case (False, "H"):
                self.row = max(args[0], 1) - 1
                self.col = max(args[1] if len(args) > 1 else 1, 1) - 1
            case (False, "C"):
                self.col = min(self.col + max(args[0], 1), self.cols - 1)
            case (False, "m"):
                for arg in args:
                    self.reverse = {0: False, 7: True, 27: False}[arg]
            case (False, "J") if args == [2]:
                self.cells = [[(0, _SPACE)] * self.cols for _ in range(self.rows)]
            case (True, "h" | "l"):
                self._set_modes(args, on=final == "h")
            case _:
                msg = f"unexpected control sequence CSI {params}{final}"
                raise AssertionError(msg)
        return end + 1

    def _set_modes(self, modes: list[int], *, on: bool) -> None:
        for mode in modes:
            match mode:
                case 7:
                    self.autowrap = on
                case 25:
                    self.cursor_visible = on
                case _:
                    msg = f"unexpected private mode {mode}"
                    raise AssertionError(msg)
