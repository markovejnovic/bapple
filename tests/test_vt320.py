from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st
from terminal import Terminal

from bapple._bap import ATTR_DEC_GRAPHICS, ATTR_REVERSE, Layout
from bapple._vt320 import Screen, Utf8Encoding, Vt320Encoding

_CELLS = [
    (0, 0x20),
    (ATTR_REVERSE, 0x20),
    (0, ord("A")),
    (ATTR_REVERSE, ord("/")),
    (ATTR_DEC_GRAPHICS, 0x71),
    (ATTR_DEC_GRAPHICS | ATTR_REVERSE, 0x6C),
    (0, 0xE9),
    (ATTR_REVERSE, 0xB0),
]

_LAYOUTS = [
    pytest.param(Layout(12, 6, left=3, top=2, cols=5, rows=3), id="inset"),
    pytest.param(Layout(8, 5, left=3, top=1, cols=5, rows=3), id="flush-right"),
    pytest.param(Layout(9, 4, left=0, top=0, cols=9, rows=4), id="full-screen"),
]


def _frames(layout: Layout) -> st.SearchStrategy[list[bytes]]:
    cells = layout.cols * layout.rows
    frame = st.lists(st.sampled_from(_CELLS), min_size=cells, max_size=cells).map(
        lambda picked: bytes(byte for cell in picked for byte in cell)
    )
    return st.lists(frame, min_size=1, max_size=6)


@pytest.mark.parametrize("layout", _LAYOUTS)
@given(data=st.data())
def test_terminal_shows_each_drawn_frame(layout: Layout, data: st.DataObject) -> None:
    """Every `draw` leaves a real VT320 showing exactly that frame, and a repeat sends nothing."""
    terminal = Terminal(layout.screen_cols, layout.screen_rows)
    screen = Screen(layout, Vt320Encoding())
    terminal.feed(screen.setup())
    for frame in data.draw(_frames(layout)):
        terminal.feed(screen.draw(frame))
        assert terminal.area(layout) == frame
        assert screen.draw(frame) == b""


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_teardown_leaves_terminal_usable(layout: Layout) -> None:
    """After playback the cursor is back, autowrap is on, and nothing is shifted or reversed."""
    terminal = Terminal(layout.screen_cols, layout.screen_rows)
    screen = Screen(layout, Vt320Encoding())
    frame = bytes((ATTR_DEC_GRAPHICS | ATTR_REVERSE, 0x71)) * (layout.cols * layout.rows)
    terminal.feed(screen.setup() + screen.draw(frame) + screen.teardown())
    assert terminal.cursor_visible
    assert terminal.autowrap
    assert not terminal.reverse
    assert terminal.gl == 0
    assert (terminal.row, terminal.col) == (
        min(layout.top + layout.rows, layout.screen_rows - 1),
        0,
    )


@pytest.mark.parametrize(
    ("attrs", "code", "expected"),
    [
        pytest.param(ATTR_DEC_GRAPHICS, 0x71, "─", id="dec-horizontal-line"),
        pytest.param(ATTR_DEC_GRAPHICS, 0x6F, "⎺", id="dec-scan-line-1"),
        pytest.param(ATTR_DEC_GRAPHICS | ATTR_REVERSE, 0x61, "▒", id="dec-checkerboard"),
        pytest.param(ATTR_DEC_GRAPHICS, ord("A"), "A", id="dec-shares-ascii-below-0x5f"),
        pytest.param(0, 0xE9, "é", id="latin1"),
        pytest.param(0, ord("q"), "q", id="ascii"),
    ],
)
def test_utf8_preview_draws_unicode_equivalent(attrs: int, code: int, expected: str) -> None:
    assert Utf8Encoding().glyph(attrs, code).decode() == expected
