from __future__ import annotations

import io
from fractions import Fraction

import pytest
from terminal import Terminal

from bapple import _bap
from bapple._bap import Header, Layout
from bapple._play import PlayStats, play
from bapple._vt320 import Vt320Encoding

_LAYOUT = Layout(6, 4, left=1, top=1, cols=4, rows=2)
_FPS = Fraction(30)
_FRAME_COUNT = 40


def _distinct_frames() -> list[bytes]:
    """Frames that each differ in their first cell, so a screen identifies its frame."""
    cells = _LAYOUT.cols * _LAYOUT.rows
    codes = [ord("!") + i for i in range(_FRAME_COUNT)]
    return [bytes((0, code)) + b"\x00\x20" * (cells - 1) for code in codes]


def _bap_file(frames: list[bytes]) -> io.BytesIO:
    src = io.BytesIO()
    _bap.write(src, Header(_LAYOUT, _FPS), frames)
    src.seek(0)
    return src


class _Link:
    """A terminal link on a fake clock: every write costs `write_s` seconds."""

    def __init__(self, *, write_s: float, interrupt_on_write: int | None = None) -> None:
        self.now = 0.0
        self.write_s = write_s
        self.terminal = Terminal(_LAYOUT.screen_cols, _LAYOUT.screen_rows)
        self.frame_times: list[float] = []
        self._writes = 0
        self._interrupt_on_write = interrupt_on_write

    def write(self, data: bytes, /) -> int:
        self._writes += 1
        if self._writes == self._interrupt_on_write:
            raise KeyboardInterrupt
        self.frame_times.append(self.now)
        self.terminal.feed(data)
        self.now += self.write_s
        return len(data)

    def flush(self) -> None:
        pass

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _play(link: _Link, frames: list[bytes]) -> PlayStats:
    return play(
        _bap_file(frames),
        link,
        encoding=Vt320Encoding(),
        clock=lambda: link.now,
        sleep=link.sleep,
    )


def test_fast_link_draws_every_frame_on_schedule() -> None:
    frames = _distinct_frames()
    link = _Link(write_s=0.0)
    stats = _play(link, frames)
    assert (stats.drawn, stats.dropped) == (_FRAME_COUNT, 0)
    # The first write is setup, the last teardown; frame i goes out at i / fps.
    assert link.frame_times[1:-1] == pytest.approx([i / 30 for i in range(_FRAME_COUNT)])
    assert link.terminal.area(_LAYOUT) == frames[-1]


def test_slow_link_drops_frames_instead_of_drifting() -> None:
    """A link that needs 2.5 frame periods per frame still ends near the last frame."""
    frames = _distinct_frames()
    link = _Link(write_s=2.5 / 30)
    stats = _play(link, frames)
    assert stats.drawn + stats.dropped == _FRAME_COUNT
    assert stats.dropped > _FRAME_COUNT // 2
    shown = frames.index(link.terminal.area(_LAYOUT))
    assert shown >= _FRAME_COUNT - 3, f"ended on frame {shown} of {_FRAME_COUNT}"


def test_interrupted_playback_restores_terminal() -> None:
    link = _Link(write_s=0.0, interrupt_on_write=5)
    with pytest.raises(KeyboardInterrupt):
        _play(link, _distinct_frames())
    assert link.terminal.cursor_visible
    assert link.terminal.autowrap
    assert not link.terminal.reverse
