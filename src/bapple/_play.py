"""Real-time playback of a `.bap` file."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, BinaryIO, Protocol

from bapple import _bap
from bapple._vt320 import Screen

if TYPE_CHECKING:
    from collections.abc import Callable

    from bapple._vt320 import Encoding


class Sink(Protocol):
    """Where the terminal bytes go: a tty, a serial line, a pipe."""

    def write(self, data: bytes, /) -> object:
        """Write all of `data`."""
        ...

    def flush(self) -> object:
        """Push buffered bytes to the terminal."""
        ...


@dataclass(frozen=True)
class PlayStats:
    """What a playback run did."""

    drawn: int
    dropped: int
    bytes_sent: int


def play(
    src: BinaryIO,
    out: Sink,
    *,
    encoding: Encoding,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> PlayStats:
    """Stream the frames of `src` to `out` on the wall clock.

    A frame whose successor is already due is skipped, so a slow link drops
    frames instead of drifting behind; the next drawn frame is diffed against
    what the terminal actually shows. The terminal is restored even when
    playback is interrupted.
    """
    header, frames = _bap.read(src)
    screen = Screen(header.layout, encoding)
    drawn = dropped = 0
    sent = _send(out, screen.setup())
    try:
        start = clock()
        for index, frame in enumerate(frames):
            now = clock()
            if now >= start + float((index + 1) / header.fps):
                dropped += 1
                continue
            due = start + float(index / header.fps)
            if now < due:
                sleep(due - now)
            sent += _send(out, screen.draw(frame))
            drawn += 1
    finally:
        sent += _send(out, screen.teardown())
    return PlayStats(drawn=drawn, dropped=dropped, bytes_sent=sent)


def _send(out: Sink, data: bytes) -> int:
    out.write(data)
    out.flush()
    return len(data)
