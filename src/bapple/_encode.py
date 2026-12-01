"""Video to `.bap`: decode with ffmpeg, then draw each cell with its closest glyph.

Each cell is sampled on a `_SAMPLES_X x _SAMPLES_Y` grid and matched to the
atlas entry with the least squared brightness error over that grid, so a
glyph is picked for its shape, not just its overall ink.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, BinaryIO

import numpy as np

from bapple import _atlas, _bap

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    import numpy.typing as npt

    from bapple._atlas import Atlas

# Bad Apple's 480x360 on 120x45 cells is exactly 4x8 pixels per cell; a finer
# grid would start matching the stand-in font's quirks instead of the terminal's.
_SAMPLES_X = 4
_SAMPLES_Y = 8
# Lossy codecs leave specks up to ~40/255 in black areas (and the mirror image
# in white ones) that would otherwise be drawn as stray `.` and `'` glyphs.
_BLACK_LEVEL = 0.2
_WHITE_LEVEL = 0.8


class EncodeError(Exception):
    """A video could not be encoded."""


@dataclass(frozen=True)
class _Video:
    width: int
    height: int
    fps: Fraction


def encode(  # noqa: PLR0913 -- every knob is keyword-only and named at the call site
    video: Path,
    out: BinaryIO,
    *,
    screen_cols: int,
    screen_rows: int,
    cell_aspect: float,
    font: Path,
    hysteresis: float,
) -> tuple[_bap.Layout, int]:
    """Encode `video` into `out`, returning the layout used and the frame count.

    `cell_aspect` is a terminal cell's height over its width. A cell keeps last
    frame's glyph while that glyph's error is within `hysteresis` (`0.25` is
    25%) of the best glyph's, which stops near-ties flickering between shapes.
    """
    meta = _probe(video)
    layout = fit(
        screen_cols=screen_cols,
        screen_rows=screen_rows,
        cell_aspect=cell_aspect,
        video_aspect=meta.width / meta.height,
    )
    atlas = _atlas.build(font, samples_x=_SAMPLES_X, samples_y=_SAMPLES_Y)
    frames = _glyph_frames(_decode(video, layout), atlas, hysteresis=hysteresis)
    return layout, _bap.write(out, _bap.Header(layout, meta.fps), frames)


def fit(
    *, screen_cols: int, screen_rows: int, cell_aspect: float, video_aspect: float
) -> _bap.Layout:
    """Center the largest cell rectangle that shows `video_aspect` (width / height) undistorted."""
    full_width_rows = round(screen_cols / video_aspect / cell_aspect)
    cols, rows = (
        (screen_cols, full_width_rows)
        if full_width_rows <= screen_rows
        else (min(screen_cols, round(screen_rows * cell_aspect * video_aspect)), screen_rows)
    )
    cols, rows = max(cols, 1), max(rows, 1)
    return _bap.Layout(
        screen_cols=screen_cols,
        screen_rows=screen_rows,
        left=(screen_cols - cols) // 2,
        top=(screen_rows - rows) // 2,
        cols=cols,
        rows=rows,
    )


def _probe(video: Path) -> _Video:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate",
        "-of", "json",
        str(video),
    ]  # fmt: skip
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False, text=True)  # noqa: S603
    except FileNotFoundError as exc:
        msg = "ffprobe is not on PATH\n  → install ffmpeg, e.g. `brew install ffmpeg`"
        raise EncodeError(msg) from exc
    if proc.returncode != 0:
        msg = f"ffprobe failed on {video}: {proc.stderr.strip()}"
        raise EncodeError(msg)
    streams = json.loads(proc.stdout).get("streams", [])
    if not streams:
        msg = f"{video} has no video stream"
        raise EncodeError(msg)
    stream = streams[0]
    try:
        return _Video(
            width=int(stream["width"]),
            height=int(stream["height"]),
            fps=Fraction(stream["avg_frame_rate"]),
        )
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        msg = f"ffprobe reported an unusable video stream for {video}: {stream}"
        raise EncodeError(msg) from exc


def _decode(video: Path, layout: _bap.Layout) -> Iterator[npt.NDArray[np.float32]]:
    """Yield each frame as `(cells, samples)` brightness, `0.0` dark to `1.0` lit."""
    width, height = layout.cols * _SAMPLES_X, layout.rows * _SAMPLES_Y
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-nostdin",
        "-i", str(video),
        "-an",
        "-vf", f"scale={width}:{height}:flags=area,format=gray",
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "-",
    ]  # fmt: skip
    frame_bytes = width * height
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603
    except FileNotFoundError as exc:
        msg = "ffmpeg is not on PATH\n  → install ffmpeg, e.g. `brew install ffmpeg`"
        raise EncodeError(msg) from exc
    with proc:
        assert proc.stdout is not None  # noqa: S101 -- stdout=PIPE always sets it
        while len(raw := proc.stdout.read(frame_bytes)) == frame_bytes:
            pixels = np.frombuffer(raw, dtype=np.uint8).reshape(
                layout.rows, _SAMPLES_Y, layout.cols, _SAMPLES_X
            )
            cells = pixels.transpose(0, 2, 1, 3).reshape(layout.rows * layout.cols, -1)
            yield _levels(cells.astype(np.float32) / np.float32(255))
        stderr = proc.stderr.read() if proc.stderr is not None else b""
    if proc.returncode != 0:
        msg = f"ffmpeg failed decoding {video}: {stderr.decode(errors='replace').strip()}"
        raise EncodeError(msg)


def _levels(brightness: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    span = np.float32(_WHITE_LEVEL - _BLACK_LEVEL)
    return np.clip((brightness - np.float32(_BLACK_LEVEL)) / span, 0, 1)


def _glyph_frames(
    frames: Iterable[npt.NDArray[np.float32]], atlas: Atlas, *, hysteresis: float
) -> Iterator[bytes]:
    lit = atlas.brightness
    lit_t = np.ascontiguousarray(lit.T)
    lit_sq = (lit * lit).sum(axis=1)
    previous: npt.NDArray[np.intp] | None = None
    for samples in frames:
        # |s - g|^2 = |s|^2 - 2 s.g + |g|^2; |s|^2 is the same for every glyph g,
        # so it only matters once errors are compared as a ratio.
        cost = lit_sq - 2 * (samples @ lit_t)
        best = cost.argmin(axis=1)
        if previous is not None:
            cells = np.arange(len(best))
            samples_sq = (samples * samples).sum(axis=1)
            # The slack is relative so a perfect match is never held back by a
            # stale faint glyph, which an absolute slack lets linger forever.
            sticky = cost[cells, previous] + samples_sq <= (cost[cells, best] + samples_sq) * (
                1 + hysteresis
            )
            best = np.where(sticky, previous, best)
        previous = best
        yield atlas.cells[best].tobytes()
