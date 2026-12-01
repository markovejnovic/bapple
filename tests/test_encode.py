from __future__ import annotations

import io
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bapple import _bap
from bapple._bap import ATTR_REVERSE, Layout
from bapple._encode import EncodeError, encode, fit

if TYPE_CHECKING:
    from pathlib import Path

_MENLO = "/System/Library/Fonts/Menlo.ttc"
_DEJAVU = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg on PATH")


@pytest.fixture
def font() -> Path:
    from pathlib import Path  # noqa: PLC0415 -- only needed at runtime here

    found = next((Path(p) for p in (_MENLO, _DEJAVU) if Path(p).exists()), None)
    if found is None:
        pytest.skip("no known monospace font installed")
    return found


def test_fit_bad_apple_on_120x80() -> None:
    assert fit(screen_cols=120, screen_rows=80, cell_aspect=2.0, video_aspect=4 / 3) == Layout(
        120, 80, left=0, top=17, cols=120, rows=45
    )


@given(
    screen_cols=st.integers(1, 300),
    screen_rows=st.integers(1, 200),
    cell_aspect=st.floats(0.5, 3.0),
    video_aspect=st.floats(0.25, 4.0),
)
def test_fit_fills_one_dimension_centered_without_distortion(
    screen_cols: int, screen_rows: int, cell_aspect: float, video_aspect: float
) -> None:
    layout = fit(
        screen_cols=screen_cols,
        screen_rows=screen_rows,
        cell_aspect=cell_aspect,
        video_aspect=video_aspect,
    )
    assert layout.cols == screen_cols or layout.rows == screen_rows
    assert layout.left == (screen_cols - layout.cols) // 2
    assert layout.top == (screen_rows - layout.rows) // 2
    rows_for_cols = layout.cols / video_aspect / cell_aspect
    cols_for_rows = layout.rows * cell_aspect * video_aspect
    within_half_cell = (
        abs(layout.rows - rows_for_cols) <= 0.5 or abs(layout.cols - cols_for_rows) <= 0.5
    )
    assert within_half_cell or 1 in (layout.cols, layout.rows), layout


@needs_ffmpeg
def test_half_lit_video_encodes_as_solid_left_blank_right(tmp_path: Path, font: Path) -> None:
    """Flat areas come out as reversed spaces and plain spaces, with nothing else."""
    video = tmp_path / "half.mkv"
    subprocess.run(  # noqa: S603
        [  # noqa: S607 -- ffmpeg from PATH, as the encoder itself uses it
            "ffmpeg", "-v", "error", "-f", "lavfi",
            "-i", "color=black:s=480x360:r=30:d=0.2",
            "-vf", "drawbox=x=0:y=0:w=240:h=360:color=white:t=fill",
            "-c:v", "ffv1", str(video),
        ],
        check=True,
    )  # fmt: skip
    out = io.BytesIO()
    layout, count = encode(
        video, out, screen_cols=120, screen_rows=80, cell_aspect=2.0, font=font, hysteresis=0.25
    )
    out.seek(0)
    _, frames = _bap.read(out)
    frames = list(frames)
    assert count == len(frames) == 6
    lit, dark = bytes((ATTR_REVERSE, 0x20)), bytes((0, 0x20))
    expected_row = lit * (layout.cols // 2) + dark * (layout.cols // 2)
    assert all(frame == expected_row * layout.rows for frame in frames)


@needs_ffmpeg
def test_unreadable_video_raises_encode_error(tmp_path: Path, font: Path) -> None:
    video = tmp_path / "not-a-video.mp4"
    video.write_bytes(b"definitely not a video")
    with pytest.raises(EncodeError, match="ffprobe failed"):
        encode(
            video,
            io.BytesIO(),
            screen_cols=120,
            screen_rows=80,
            cell_aspect=2.0,
            font=font,
            hysteresis=0.25,
        )
