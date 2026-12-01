from __future__ import annotations

import io
import struct
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bapple import _bap
from bapple._bap import BapError, Header, Layout

_HEADER = Header(Layout(4, 3, left=1, top=1, cols=2, rows=2), Fraction(30000, 1001))


def _encoded(frames: list[bytes], header: Header = _HEADER) -> bytes:
    out = io.BytesIO()
    _bap.write(out, header, frames)
    return out.getvalue()


@st.composite
def _headers_and_frames(draw: st.DrawFn) -> tuple[Header, list[bytes]]:
    cols = draw(st.integers(1, 6))
    rows = draw(st.integers(1, 6))
    left = draw(st.integers(0, 3))
    top = draw(st.integers(0, 3))
    layout = Layout(left + cols + 1, top + rows, left=left, top=top, cols=cols, rows=rows)
    fps = Fraction(draw(st.integers(1, 120_000)), draw(st.integers(1, 1001)))
    frame = st.binary(min_size=layout.frame_bytes, max_size=layout.frame_bytes)
    return Header(layout, fps), draw(st.lists(frame, max_size=20))


@given(_headers_and_frames())
def test_frames_round_trip(case: tuple[Header, list[bytes]]) -> None:
    header, frames = case
    read_header, read_frames = _bap.read(io.BytesIO(_encoded(frames, header)))
    assert read_header == header
    assert list(read_frames) == frames


def _replace_header_field(data: bytes, offset: int, fmt: str, value: int) -> bytes:
    field = struct.pack(fmt, value)
    return data[:offset] + field + data[offset + len(field) :]


def _read_all(data: bytes) -> list[bytes]:
    _, frames = _bap.read(io.BytesIO(data))
    return list(frames)


_VALID = _encoded([b"\x00\x20" * 4, b"\x01\x20" * 4])


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"", id="empty"),
        pytest.param(_VALID[:10], id="short-header"),
        pytest.param(b"XXXX" + _VALID[4:], id="bad-magic"),
        pytest.param(_replace_header_field(_VALID, 4, "<H", 99), id="future-version"),
        pytest.param(_replace_header_field(_VALID, 22, "<I", 0), id="zero-fps"),
        pytest.param(_replace_header_field(_VALID, 14, "<H", 9), id="area-off-screen"),
        pytest.param(_VALID[:-3], id="truncated-stream"),
        pytest.param(_VALID + b"junk", id="trailing-data"),
        pytest.param(_VALID[:30] + b"\xff" * 8 + _VALID[38:], id="corrupt-stream"),
    ],
)
def test_malformed_file_raises_bap_error(data: bytes) -> None:
    with pytest.raises(BapError):
        _read_all(data)


def test_write_rejects_frame_of_wrong_size() -> None:
    with pytest.raises(ValueError, match="expected 8"):
        _encoded([b"\x00" * 7])
