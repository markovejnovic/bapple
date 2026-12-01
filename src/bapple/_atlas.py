"""Shapes of the cells a VT320 can draw, sampled on the grid the video is sampled on.

ASCII and ISO Latin-1 glyphs come from a TrueType font standing in for the
terminal's own. DEC Special Graphics line pieces are drawn here instead, since
terminals draw those edge to edge rather than from a font. Every shape also
appears in reverse video, which is how lit areas get drawn at all: a reversed
space is the only solid block a monochrome VT320 has.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bapple._bap import ATTR_DEC_GRAPHICS, ATTR_REVERSE

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    import numpy.typing as npt

# Large enough that area sampling, not hinting, decides a glyph's coverage.
_RENDER_SIZE_PX = 96
_SPACE = 0x20
_ASCII = range(_SPACE, 0x7F)
# 0xA0 (no-break space) duplicates space; terminals draw the soft hyphen as
# either nothing or a hyphen, so its shape is unknowable.
_SOFT_HYPHEN = 0xAD
_LATIN1 = [code for code in range(0xA1, 0x100) if code != _SOFT_HYPHEN]
# A codepoint no font maps, to render the font's missing-glyph box for comparison.
_UNMAPPED = "\U0010fffd"

# DEC Special Graphics scan lines o p q r s sit on scan lines 1, 3, 5, 7, 9 of 10.
_SCAN_LINE_COUNT = 10
_SCAN_LINES = {0x6F: 1, 0x70: 3, 0x71: 5, 0x72: 7, 0x73: 9}
_DIAMOND = 0x60
_CHECKERBOARD = 0x61


class _Arm(enum.Enum):
    UP = enum.auto()
    DOWN = enum.auto()
    LEFT = enum.auto()
    RIGHT = enum.auto()


_BOX_PIECES = {
    0x6A: {_Arm.UP, _Arm.LEFT},
    0x6B: {_Arm.DOWN, _Arm.LEFT},
    0x6C: {_Arm.DOWN, _Arm.RIGHT},
    0x6D: {_Arm.UP, _Arm.RIGHT},
    0x6E: {_Arm.UP, _Arm.DOWN, _Arm.LEFT, _Arm.RIGHT},
    0x74: {_Arm.UP, _Arm.DOWN, _Arm.RIGHT},
    0x75: {_Arm.UP, _Arm.DOWN, _Arm.LEFT},
    0x76: {_Arm.UP, _Arm.LEFT, _Arm.RIGHT},
    0x77: {_Arm.DOWN, _Arm.LEFT, _Arm.RIGHT},
    0x78: {_Arm.UP, _Arm.DOWN},
}


@dataclass(frozen=True)
class Atlas:
    """Every distinct drawable cell and how lit it looks.

    Row `i` of `cells` is an `(attrs, code)` pair as stored in `.bap` frames; row
    `i` of `brightness` is that cell's lit fraction per sample, `0.0` dark to
    `1.0` lit, row-major over a `samples_y x samples_x` grid.
    """

    cells: npt.NDArray[np.uint8]
    brightness: npt.NDArray[np.float32]


def build(font_path: Path, *, samples_x: int, samples_y: int) -> Atlas:
    """Sample every font glyph and DEC graphics piece, plain and reversed.

    Glyphs the font lacks are left out, and of shapes that sample identically
    only the cheapest to send is kept: plain before reversed, Latin-1 before
    DEC graphics.
    """
    font = ImageFont.truetype(str(font_path), _RENDER_SIZE_PX)
    ascent, descent = font.getmetrics()
    size = (round(font.getlength("M")), ascent + descent)

    def sample(image: Image.Image) -> npt.NDArray[np.float32]:
        small = image.resize((samples_x, samples_y), Image.Resampling.BOX)
        return np.asarray(small, dtype=np.float32).ravel() / np.float32(255)

    shapes = [
        *_font_shapes(font, size),
        *((ATTR_DEC_GRAPHICS, code, _draw_dec(code, size)) for code in _dec_codes()),
    ]
    plain_cells = np.array([(attrs, code) for attrs, code, _ in shapes], dtype=np.uint8)
    plain = np.stack([sample(image) for _, _, image in shapes])
    reversed_cells = plain_cells.copy()
    reversed_cells[:, 0] |= ATTR_REVERSE
    cells = np.concatenate([plain_cells, reversed_cells])
    brightness = np.concatenate([plain, 1 - plain])
    quantized = np.round(brightness * 255).astype(np.uint8)
    _, first = np.unique(quantized, axis=0, return_index=True)
    keep = np.sort(first)
    return Atlas(cells=cells[keep], brightness=brightness[keep])


def _font_shapes(
    font: ImageFont.FreeTypeFont, size: tuple[int, int]
) -> Iterator[tuple[int, int, Image.Image]]:
    missing = _render_text(font, _UNMAPPED, size).tobytes()
    for code in (*_ASCII, *_LATIN1):
        image = _render_text(font, chr(code), size)
        # A font whose missing-glyph box is blank would otherwise lose space itself.
        if code == _SPACE or image.tobytes() != missing:
            yield (0, code, image)


def _dec_codes() -> Iterable[int]:
    return sorted({_DIAMOND, _CHECKERBOARD, *_SCAN_LINES, *_BOX_PIECES})


def _render_text(font: ImageFont.FreeTypeFont, text: str, size: tuple[int, int]) -> Image.Image:
    image = Image.new("L", size, 0)
    # The default anchor puts y=0 on the ascender line, so the cell spans ascent + descent.
    ImageDraw.Draw(image).text((0, 0), text, fill=255, font=font)
    return image


def _draw_dec(code: int, size: tuple[int, int]) -> Image.Image:
    width, height = size
    if code == _CHECKERBOARD:
        ys, xs = np.indices((height, width))
        return Image.fromarray(((xs + ys) % 2 * 255).astype(np.uint8))
    image = Image.new("L", size, 0)
    draw = ImageDraw.Draw(image)
    half = height / _SCAN_LINE_COUNT / 2
    cx, cy = width / 2, height / 2
    if code == _DIAMOND:
        draw.polygon(
            [
                (cx, cy - 0.3 * height),
                (cx + 0.4 * width, cy),
                (cx, cy + 0.3 * height),
                (cx - 0.4 * width, cy),
            ],
            fill=255,
        )
    if (scan := _SCAN_LINES.get(code)) is not None:
        y = height * scan / _SCAN_LINE_COUNT
        draw.rectangle((0, y - half, width, y + half), fill=255)
    for arm in _BOX_PIECES.get(code, set()):
        match arm:
            case _Arm.UP:
                box = (cx - half, 0, cx + half, cy + half)
            case _Arm.DOWN:
                box = (cx - half, cy - half, cx + half, height)
            case _Arm.LEFT:
                box = (0, cy - half, cx + half, cy + half)
            case _Arm.RIGHT:
                box = (cx - half, cy - half, width, cy + half)
        draw.rectangle(box, fill=255)
    return image
