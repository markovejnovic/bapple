"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from bapple import _bap
from bapple._play import play
from bapple._vt320 import Utf8Encoding, Vt320Encoding

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_INTERRUPTED = 130

_DEFAULT_SCREEN = "120x80"
# VT320 cells are about twice as tall as wide, as are most terminal fonts.
_DEFAULT_CELL_ASPECT = 2.0
# On Bad Apple's first 3000 frames this redraws 9% fewer cells than no
# hysteresis at the same mean error; 0.5 redraws 15% fewer but errs 5% more.
_DEFAULT_HYSTERESIS = 0.25
_FONT_CANDIDATES = (
    Path("/System/Library/Fonts/Menlo.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    Path("/usr/share/fonts/TTF/DejaVuSansMono.ttf"),
)

log = logging.getLogger("bapple")


def main(argv: list[str] | None = None) -> int:
    """Run `bapple`, returning the process exit code."""
    logging.basicConfig(level=logging.INFO, format="bapple: %(message)s")
    args = _parser().parse_args(argv)
    try:
        match args.command:
            case "encode":
                return _encode(args)
            case "play":
                return _play(args)
            case _:
                msg = f"unhandled command {args.command!r}"
                raise AssertionError(msg)
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bapple", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    encode = commands.add_parser("encode", help="convert a video into a .bap file")
    encode.add_argument("video", type=Path)
    encode.add_argument("output", type=Path)
    encode.add_argument(
        "--screen",
        type=_screen_size,
        default=_DEFAULT_SCREEN,
        metavar="COLSxROWS",
        help="terminal size (default: %(default)s)",
    )
    encode.add_argument(
        "--cell-aspect",
        type=float,
        default=_DEFAULT_CELL_ASPECT,
        help="cell height divided by cell width (default: %(default)s)",
    )
    encode.add_argument(
        "--font",
        type=Path,
        help="monospace TrueType font standing in for the terminal's glyph shapes",
    )
    encode.add_argument(
        "--hysteresis",
        type=float,
        default=_DEFAULT_HYSTERESIS,
        help="keep a cell's previous glyph while its error is within this fraction of "
        "the best glyph's, against flicker (default: %(default)s)",
    )

    play_cmd = commands.add_parser("play", help="play a .bap file to stdout")
    play_cmd.add_argument("file", type=Path)
    play_cmd.add_argument(
        "--utf8",
        action="store_true",
        help="emit UTF-8 instead of Latin-1 and DEC graphics, to preview on a modern terminal",
    )
    return parser


def _screen_size(text: str) -> tuple[int, int]:
    cols, sep, rows = text.lower().partition("x")
    if not sep or not cols.isdigit() or not rows.isdigit() or int(cols) < 1 or int(rows) < 1:
        msg = f"screen size must look like 120x80, got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return int(cols), int(rows)


def _encode(args: argparse.Namespace) -> int:
    try:
        from bapple._encode import EncodeError, encode  # noqa: PLC0415 -- optional extra
    except ImportError as exc:
        log.error("encoding needs numpy and pillow (%s)\n  → pip install 'bapple[encode]'", exc)  # noqa: TRY400 -- the cause is in the message
        return EXIT_FAILURE
    font = args.font or next((path for path in _FONT_CANDIDATES if path.exists()), None)
    if font is None:
        log.error("no default monospace font found\n  → pass --font PATH")
        return EXIT_FAILURE
    screen_cols, screen_rows = args.screen
    try:
        with args.output.open("wb") as out:
            layout, count = encode(
                args.video,
                out,
                screen_cols=screen_cols,
                screen_rows=screen_rows,
                cell_aspect=args.cell_aspect,
                font=font,
                hysteresis=args.hysteresis,
            )
    except (EncodeError, OSError) as exc:
        log.error("%s", exc)  # noqa: TRY400 -- the cause is in the message
        return EXIT_FAILURE
    log.info(
        "wrote %d frames of %dx%d cells at column %d, row %d to %s",
        count,
        layout.cols,
        layout.rows,
        layout.left,
        layout.top,
        args.output,
    )
    return EXIT_OK


def _play(args: argparse.Namespace) -> int:
    encoding = Utf8Encoding() if args.utf8 else Vt320Encoding()
    try:
        with args.file.open("rb") as src:
            stats = play(src, sys.stdout.buffer, encoding=encoding)
    except (_bap.BapError, OSError) as exc:
        log.error("%s", exc)  # noqa: TRY400 -- the cause is in the message
        return EXIT_FAILURE
    log.info(
        "drew %d frames, dropped %d, sent %d bytes",
        stats.drawn,
        stats.dropped,
        stats.bytes_sent,
    )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
