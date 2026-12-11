"""The contact sheet (plan 7.1 and 14): labelled tiles, built from frames with Pillow."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont

from launch_liftoff.errors import StreamError
from launch_liftoff.types import Frame

TILE_WIDTH = 480
COLUMNS = 3
MAX_TILES = 15
YELLOW = (255, 221, 0)
WHITE = (255, 255, 255)
DARK = (0, 0, 0)


@dataclass(frozen=True)
class Sheet:
    """A built sheet. ``frames`` are the frames behind the tiles, in tile order (tile 1 first)."""

    jpeg: bytes
    frames: tuple[Frame, ...]

    @property
    def times(self) -> tuple[datetime, ...]:
        return tuple(f.taken_at for f in self.frames)


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def _label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill, font) -> None:
    left, top, right, bottom = draw.textbbox(xy, text, font=font)
    draw.rectangle((left - 4, top - 2, right + 4, bottom + 2), fill=DARK)
    draw.text(xy, text, fill=fill, font=font)


def build_sheet(
    frames: Sequence[Frame],
    *,
    tile_width: int = TILE_WIDTH,
    columns: int = COLUMNS,
    max_tiles: int = MAX_TILES,
    quality: int = 80,
) -> Sheet:
    """Lay the newest ``max_tiles`` frames out in a grid, oldest first.

    Each tile has a white number (``1`` is the first tile) at the top left and, in yellow at
    the top right, the second of the frame counted from the first tile (``+5s``).
    """
    if not frames:
        raise ValueError("build_sheet needs at least one frame")
    used = tuple(frames[-max_tiles:])
    tiles: list[Image.Image] = []
    for frame in used:
        try:
            image = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
        except Exception as exc:  # Pillow raises several types for bad bytes
            raise StreamError(f"Frame at {frame.taken_at.isoformat()} is not an image") from exc
        height = max(1, round(image.height * tile_width / image.width))
        tiles.append(image.resize((tile_width, height)))
    row_height = max(t.height for t in tiles)
    cols = min(columns, len(tiles))
    rows = -(-len(tiles) // columns)
    canvas = Image.new("RGB", (cols * tile_width, rows * row_height), DARK)
    draw = ImageDraw.Draw(canvas)
    font = _font(22)
    origin = used[0].taken_at
    for index, tile in enumerate(tiles):
        x = (index % columns) * tile_width
        y = (index // columns) * row_height
        canvas.paste(tile, (x, y))
        _label(draw, (x + 8, y + 8), str(index + 1), WHITE, font)
        seconds = round((used[index].taken_at - origin).total_seconds())
        text = f"+{seconds}s"
        width = draw.textlength(text, font=font)
        _label(draw, (int(x + tile_width - width - 12), y + 8), text, YELLOW, font)
    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=quality)
    return Sheet(jpeg=out.getvalue(), frames=used)
