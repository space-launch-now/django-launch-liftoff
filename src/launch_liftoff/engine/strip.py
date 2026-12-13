"""The picture of the strong look (build plan U11, frozen in Tasks#1865). No Django import.

Four frames, 1 s apart, each resized to 427 by 240, numbered 1 (oldest) to 4 (newest) in the
top-left corner, laid out 2 by 2 in one 854 by 480 JPEG of quality 80.
"""

from __future__ import annotations

import io
from collections.abc import Sequence

from PIL import Image, ImageDraw, ImageFont

from launch_liftoff.types import Frame

__all__ = [
    "COLUMNS",
    "JPEG_QUALITY",
    "LABEL_BOX",
    "LABEL_COLOUR",
    "LABEL_SIZE",
    "LABEL_XY",
    "TILE_H",
    "TILE_W",
    "build_strip",
]

TILE_W = 427
TILE_H = 240
COLUMNS = 2
JPEG_QUALITY = 80
LABEL_COLOUR = (255, 255, 0)  # yellow, as in the frozen look
LABEL_SIZE = 28
LABEL_XY = (8, 4)
LABEL_BOX = (0, 0, 60, 44)  # left, top, right, bottom of the label in a tile (for tests)


def _label_font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=LABEL_SIZE)


def _tile(frame: Frame | None, number: int, font: ImageFont.ImageFont) -> Image.Image:
    """One numbered tile. ``None`` gives a black tile (the feed has fewer frames than tiles)."""
    if frame is None:
        tile = Image.new("RGB", (TILE_W, TILE_H), (0, 0, 0))
    else:
        with Image.open(io.BytesIO(frame.jpeg)) as source:
            tile = source.convert("RGB").resize((TILE_W, TILE_H), Image.Resampling.BILINEAR)
    ImageDraw.Draw(tile).text(LABEL_XY, str(number), fill=LABEL_COLOUR, font=font)
    return tile


def build_strip(frames: Sequence[Frame], count: int = 4) -> bytes:
    """One JPEG of the newest ``count`` frames. ``frames`` is oldest first.

    Tile ``count`` is always the newest frame. When there are fewer frames than tiles, the
    first tiles are black (the stream has just begun), as in the frozen look. Frames beyond
    ``count`` are ignored, oldest first. Raises ValueError for no frame or a ``count`` below 1;
    a frame that is not a readable image raises ``PIL.UnidentifiedImageError``.
    """
    if count < 1:
        raise ValueError(f"count must be 1 or more, got {count}")
    if not frames:
        raise ValueError("build_strip needs at least one frame")
    used = list(frames)[-count:]
    slots: list[Frame | None] = [None] * (count - len(used)) + used
    rows = -(-count // COLUMNS)
    picture = Image.new("RGB", (TILE_W * COLUMNS, TILE_H * rows), (0, 0, 0))
    font = _label_font()
    for index, frame in enumerate(slots):
        row, column = divmod(index, COLUMNS)
        picture.paste(_tile(frame, index + 1, font), (column * TILE_W, row * TILE_H))
    out = io.BytesIO()
    picture.save(out, format="JPEG", quality=JPEG_QUALITY)
    return out.getvalue()
