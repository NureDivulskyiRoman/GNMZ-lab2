from __future__ import annotations

from pathlib import Path
import re
import textwrap
from typing import Sequence


def safe_name(text: str, max_length: int = 60) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_")
    return (value or "image")[:max_length]


def save_labeled_grid(
    images: Sequence[object],
    labels: Sequence[str],
    output_path: Path,
    columns: int = 2,
    tile_size: int = 512,
) -> Path:
    from PIL import Image, ImageDraw

    if len(images) != len(labels):
        raise ValueError("images and labels must have equal length")
    if not images:
        raise ValueError("at least one image is required")

    label_height = 72
    rows = (len(images) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile_size, rows * (tile_size + label_height)), "white")
    draw = ImageDraw.Draw(canvas)

    for index, (image, label) in enumerate(zip(images, labels, strict=True)):
        x = (index % columns) * tile_size
        y = (index // columns) * (tile_size + label_height)
        tile = image.convert("RGB").resize((tile_size, tile_size))
        canvas.paste(tile, (x, y + label_height))
        wrapped = "\n".join(textwrap.wrap(label, width=55)[:3])
        draw.multiline_text((x + 8, y + 8), wrapped, fill="black", spacing=3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=94)
    return output_path
