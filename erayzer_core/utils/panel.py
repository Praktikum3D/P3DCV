"""Side by side picture panels, shared by the scripts that draw them.

One drawer, because two scripts that lay out the same kind of figure differently produce two
figures that cannot honestly be put next to each other. Lifted unchanged out of
scripts/hires_compare_images.py when a second script needed the same layout.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


LABEL_HEIGHT = 18
"""Pixels of caption strip above each tile. PIL's default bitmap font is about 11 px tall."""

GAP = 8
"""Pixels between tiles, in the background colour, so two dark images do not run into each other."""


def to_uint8(image: torch.Tensor) -> np.ndarray:
    """[3, h, w] float in [0, 1] to an h by w by 3 uint8 array."""
    array = image.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return (array * 255.0).round().astype(np.uint8)


def upscale(image: torch.Tensor, size: int) -> torch.Tensor:
    """[3, h, w] to [3, size, size] with nearest neighbour, so a pixel stays a visible pixel.

    Nearest and not bilinear on purpose: this panel is about sharpness, and a smooth upscaler would
    give the coarse tiles an edge quality they do not have.
    """
    if image.shape[-1] == size:
        return image
    return F.interpolate(image[None].float(), size=(size, size), mode="nearest")[0]


def detail_box(mask: Optional[torch.Tensor], size: int, crop: int) -> Tuple[int, int]:
    """Top left corner of the crop to magnify, in pixels of the fine resolution.

    The centre of the image, moved just far enough to sit inside the valid region when there is
    one. A fixed box rather than the most textured one: the same part of the world in every panel of
    a run is what lets two panels be compared, and "where the detail is" is exactly the judgement
    this picture exists to let a person make themselves.
    """
    top = left = max(0, (size - crop) // 2)
    if mask is None:
        return top, left
    valid = mask[0] > 0.5 if mask.dim() == 3 else mask > 0.5
    if not bool(valid.any()):
        return top, left
    rows = torch.nonzero(valid.any(dim=1)).flatten()
    cols = torch.nonzero(valid.any(dim=0)).flatten()
    top = int(min(max(top, rows[0].item()), max(0, rows[-1].item() - crop + 1)))
    left = int(min(max(left, cols[0].item()), max(0, cols[-1].item() - crop + 1)))
    return top, left


def text_width(draw: ImageDraw.ImageDraw, text: str) -> int:
    """Width of a string in the default bitmap font, across Pillow versions."""
    if hasattr(draw, "textlength"):
        return int(draw.textlength(text))
    return int(draw.textbbox((0, 0), text)[2])


def draw_panel(
    tiles: List[Tuple[str, torch.Tensor]],
    size: int,
    crop: int,
    zoom: int,
    box: Tuple[int, int],
    caption: List[str],
) -> Image.Image:
    """The finished picture: a row of full views, a row of magnified details, the caption lines.

    Every tile arrives at the fine resolution already, so the layout is the same whatever each one
    was rendered at, and the red rectangle marks the same part of the world in all of them. The
    panel is widened if the caption needs it, because a caption that runs off the edge is the one
    part of this picture nobody can reconstruct from the picture itself.
    """
    top, left = box
    detail = crop * zoom
    column = max(size, detail)
    tiles_width = len(tiles) * column + (len(tiles) + 1) * GAP
    caption_height = LABEL_HEIGHT * len(caption)
    height = GAP + LABEL_HEIGHT + size + GAP + LABEL_HEIGHT + detail + GAP + caption_height

    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    width = max(tiles_width, max(text_width(probe, line) for line in caption) + 2 * GAP)

    panel = Image.new("RGB", (width, height), (24, 24, 28))
    draw = ImageDraw.Draw(panel)
    for index, (label, image) in enumerate(tiles):
        x = GAP + index * (column + GAP) + max(0, (column - size) // 2)
        y = GAP + LABEL_HEIGHT
        panel.paste(Image.fromarray(to_uint8(image)), (x, y))
        draw.text((x, y - LABEL_HEIGHT + 4), label, fill=(235, 235, 235))
        draw.rectangle([x + left, y + top, x + left + crop, y + top + crop], outline=(230, 60, 60))

        piece = image[:, top : top + crop, left : left + crop]
        piece = F.interpolate(piece[None].float(), scale_factor=zoom, mode="nearest")[0]
        dx = GAP + index * (column + GAP) + max(0, (column - detail) // 2)
        dy = GAP + LABEL_HEIGHT + size + GAP + LABEL_HEIGHT
        panel.paste(Image.fromarray(to_uint8(piece)), (dx, dy))
        draw.text((dx, dy - LABEL_HEIGHT + 4), f"detail x{zoom}", fill=(235, 235, 235))

    for line_number, line in enumerate(caption):
        draw.text(
            (GAP, height - caption_height + line_number * LABEL_HEIGHT + 4),
            line,
            fill=(190, 190, 190),
        )
    return panel
