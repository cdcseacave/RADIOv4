"""Shared visualization helpers used across phases."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


def feature_map_to_rgb(feature_map: torch.Tensor) -> np.ndarray:
    """(D, H, W) or (1, D, H, W) float -> (H, W, 3) uint8 via PCA-to-RGB."""
    if feature_map.dim() == 4:
        feature_map = feature_map[0]
    d, h, w = feature_map.shape
    x = feature_map.reshape(d, h * w).T.float().to(torch.float32)
    x = x - x.mean(dim=0, keepdim=True)
    _, _, v = torch.pca_lowrank(x, q=3)
    proj = x @ v
    proj = proj.reshape(h, w, 3)
    lo = proj.amin(dim=(0, 1), keepdim=True)
    hi = proj.amax(dim=(0, 1), keepdim=True)
    proj = (proj - lo) / (hi - lo + 1e-6)
    return (proj.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()


def upsample_rgb(rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Bilinear upsample an (H, W, 3) uint8 RGB to target_hw."""
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float()
    up = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
    return up.squeeze(0).permute(1, 2, 0).clamp(0, 255).to(torch.uint8).numpy()


def _font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def grid(
    panels: Iterable[np.ndarray],
    titles: Iterable[str],
    tile_hw: tuple[int, int] = (384, 384),
    pad: int = 6,
    header: int = 28,
    bg: tuple[int, int, int] = (20, 20, 20),
    fg: tuple[int, int, int] = (240, 240, 240),
) -> Image.Image:
    """Lay RGB panels out in a single row with titles above each."""
    panels = list(panels)
    titles = list(titles)
    th, tw = tile_hw
    W = len(panels) * (tw + pad) + pad
    H = th + header + 2 * pad
    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)
    font = _font(14)
    for i, (arr, label) in enumerate(zip(panels, titles)):
        x = pad + i * (tw + pad)
        if arr.shape[:2] != tile_hw:
            arr = upsample_rgb(arr, tile_hw)
        canvas.paste(Image.fromarray(arr), (x, header + pad))
        draw.text((x + 4, 4), label, fill=fg, font=font)
    return canvas
