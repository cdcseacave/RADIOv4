"""Image preprocessing helpers for C-RADIOv4.

RADIO accepts raw `[0, 1]` float tensors and handles normalization internally.
Height and width must each be multiples of `model.min_resolution_step`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from einops import rearrange
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor


def load_image(path: str | Path) -> Image.Image:
    return Image.open(str(path)).convert("RGB")


def resize_to_supported(image: Image.Image, model, target: int | None = None) -> Image.Image:
    """Snap `image` to the nearest RADIO-valid resolution.

    If `target` is given, resize the long side to `target` first, preserving
    aspect ratio, then snap. Otherwise use the image's current size.
    """
    w, h = image.size
    if target is not None:
        scale = target / max(h, w)
        h, w = round(h * scale), round(w * scale)
    h2, w2 = model.get_nearest_supported_resolution(height=h, width=w)
    if (h2, w2) != image.size[::-1]:
        image = image.resize((w2, h2), Image.BICUBIC)
    return image


def prepare_pixel_values(
    image: Image.Image,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """PIL -> (1, 3, H, W) float tensor in [0, 1]."""
    x = pil_to_tensor(image).to(device=device, dtype=dtype) / 255.0
    return x.unsqueeze(0)


def spatial_to_map(spatial_features: torch.Tensor, h: int, w: int, patch_size: int) -> torch.Tensor:
    """`(B, H*W, D)` → `(B, D, H, W)`."""
    return rearrange(
        spatial_features,
        "b (h w) d -> b d h w",
        h=h // patch_size,
        w=w // patch_size,
    )
