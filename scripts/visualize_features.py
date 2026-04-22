"""PCA-colorize a spatial feature map and save as PNG.

Input: a .pt dict produced by scripts/extract_features.py containing
`feature_map` with shape (1, D, H, W). Output: an RGB PNG upsampled to the
original image size.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def pca_rgb(feature_map: torch.Tensor) -> torch.Tensor:
    """(1, D, H, W) float → (H, W, 3) uint8 via per-channel PCA-to-RGB."""
    _, d, h, w = feature_map.shape
    x = feature_map[0].reshape(d, h * w).T.float()          # (N, D)
    x = x - x.mean(dim=0, keepdim=True)
    _, _, v = torch.pca_lowrank(x, q=3)
    proj = x @ v                                            # (N, 3)
    proj = proj.reshape(h, w, 3)
    lo = proj.amin(dim=(0, 1), keepdim=True)
    hi = proj.amax(dim=(0, 1), keepdim=True)
    proj = (proj - lo) / (hi - lo + 1e-6)
    return (proj.clamp(0, 1) * 255).to(torch.uint8)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True, type=Path,
                   help=".pt dict from extract_features.py")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--upsample-to", type=int, default=None,
                   help="Long-side target for bilinear upsampling; default = input_hw")
    args = p.parse_args()

    blob = torch.load(args.features, map_location="cpu", weights_only=False)
    fmap = blob["feature_map"]                               # (1, D, H, W)
    rgb = pca_rgb(fmap)                                      # (H, W, 3) uint8

    in_h, in_w = blob["input_hw"]
    if args.upsample_to is not None:
        scale = args.upsample_to / max(in_h, in_w)
        tgt = (round(in_h * scale), round(in_w * scale))
    else:
        tgt = (in_h, in_w)

    rgb_t = rgb.permute(2, 0, 1).unsqueeze(0).float()
    rgb_up = F.interpolate(rgb_t, size=tgt, mode="bilinear", align_corners=False)
    rgb_np = rgb_up.squeeze(0).permute(1, 2, 0).clamp(0, 255).to(torch.uint8).numpy()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_np).save(args.out)
    print(f"[viz] wrote {args.out}  size={tgt}  "
          f"from feature_map {tuple(fmap.shape)}")


if __name__ == "__main__":
    main()
