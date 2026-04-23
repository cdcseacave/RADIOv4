"""Reusable adaptor-feature-extraction task. Invoked by both the argparse
script (`scripts/phase1_adaptors.py`) and the hydra entry point."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image

from radiov4.model.adaptors import C_RADIOV4_ADAPTORS, build_radio_with_adaptors
from radiov4.model.preprocessing import (
    load_image,
    prepare_pixel_values,
    resize_to_supported,
    spatial_to_map,
)
from radiov4.viz import feature_map_to_rgb, grid, upsample_rgb


def _list_frames(images_dir: Path, stride: int, limit: int | None) -> list[Path]:
    frames = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    frames = frames[::stride]
    return frames[:limit] if limit else frames


def run_adaptors_task(
    *,
    images_dir: Path | str,
    out_dir: Path | str,
    size: str = "so400m",
    adaptors: Iterable[str] = C_RADIOV4_ADAPTORS,
    stride: int = 25,
    limit: int | None = None,
    resolution: int = 512,
    tile: int = 384,
    device: str = "cuda",
    dtype: str = "bfloat16",
) -> list[Path]:
    images_dir = Path(images_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = _list_frames(images_dir, stride, limit)
    if not frames:
        raise SystemExit(f"No images found in {images_dir}")

    warnings.filterwarnings("ignore")
    adaptors = tuple(adaptors)
    model = build_radio_with_adaptors(size=size, adaptors=adaptors, device=device)
    patch = model.patch_size

    amp = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    use_amp = amp != torch.float32

    written: list[Path] = []
    for frame_path in frames:
        img = load_image(frame_path)
        img_resized = resize_to_supported(img, model, target=resolution)
        x = prepare_pixel_values(img_resized, device=device, dtype=torch.float32)
        h, w = x.shape[-2:]

        ctx = (
            torch.autocast(device_type="cuda", dtype=amp)
            if use_amp else torch.autocast(device_type="cuda", enabled=False)
        )
        with torch.inference_mode(), ctx:
            out = model(x)

        panels = [np.array(img_resized.resize((tile, tile), Image.BICUBIC))]
        titles = [f"{frame_path.name}  {w}x{h}"]
        for name in ("backbone",) + adaptors:
            feats = out[name].features
            fmap = spatial_to_map(feats.float(), h=h, w=w, patch_size=patch)
            rgb = upsample_rgb(feature_map_to_rgb(fmap), (tile, tile))
            panels.append(rgb)
            titles.append(f"{name}  D={feats.shape[-1]}")

        canvas = grid(panels, titles, tile_hw=(tile, tile))
        out_path = out_dir / f"{frame_path.stem}.png"
        canvas.save(out_path)
        written.append(out_path)
        print(f"[adaptors] {frame_path.name} -> {out_path.name}")

    print(f"[adaptors] done. {len(written)} PNGs in {out_dir}")
    return written
