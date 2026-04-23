"""Phase 1 — adaptor heads on Truck frames.

Loads C-RADIOv4-SO400M with teacher adaptors (siglip2-g, dino_v3_7b, sam3),
runs each sampled frame through the model, and saves one PNG per frame with
five panels: original image, backbone features, and one panel per adaptor.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radiov4.model.adaptors import C_RADIOV4_ADAPTORS, build_radio_with_adaptors
from radiov4.model.preprocessing import (
    load_image,
    prepare_pixel_values,
    resize_to_supported,
    spatial_to_map,
)
from radiov4.viz import feature_map_to_rgb, grid, upsample_rgb


def list_frames(images_dir: Path, stride: int, limit: int | None) -> list[Path]:
    frames = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    frames = frames[::stride]
    if limit is not None:
        frames = frames[:limit]
    return frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--images-dir", type=Path,
                   default=Path.home() / "virginia/datasets/tnt/training/Truck/images")
    p.add_argument("--out-dir", type=Path,
                   default=Path.home() / "virginia/datasets/tnt/training/Truck/Rv4output/01_adaptors")
    p.add_argument("--stride", type=int, default=25, help="Sample every Nth frame")
    p.add_argument("--limit", type=int, default=None, help="Cap number of sampled frames")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--tile", type=int, default=384, help="Output tile size (px)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = list_frames(args.images_dir, args.stride, args.limit)
    if not frames:
        raise SystemExit(f"No images found in {args.images_dir}")
    print(f"[phase1] {len(frames)} frames, writing to {args.out_dir}")

    warnings.filterwarnings("ignore")
    model = build_radio_with_adaptors(
        size="so400m", adaptors=C_RADIOV4_ADAPTORS, device=args.device,
    )
    patch = model.patch_size
    step = model.min_resolution_step
    print(f"[phase1] patch={patch} step={step} adaptors={list(model.adaptors.keys())}")

    amp_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    use_amp = amp_dtype != torch.float32

    for frame_path in frames:
        img = load_image(frame_path)
        img_resized = resize_to_supported(img, model, target=args.resolution)
        x = prepare_pixel_values(img_resized, device=args.device, dtype=torch.float32)
        h, w = x.shape[-2:]

        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=amp_dtype)
            if use_amp else torch.autocast(device_type="cuda", enabled=False)
        )
        with torch.inference_mode(), autocast_ctx:
            out = model(x)

        # Per-adaptor PCA RGB, upsampled to the tile size
        panels, titles = [], []
        # Original image panel (resized to tile size for visual parity)
        orig_rgb = np.array(img_resized.resize((args.tile, args.tile), Image.BICUBIC))
        panels.append(orig_rgb)
        titles.append(f"{frame_path.name}  {w}x{h}")

        for name in ("backbone",) + C_RADIOV4_ADAPTORS:
            feats = out[name].features  # (1, T, D)
            fmap = spatial_to_map(feats.float(), h=h, w=w, patch_size=patch)
            rgb = feature_map_to_rgb(fmap)
            rgb = upsample_rgb(rgb, (args.tile, args.tile))
            panels.append(rgb)
            d = feats.shape[-1]
            titles.append(f"{name}  D={d}")

        canvas = grid(panels, titles, tile_hw=(args.tile, args.tile))
        out_path = args.out_dir / f"{frame_path.stem}.png"
        canvas.save(out_path)
        print(f"[phase1] {frame_path.name} -> {out_path.name}  "
              f"dims={[out[n].features.shape[-1] for n in ('backbone',)+C_RADIOV4_ADAPTORS]}")

    print(f"[phase1] done. {len(frames)} PNGs in {args.out_dir}")


if __name__ == "__main__":
    main()
