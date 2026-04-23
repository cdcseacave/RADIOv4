"""Phase 4 — training-free FeatSharp-style tile upsampling.

FeatSharp ships no pretrained upsampler; its `load_from_file('tile-Nx', ...)`
branch produces a training-free `TileUpsampler` that tiles the input into an
N×N grid, runs the featurizer on each tile at its native model_resolution, and
stitches features back together. The result is an N× denser feature map than
a single-pass forward.

For each sampled Truck frame we emit four panels:
  1. Original image
  2. Native RADIO features at model_resolution (baseline, e.g. 32×32 tokens)
  3. Tile-2x upsampled features (2× denser, e.g. 64×64 tokens)
  4. Tile-3x upsampled features (3× denser, e.g. 96×96 tokens)

All three feature maps share a single PCA fit (from the native map) so colors
are directly comparable across upsampling factors.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "third_party" / "RADIO"))
sys.path.insert(0, str(_REPO_ROOT / "third_party" / "FeatSharp"))

from featsharp.upsamplers import TileUpsampler  # noqa: E402

from radiov4.model.model_builder import build_radio_model  # noqa: E402
from radiov4.model.preprocessing import load_image, prepare_pixel_values  # noqa: E402
from radiov4.viz import _font, upsample_rgb  # noqa: E402


class RadioTileGenerator(torch.nn.Module):
    """Thin wrapper around our C-RADIOv4 model that exposes the signature
    TileUpsampler expects: `tile_generator(img, return_summary=False) -> (B, C, H, W)`.
    """

    def __init__(self, model, patch_size: int):
        super().__init__()
        self.model = model
        self.patch_size = patch_size
        self.input_size = max(model.preferred_resolution)

    def forward(self, img: torch.Tensor, return_summary: bool = False):
        h = img.shape[-2] // self.patch_size
        w = img.shape[-1] // self.patch_size
        summary, features = self.model(img)
        fmap = rearrange(features, "b (h w) c -> b c h w", h=h, w=w)
        if return_summary:
            return summary, fmap
        return fmap


def pca_fit(fmap: torch.Tensor, q: int = 3):
    """Fit PCA on (1, D, H, W) and return components + per-channel min/max."""
    _, d, h, w = fmap.shape
    x = fmap[0].reshape(d, h * w).T.float().to(torch.float32)
    mean = x.mean(dim=0, keepdim=True)
    _, _, v = torch.pca_lowrank(x - mean, q=q)
    proj = (x - mean) @ v
    lo = proj.amin(dim=0, keepdim=True)
    hi = proj.amax(dim=0, keepdim=True)
    return {"mean": mean, "v": v, "lo": lo, "hi": hi}


def pca_apply(fmap: torch.Tensor, fit: dict) -> np.ndarray:
    _, d, h, w = fmap.shape
    x = fmap[0].reshape(d, h * w).T.float().to(torch.float32)
    proj = (x - fit["mean"]) @ fit["v"]
    proj = (proj - fit["lo"]) / (fit["hi"] - fit["lo"] + 1e-6)
    proj = proj.clamp(0, 1).reshape(h, w, 3)
    return (proj * 255).to(torch.uint8).cpu().numpy()


def four_panel(orig_rgb, native_rgb, tile2_rgb, tile3_rgb,
               frame_name: str, shapes: list[tuple], tile: int = 360,
               pad: int = 6, header: int = 28) -> Image.Image:
    from PIL import ImageDraw
    panels = [orig_rgb, native_rgb, tile2_rgb, tile3_rgb]
    titles = [
        f"{frame_name}",
        f"native RADIO  {shapes[0][0]}x{shapes[0][1]}",
        f"tile-2x  {shapes[1][0]}x{shapes[1][1]}",
        f"tile-3x  {shapes[2][0]}x{shapes[2][1]}",
    ]
    W = 4 * tile + 5 * pad
    H = tile + header + 2 * pad
    canvas = Image.new("RGB", (W, H), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    font = _font(14)
    for i, (arr, label) in enumerate(zip(panels, titles)):
        x = pad + i * (tile + pad)
        fit = upsample_rgb(arr, (tile, tile)) if arr.shape[:2] != (tile, tile) else arr
        canvas.paste(Image.fromarray(fit), (x, header + pad))
        draw.text((x + 4, 4), label, fill=(240, 240, 240), font=font)
    return canvas


def list_frames(images_dir: Path, stride: int, limit: int | None) -> list[Path]:
    frames = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    frames = frames[::stride]
    return frames[:limit] if limit else frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--images-dir", type=Path,
                   default=Path.home() / "virginia/datasets/tnt/training/Truck/images")
    p.add_argument("--out-dir", type=Path,
                   default=Path.home() / "virginia/datasets/tnt/training/Truck/Rv4output/04_featsharp")
    p.add_argument("--stride", type=int, default=25)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--base-res", type=int, default=512,
                   help="Native RADIO model resolution (must be multiple of 16)")
    p.add_argument("--tile", type=int, default=360)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = list_frames(args.images_dir, args.stride, args.limit)
    if not frames:
        raise SystemExit(f"No images in {args.images_dir}")
    print(f"[phase4] {len(frames)} frames | base_res={args.base_res}")

    model, _ = build_radio_model(size="so400m", device=args.device, dtype=None)
    gen = RadioTileGenerator(model, patch_size=model.patch_size).to(args.device).eval()

    ups2 = TileUpsampler(upsample_factor=2, model_resolution=args.base_res).to(args.device).eval()
    ups3 = TileUpsampler(upsample_factor=3, model_resolution=args.base_res).to(args.device).eval()

    amp = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    use_amp = amp != torch.float32

    for frame_path in frames:
        img = load_image(frame_path)
        # Resize the source image so each tile-2x and tile-3x target is an
        # integer multiple of model_resolution.
        target_2x = args.base_res * 2
        target_3x = args.base_res * 3

        img_nat = img.resize((args.base_res, args.base_res), Image.BICUBIC)
        x_nat = prepare_pixel_values(img_nat, device=args.device, dtype=torch.float32)
        img_3x = img.resize((target_3x, target_3x), Image.BICUBIC)
        x_3x = prepare_pixel_values(img_3x, device=args.device, dtype=torch.float32)

        ctx = torch.autocast(device_type="cuda", dtype=amp) if use_amp else torch.autocast(device_type="cuda", enabled=False)
        with torch.inference_mode(), ctx:
            native_fmap = gen(x_nat)                         # (1, C, H, W)
            _, hr2 = ups2(x_3x[..., :target_2x, :target_2x].contiguous(), gen)  # (1, C, 2H, 2W)
            _, hr3 = ups3(x_3x, gen)                         # (1, C, 3H, 3W)

        native_fmap = native_fmap.float()
        hr2 = hr2.float()
        hr3 = hr3.float()

        # Fit PCA on the native (low-res) features; reuse for hr maps so colors
        # are directly comparable.
        fit = pca_fit(native_fmap)
        native_rgb = pca_apply(native_fmap, fit)
        hr2_rgb = pca_apply(hr2, fit)
        hr3_rgb = pca_apply(hr3, fit)

        orig_rgb = np.array(img_nat)  # already base_res x base_res

        shapes = [native_fmap.shape[-2:], hr2.shape[-2:], hr3.shape[-2:]]
        canvas = four_panel(orig_rgb, native_rgb, hr2_rgb, hr3_rgb,
                            frame_path.name, shapes, tile=args.tile)
        out_path = args.out_dir / f"{frame_path.stem}.png"
        canvas.save(out_path)
        print(f"[phase4] {frame_path.name} -> {out_path.name}  "
              f"native={tuple(native_fmap.shape[-2:])} "
              f"tile2={tuple(hr2.shape[-2:])} tile3={tuple(hr3.shape[-2:])}")

    print(f"[phase4] done. {len(frames)} PNGs in {args.out_dir}")


if __name__ == "__main__":
    main()
