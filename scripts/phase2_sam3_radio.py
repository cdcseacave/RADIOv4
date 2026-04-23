"""Phase 2 — replace SAM3's vision encoder with C-RADIOv4 and compare.

Uses the mranzinger/sam3-radio fork (vendored at third_party/sam3-radio) for
the actual encoder-swap code. We run both the native SAM3 trunk and a
C-RADIOv4-backed trunk on each sampled Truck frame with the same text prompt,
then emit a 3-panel PNG per frame (original | SAM3-native | SAM3+RADIO).

The fork is a modified sam3 package, so we put it FIRST on sys.path for this
script — the installed `sam3 0.1.0` is shadowed here but unaffected elsewhere.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SAM3_RADIO = _REPO_ROOT / "third_party" / "sam3-radio"
_RADIO = _REPO_ROOT / "third_party" / "RADIO"
# Order matters: fork wins over the installed sam3 package for this process.
for p in (str(_SAM3_RADIO), str(_RADIO), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
# Wipe any already-imported sam3 modules so the fork's code loads fresh.
for _k in list(sys.modules):
    if _k == "sam3" or _k.startswith("sam3."):
        del sys.modules[_k]

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.sam3_radio_utils import (
    create_sam3_radio_processor,
    load_radio_model,
    replace_sam3_encoder,
)

from radiov4.viz import _font  # font loader reuse

_COLORS = [
    (255, 80, 80), (80, 200, 120), (100, 140, 255),
    (255, 210, 90), (200, 90, 220), (90, 220, 220),
]


def list_frames(images_dir: Path, stride: int, limit: int | None) -> list[Path]:
    frames = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    frames = frames[::stride]
    return frames[:limit] if limit else frames


def mask_overlay(img: Image.Image, state: dict, alpha: float = 0.5, min_score: float = 0.3) -> Image.Image:
    """Render each detected mask as a translucent colored region with a bbox."""
    base = img.convert("RGBA")
    canvas = base.copy()
    n = len(state["scores"]) if "scores" in state else 0
    if n == 0:
        return base.convert("RGB")
    for i in range(n):
        score = float(state["scores"][i].item())
        if score < min_score:
            continue
        color = _COLORS[i % len(_COLORS)]
        mask = state["masks"][i].squeeze().detach().cpu().numpy()
        if mask.ndim == 3:  # sometimes (1, H, W)
            mask = mask[0]
        mbin = (mask > 0.5).astype(bool)
        rgba = np.zeros((*mbin.shape, 4), dtype=np.uint8)
        rgba[mbin] = (*color, int(255 * alpha))
        canvas = Image.alpha_composite(canvas, Image.fromarray(rgba))
        # Bbox
        box = state["boxes"][i].detach().cpu().tolist()
        x0, y0, x1, y1 = [float(v) for v in box]
        d = ImageDraw.Draw(canvas)
        d.rectangle([x0, y0, x1, y1], outline=(*color, 255), width=3)
        d.text((x0 + 4, max(0, y0 - 14)), f"{score:.2f}",
               fill=(*color, 255), font=_font(13))
    return canvas.convert("RGB")


def three_panel(orig: Image.Image, native: Image.Image, radio: Image.Image,
                frame_name: str, n_native: int, n_radio: int,
                tile: int = 480, pad: int = 6, header: int = 28) -> Image.Image:
    w = 3 * tile + 4 * pad
    h = tile + header + 2 * pad
    canvas = Image.new("RGB", (w, h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    font = _font(14)
    for i, (panel, title) in enumerate([
        (orig, f"{frame_name}"),
        (native, f"SAM3 native  ({n_native} obj)"),
        (radio, f"SAM3 + RADIO  ({n_radio} obj)"),
    ]):
        x = pad + i * (tile + pad)
        fit = panel.resize((tile, tile), Image.BICUBIC)
        canvas.paste(fit, (x, header + pad))
        draw.text((x + 4, 4), title, fill=(240, 240, 240), font=font)
    return canvas


def run_processor(processor: Sam3Processor, img: Image.Image, prompt: str) -> dict:
    state = processor.set_image(img)
    state = processor.set_text_prompt(state=state, prompt=prompt)
    return state


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--images-dir", type=Path,
                   default=Path.home() / "virginia/datasets/tnt/training/Truck/images")
    p.add_argument("--out-dir", type=Path,
                   default=Path.home() / "virginia/datasets/tnt/training/Truck/Rv4output/02_sam3_radio")
    p.add_argument("--stride", type=int, default=25)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--text-prompt", default="truck")
    p.add_argument("--confidence-threshold", type=float, default=0.3)
    p.add_argument("--radio-version", default="c-radio_v4-so400m")
    p.add_argument("--sam3-checkpoint", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tile", type=int, default=480)
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = list_frames(args.images_dir, args.stride, args.limit)
    if not frames:
        raise SystemExit(f"No images in {args.images_dir}")
    print(f"[phase2] {len(frames)} frames | prompt={args.text_prompt!r} | conf>={args.confidence_threshold}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # BPE vocab lives inside the package (sam3/assets/...), not at repo root.
    bpe_path = str(Path(sam3.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz")
    assert os.path.exists(bpe_path), f"Missing BPE vocab at {bpe_path}"

    # ---- Pass 1: native SAM3 ----
    print("[phase2] building SAM3 (native)...")
    sam3_native = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=args.sam3_checkpoint,
        load_from_HF=(args.sam3_checkpoint is None),
        eval_mode=True,
        device=args.device,
    )
    native_proc = Sam3Processor(
        sam3_native, resolution=1008, confidence_threshold=args.confidence_threshold,
    )
    cached: dict[Path, tuple[Image.Image, Image.Image, int]] = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for fp in frames:
            img = Image.open(fp).convert("RGB")
            state = run_processor(native_proc, img, args.text_prompt)
            n = len(state["scores"])
            cached[fp] = (img, mask_overlay(img, state), n)
            print(f"[phase2/native] {fp.name}  objs={n}")
    del sam3_native, native_proc
    torch.cuda.empty_cache()

    # ---- Pass 2: SAM3 with RADIO encoder ----
    print("[phase2] building SAM3 (RADIO encoder)...")
    sam3_radio = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=args.sam3_checkpoint,
        load_from_HF=(args.sam3_checkpoint is None),
        eval_mode=True,
        device=args.device,
    )
    radio = load_radio_model(args.radio_version, device=args.device)
    sam3_radio = replace_sam3_encoder(sam3_radio, radio, device=args.device)
    radio_proc = create_sam3_radio_processor(
        sam3_radio, confidence_threshold=args.confidence_threshold,
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for fp in frames:
            img, native_overlay, n_native = cached[fp]
            state = run_processor(radio_proc, img, args.text_prompt)
            n_radio = len(state["scores"])
            radio_overlay = mask_overlay(img, state)
            panel = three_panel(img, native_overlay, radio_overlay, fp.name,
                                n_native, n_radio, tile=args.tile)
            out_path = args.out_dir / f"{fp.stem}.png"
            panel.save(out_path)
            print(f"[phase2/radio]  {fp.name}  objs={n_radio}  -> {out_path.name}")

    print(f"[phase2] done. {len(frames)} PNGs in {args.out_dir}")


if __name__ == "__main__":
    main()
