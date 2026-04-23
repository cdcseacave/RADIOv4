"""Phase 5 — N text queries per frame on a dataset, composed into one PNG per frame.

Runs the `extract_radio_features.py` + `segment_from_features.py` pipeline
across many frames and queries in a single process so model loads amortize:
RADIO trunk is loaded once and swept across all frames, then the sam3
adaptor is swept once, then SAM3 is loaded once and used for every
(frame × query) combination. Output is a 2×2 composite per frame showing
the original image plus up-to-three query overlays labelled "1:<q1>",
"2:<q2>", "3:<q3>".

Stages and I/O:

    ┌──────────────────────────────────────────────────────────────────┐
    │ 1. list frames                                                   │
    │    in  : --images-dir, --stride (default 25), --limit            │
    │    out : frames = [Path, ...]    (e.g. 251/25 ≈ 11 frames)       │
    ├──────────────────────────────────────────────────────────────────┤
    │ 2. sweep extract (RADIO backbone-only)                           │
    │    in  : frames (PIL images resized to R×R)                      │
    │    op  : radio_bb = build_radio_with_adaptors(adaptors=[])       │
    │          for fp in frames:                                       │
    │              tokens[fp] = radio_bb.forward_features(...)         │
    │          del radio_bb                                            │
    │    out : tokens: dict[Path -> Tensor (1, T, 1152)]               │
    ├──────────────────────────────────────────────────────────────────┤
    │ 3. sweep sam3 adaptor (trunk bypassed)                           │
    │    in  : tokens (from stage 2)                                   │
    │    op  : radio_ada = build_radio_with_adaptors(adaptors=['sam3'])│
    │          for fp in frames:                                       │
    │              sam3_feats[fp] = apply_sam3_adaptor(tokens[fp], …)  │
    │          del radio_ada                                           │
    │    out : sam3_feats: dict[Path -> Tensor (1, 1024, 72, 72)]      │
    ├──────────────────────────────────────────────────────────────────┤
    │ 4. load SAM3 once                                                │
    │    out : sam3_model                                              │
    ├──────────────────────────────────────────────────────────────────┤
    │ 5. sweep (frame × query) segmentations                           │
    │    in  : sam3_feats, --queries [q1, q2, q3], PIL images          │
    │    op  : for fp in frames:                                       │
    │              sam3.trunk = CachedTrunk(sam3_feats[fp])            │
    │              proc = create_sam3_radio_processor(...)             │
    │              for q in queries:                                   │
    │                  state = proc.set_image(img)                     │
    │                  state = proc.set_text_prompt(state, q)          │
    │                  overlays[q] = mask_overlay(img, state)          │
    │              canvas = compose_2x2(img, overlays, fp.name)        │
    │              canvas.save(out_dir / f'{fp.stem}.png')             │
    │    out : one 2×2 PNG per frame in --out-dir                      │
    └──────────────────────────────────────────────────────────────────┘

Example:

    python scripts/phase5_queries.py --stride 25 \\
        --queries tree truck concrete
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SAM3_RADIO = _REPO_ROOT / "third_party" / "sam3-radio"
_RADIO = _REPO_ROOT / "third_party" / "RADIO"
for p in (str(_SAM3_RADIO), str(_RADIO), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
for _k in list(sys.modules):
    if _k == "sam3" or _k.startswith("sam3."):
        del sys.modules[_k]

import sam3
from sam3 import build_sam3_image_model
from sam3.sam3_radio_utils import create_sam3_radio_processor

from radiov4.model.adaptors import build_radio_with_adaptors
from radiov4.viz import _font

# Helpers from the script pair we just revised.
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
from extract_radio_features import extract_backbone_features  # noqa: E402
from segment_from_features import apply_sam3_adaptor, CachedTrunk, mask_overlay  # noqa: E402

SAM3_INPUT_SIZE = 1152


def list_frames(images_dir: Path, stride: int, limit: int | None) -> list[Path]:
    frames = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    frames = frames[::stride]
    return frames[:limit] if limit else frames


def compose_2x2(
    orig: Image.Image,
    overlays: list[tuple[str, Image.Image, int, int]],
    frame_name: str,
    tile: int = 480,
    pad: int = 6,
    header: int = 28,
) -> Image.Image:
    """Arrange [original, q1, q2, q3] in a 2x2 grid with per-panel titles."""
    panels = [("orig", orig, 0, 0)] + overlays
    W = 2 * tile + 3 * pad
    H = 2 * (tile + header + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    font = _font(14)
    for idx, (label, panel, n_kept, n_total) in enumerate(panels):
        row, col = divmod(idx, 2)
        x = pad + col * (tile + pad)
        y = pad + row * (tile + header + pad)
        title = (
            f"{frame_name}" if label == "orig"
            else f"{label}  ({n_kept}/{n_total} obj)"
        )
        fit = panel.resize((tile, tile), Image.BICUBIC)
        canvas.paste(fit, (x, y + header))
        draw.text((x + 4, y + 4), title, fill=(240, 240, 240), font=font)
    return canvas


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--images-dir", type=Path,
                   default=Path.home() / "virginia/datasets/tnt/training/Truck/images")
    p.add_argument("--out-dir", type=Path,
                   default=Path.home() / "virginia/datasets/tnt/training/Truck/Rv4output/05_queries")
    p.add_argument("--stride", type=int, default=25)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--queries", nargs="+", default=["tree", "truck", "ground"])
    p.add_argument("--confidence-threshold", type=float, default=0.3)
    p.add_argument("--resolution", type=int, default=SAM3_INPUT_SIZE)
    p.add_argument("--sam3-checkpoint", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tile", type=int, default=480)
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = list_frames(args.images_dir, args.stride, args.limit)
    if not frames:
        raise SystemExit(f"No images in {args.images_dir}")
    print(f"[phase5] {len(frames)} frames × {len(args.queries)} queries = "
          f"{len(frames) * len(args.queries)} segmentations")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # --- Step 1: cache backbone tokens per frame ---
    print("[phase5] loading RADIO (backbone-only)...")
    radio = build_radio_with_adaptors(size="so400m", adaptors=[], device=args.device)
    tokens: dict[Path, torch.Tensor] = {}
    pil_images: dict[Path, Image.Image] = {}
    for fp in frames:
        pil = Image.open(fp).convert("RGB")
        pil_images[fp] = pil
        y, _ = extract_backbone_features(radio, pil, args.resolution, args.device)
        tokens[fp] = y.cpu()
        print(f"[phase5/extract] {fp.name}  tokens={tuple(y.shape)}")
    del radio
    torch.cuda.empty_cache()

    # --- Step 2: run sam3 adaptor per frame ---
    print("[phase5] loading RADIO (sam3 adaptor only — trunk will be bypassed)...")
    radio_ada = build_radio_with_adaptors(size="so400m", adaptors=["sam3"], device=args.device)
    sam3_feats: dict[Path, torch.Tensor] = {}
    for fp in frames:
        feats = apply_sam3_adaptor(
            radio_ada, tokens[fp], (args.resolution, args.resolution), args.device,
        )
        sam3_feats[fp] = feats.detach()
        print(f"[phase5/adaptor] {fp.name}  sam3-feats={tuple(feats.shape)}")
    del radio_ada, tokens
    torch.cuda.empty_cache()

    # --- Step 3: SAM3 segmentation per (frame × query) ---
    bpe_path = str(Path(sam3.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz")
    print("[phase5] loading SAM3...")
    sam3_model = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=args.sam3_checkpoint,
        load_from_HF=(args.sam3_checkpoint is None),
        eval_mode=True,
        device=args.device,
    )
    # We'll rebind trunk per frame; keep one processor instance per frame as well
    # because resolution/thresholds are constant.
    for fp in frames:
        sam3_model.backbone.vision_backbone.trunk = (
            CachedTrunk(sam3_feats[fp]).to(args.device).eval()
        )
        processor = create_sam3_radio_processor(
            sam3_model,
            confidence_threshold=args.confidence_threshold,
            resolution=args.resolution,
        )
        img = pil_images[fp]
        overlays: list[tuple[str, Image.Image, int, int]] = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for qi, q in enumerate(args.queries, start=1):
                state = processor.set_image(img)
                state = processor.set_text_prompt(state=state, prompt=q)
                overlay_img, _, n_kept = mask_overlay(img, state)
                overlays.append((f"{qi}: {q}", overlay_img, n_kept, len(state["scores"])))
                print(f"[phase5/seg] {fp.name}  q={q!r}  objs={n_kept}/{len(state['scores'])}")

        canvas = compose_2x2(img, overlays, fp.name, tile=args.tile)
        out_path = args.out_dir / f"{fp.stem}.png"
        canvas.save(out_path)
        print(f"[phase5] {fp.name} -> {out_path.name}")

    print(f"[phase5] done. {len(frames)} composites in {args.out_dir}")


if __name__ == "__main__":
    main()
