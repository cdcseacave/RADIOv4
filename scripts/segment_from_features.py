"""Segment an image from pre-extracted RADIO features + a text prompt.

Pairs with `extract_radio_features.py --adaptor sam3`. We build SAM3 (via
the vendored sam3-radio fork), replace its vision trunk with a tiny module
that returns the cached features verbatim, then run the standard text-prompt
flow. RADIO is never loaded at segment time — once you've extracted, segment
calls are dominated by SAM3's decoder.

Re-running with different queries against the same .pt file is the intended
fast path.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SAM3_RADIO = _REPO_ROOT / "third_party" / "sam3-radio"
for p in (str(_SAM3_RADIO), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
# Wipe any already-imported sam3 so the fork wins in this process.
for _k in list(sys.modules):
    if _k == "sam3" or _k.startswith("sam3."):
        del sys.modules[_k]

import sam3
from sam3 import build_sam3_image_model
from sam3.sam3_radio_utils import create_sam3_radio_processor

from radiov4.viz import _font

_COLORS = [
    (255, 80, 80), (80, 200, 120), (100, 140, 255),
    (255, 210, 90), (200, 90, 220), (90, 220, 220),
]


class CachedTrunk(torch.nn.Module):
    """Drop-in replacement for SAM3's ViT trunk. Returns pre-cached features
    and ignores the input tensor. Must expose `channel_list` so SAM3's neck
    can wire itself up."""

    def __init__(self, features: torch.Tensor):
        super().__init__()
        # SAM3 expects a list of feature tensors (one per hierarchical level).
        self.register_buffer("_features", features.contiguous(), persistent=False)
        self.channel_list = [features.shape[1]]

    def forward(self, images: torch.Tensor):  # noqa: ARG002
        # Expand along batch if SAM3 calls us with B>1.
        if images.shape[0] != self._features.shape[0]:
            feats = self._features.expand(images.shape[0], -1, -1, -1).contiguous()
        else:
            feats = self._features
        return [feats.to(images.device, dtype=images.dtype)]


def mask_overlay(img: Image.Image, state: dict, alpha: float = 0.5, min_score: float = 0.3) -> tuple[Image.Image, np.ndarray]:
    base = img.convert("RGBA")
    canvas = base.copy()
    n = len(state["scores"]) if "scores" in state else 0
    W, H = img.size
    # Accumulated binary mask (uint8: 0 where no object, i+1 where object i wins)
    accum = np.zeros((H, W), dtype=np.uint8)
    if n == 0:
        return base.convert("RGB"), accum
    kept = 0
    for i in range(n):
        score = float(state["scores"][i].item())
        if score < min_score:
            continue
        kept += 1
        color = _COLORS[i % len(_COLORS)]
        mask = state["masks"][i].squeeze().detach().cpu().numpy()
        if mask.ndim == 3:
            mask = mask[0]
        mbin = (mask > 0.5).astype(bool)
        accum[mbin] = np.maximum(accum[mbin], kept)
        rgba = np.zeros((*mbin.shape, 4), dtype=np.uint8)
        rgba[mbin] = (*color, int(255 * alpha))
        canvas = Image.alpha_composite(canvas, Image.fromarray(rgba))
        box = state["boxes"][i].detach().cpu().tolist()
        x0, y0, x1, y1 = [float(v) for v in box]
        d = ImageDraw.Draw(canvas)
        d.rectangle([x0, y0, x1, y1], outline=(*color, 255), width=3)
        d.text((x0 + 4, max(0, y0 - 14)), f"{score:.2f}",
               fill=(*color, 255), font=_font(13))
    return canvas.convert("RGB"), accum


def _sha256_first_mb(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
    return h.hexdigest()[:16]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True, type=Path, help=".pt from extract_radio_features.py")
    p.add_argument("--query", required=True, help="Text prompt, e.g. 'truck' or 'red cart'")
    p.add_argument("--image", type=Path, default=None,
                   help="Image to overlay on. Default: the path recorded in the .pt")
    p.add_argument("--out", type=Path, required=True, help="Output overlay PNG")
    p.add_argument("--raw-mask-out", type=Path, default=None,
                   help="Optional second output: indexed PNG where pixel value = detection index + 1")
    p.add_argument("--confidence-threshold", type=float, default=0.3)
    p.add_argument("--sam3-checkpoint", default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    blob = torch.load(args.features, map_location="cpu", weights_only=False)
    if blob["adaptor"] != "sam3":
        raise SystemExit(
            f"Features were extracted with adaptor={blob['adaptor']!r}; "
            "segment_from_features.py requires adaptor='sam3'."
        )
    feats = blob["features"].to(args.device)
    in_h, in_w = blob["input_size_hw"]
    if in_h != in_w or in_h != 1152:
        print(f"[segment] WARNING: features at {in_h}x{in_w}, SAM3+RADIO expects 1152x1152. "
              "Segmentation may be degraded.")

    image_path = args.image or Path(blob["image_path"])
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")
    if args.image is None and _sha256_first_mb(image_path) != blob.get("image_sha256_1mb"):
        print("[segment] WARNING: cached image hash mismatches current file — features may be stale.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    bpe_path = str(Path(sam3.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz")
    print(f"[segment] building SAM3 model ({image_path.name} | q={args.query!r})")
    sam3_model = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=args.sam3_checkpoint,
        load_from_HF=(args.sam3_checkpoint is None),
        eval_mode=True,
        device=args.device,
    )

    # Inject cached features. The trunk is what RADIO_Adaptor replaced in phase 2.
    sam3_model.backbone.vision_backbone.trunk = CachedTrunk(feats).to(args.device).eval()

    processor = create_sam3_radio_processor(
        sam3_model, confidence_threshold=args.confidence_threshold, resolution=in_h,
    )

    img = Image.open(image_path).convert("RGB")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(img)
        state = processor.set_text_prompt(state=state, prompt=args.query)

    overlay, accum = mask_overlay(img, state)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(args.out)
    n_kept = int(accum.max())
    print(f"[segment] {image_path.name} | q={args.query!r} -> {args.out}  objs={n_kept}/{len(state['scores'])}")
    if args.raw_mask_out is not None:
        args.raw_mask_out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(accum, mode="L").save(args.raw_mask_out)
        print(f"[segment] raw mask -> {args.raw_mask_out}")


if __name__ == "__main__":
    main()
