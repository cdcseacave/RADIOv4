"""Segment an image from pre-extracted RADIO backbone tokens + a text query.

Loads a `.pt` from `extract_radio_features.py`, applies the RADIO sam3
adaptor (a small MLP, ~3 ms) via a trunk-bypass monkey-patch that skips the
ViT, wires the resulting (1, 1024, 72, 72) tensor into SAM3's vision neck
through a `CachedTrunk`, and runs SAM3's standard text-prompt flow. The
expensive RADIO ViT forward was paid at extract time — segment time pays
only the adaptor MLP + SAM3 decoder (~60 ms for the decoder).

Pixel independence at mask-estimation time (empirically verified):
    Once `CachedTrunk` is in place, `Sam3Processor.set_image(image)` only
    reads `image.size` (stored as `original_height`/`original_width` to
    drive the final mask upsampling). The tensor that `backbone.forward_image`
    is called with is passed to `CachedTrunk`, which ignores pixel values and
    returns the cached features unchanged. Running the full text-prompt flow
    with a black image of the same (W, H) produces bit-exact identical masks,
    boxes, and scores. This is why `--mask-only` mode works: we construct a
    zero-valued PIL image from the `image_size_wh` recorded in the .pt and
    never open the source file. The pixels are only needed in stage 7 to
    render the overlay canvas.

Stages and I/O:

    ┌──────────────────────────────────────────────────────────────────┐
    │ 1. parse CLI + load cached features                              │
    │    in  : --features path/to/*.radio-backbone.pt, --query "truck" │
    │    op  : torch.load(...)                                         │
    │    out : cached  shape (1, T, 1152)   (raw trunk tokens)         │
    │          in_hw = (1152, 1152)                                    │
    │          img_wh = recorded source image size (W, H)              │
    ├──────────────────────────────────────────────────────────────────┤
    │ 2. build RADIO with sam3 adaptor (trunk weights unused)          │
    │    in  : radio_size from .pt (so400m|huge)                       │
    │    op  : torch.hub.load(..., adaptor_names=['sam3'])             │
    │    out : radio                                                   │
    ├──────────────────────────────────────────────────────────────────┤
    │ 3. apply_sam3_adaptor — trunk bypass                             │
    │    in  : cached  shape (1, T, 1152)                              │
    │    op  : monkey-patch radio.model.forward_features → cached      │
    │          dummy = zeros(1, 3, 1152, 1152)                         │
    │          out = radio(dummy)             # _extract_final runs    │
    │          feats = rearrange(out['sam3'].features,                 │
    │                     'b (h w) d -> b d h w', h=72, w=72)          │
    │    out : feats  shape (1, 1024, 72, 72)  (fp16/bf16)             │
    ├──────────────────────────────────────────────────────────────────┤
    │ 4. build SAM3 (mranzinger/sam3-radio fork)                       │
    │    in  : optional --sam3-checkpoint (else HF auto-download)      │
    │    op  : build_sam3_image_model(..., device='cuda')              │
    │    out : sam3_model                                              │
    ├──────────────────────────────────────────────────────────────────┤
    │ 5. inject CachedTrunk                                            │
    │    in  : feats  shape (1, 1024, 72, 72)                          │
    │    op  : sam3_model.backbone.vision_backbone.trunk =             │
    │              CachedTrunk(feats)                                  │
    │    out : SAM3 now returns cached feats for any forward           │
    ├──────────────────────────────────────────────────────────────────┤
    │ 6. text-prompt inference                                         │
    │    in  : probe_img (PIL.Image — only .size is read, pixels are   │
    │            discarded by CachedTrunk), args.query                 │
    │          --mask-only: probe_img = Image.new('RGB', img_wh)       │
    │          otherwise  : probe_img = Image.open(image_path)         │
    │    op  : proc = create_sam3_radio_processor(sam3_model)          │
    │          state = proc.set_image(probe_img)                       │
    │                      # internally calls backbone.forward_image,  │
    │                      # which routes into CachedTrunk             │
    │          state = proc.set_text_prompt(state, args.query)         │
    │    out : state = {'masks':[...], 'boxes':[...], 'scores':[...],  │
    │                   'original_height':H, 'original_width':W}       │
    ├──────────────────────────────────────────────────────────────────┤
    │ 7. render + write                                                │
    │    normal mode (needs real pixels):                              │
    │      op  : mask_overlay(canvas_img, state) — alpha-blend per-obj │
    │            colors, draw bboxes+scores                            │
    │      out : overlay PNG at args.out                               │
    │            optional indexed mask PNG at args.raw_mask_out        │
    │    --mask-only (no pixels, no overlay):                          │
    │      op  : accumulate_masks_indexed(state, (H, W))               │
    │      out : indexed PNG at args.out (0=bg, i=object i, uint8)     │
    └──────────────────────────────────────────────────────────────────┘

Examples:

    # Default — writes a colored overlay PNG of the source image + masks:
    python scripts/segment_from_features.py \\
        --features ~/virginia/datasets/tnt/training/Truck/Rv4output/05_extract_segment/000126.radio-backbone.pt \\
        --query    truck \\
        --out      ~/virginia/datasets/tnt/training/Truck/Rv4output/05_extract_segment/000126_truck.png

    # Mask-only — no source image is opened, no overlay is rendered;
    # output is an indexed mask PNG with pixel value = detection index + 1:
    python scripts/segment_from_features.py \\
        --features ~/virginia/datasets/tnt/training/Truck/Rv4output/05_extract_segment/000126.radio-backbone.pt \\
        --query    truck \\
        --out      ~/virginia/datasets/tnt/training/Truck/Rv4output/05_extract_segment/000126_truck.mask.png \\
        --mask-only
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SAM3_RADIO = _REPO_ROOT / "third_party" / "sam3-radio"
_RADIO = _REPO_ROOT / "third_party" / "RADIO"
for p in (str(_SAM3_RADIO), str(_RADIO), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
# Swap to the fork's sam3 package.
for _k in list(sys.modules):
    if _k == "sam3" or _k.startswith("sam3."):
        del sys.modules[_k]

import sam3
from sam3 import build_sam3_image_model
from sam3.sam3_radio_utils import create_sam3_radio_processor

from radiov4.model.adaptors import build_radio_with_adaptors
from radiov4.viz import _font

_COLORS = [
    (255, 80, 80), (80, 200, 120), (100, 140, 255),
    (255, 210, 90), (200, 90, 220), (90, 220, 220),
]


def apply_sam3_adaptor(
    radio_model,
    cached_tokens: torch.Tensor,
    input_hw: tuple[int, int],
    device: str,
) -> torch.Tensor:
    """Run RADIO with its trunk bypassed — only the sam3 adaptor MLP runs.

    Returns (1, 1024, 72, 72) — the input SAM3's neck expects.
    """
    assert "sam3" in radio_model.adaptors, \
        "RADIO must be loaded with adaptor_names=['sam3']"
    cached_tokens = cached_tokens.to(device=device)

    # Monkey-patch the trunk's forward_features to return our cached tensor.
    # `_extract_final` expects the dtype to match the conditioner output, so
    # we match the model's parameter dtype at run time.
    orig_forward_features = radio_model.model.forward_features
    param_dtype = next(radio_model.model.parameters()).dtype

    def patched_forward_features(self, x):  # noqa: ARG001
        return cached_tokens.to(dtype=param_dtype)

    radio_model.model.forward_features = types.MethodType(patched_forward_features, radio_model.model)

    try:
        # Dummy image with correct spatial shape — the adaptor at upsample_factor=1
        # ignores pixel values, but _extract_final reads x.shape for grid math
        # and passes x as AdaptorInput.images.
        h, w = input_hw
        dummy = torch.zeros(1, 3, h, w, device=device, dtype=torch.float32)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = radio_model(dummy)
    finally:
        radio_model.model.forward_features = orig_forward_features

    feats = out["sam3"].features                 # (1, T, 1024) or already NCHW
    if feats.dim() == 3:
        patch = int(radio_model.patch_size)
        grid_h = h // patch
        grid_w = w // patch
        feats = rearrange(feats, "b (h w) d -> b d h w", h=grid_h, w=grid_w)
    return feats.contiguous()


class CachedTrunk(torch.nn.Module):
    """Drop-in for SAM3's ViT trunk. Returns the sam3-adaptor features and
    ignores input pixels. `channel_list` must match for SAM3's neck wiring."""

    def __init__(self, features: torch.Tensor):
        super().__init__()
        self.register_buffer("_features", features.contiguous(), persistent=False)
        self.channel_list = [features.shape[1]]

    def forward(self, images: torch.Tensor):
        if images.shape[0] != self._features.shape[0]:
            feats = self._features.expand(images.shape[0], -1, -1, -1).contiguous()
        else:
            feats = self._features
        return [feats.to(images.device, dtype=images.dtype)]


def accumulate_masks_indexed(
    state: dict, image_hw: tuple[int, int], min_score: float = 0.3
) -> tuple[np.ndarray, int]:
    """Build an indexed mask (0 = background, i = detection i) from SAM3 state.
    No PIL or rendering cost — usable when no image pixels are available."""
    H, W = image_hw
    accum = np.zeros((H, W), dtype=np.uint8)
    n = len(state.get("scores", []))
    kept = 0
    for i in range(n):
        score = float(state["scores"][i].item())
        if score < min_score:
            continue
        kept += 1
        mask = state["masks"][i].squeeze().detach().cpu().numpy()
        if mask.ndim == 3:
            mask = mask[0]
        mbin = mask > 0.5
        accum[mbin] = np.maximum(accum[mbin], kept)
    return accum, kept


def mask_overlay(
    img: Image.Image, state: dict, alpha: float = 0.5, min_score: float = 0.3
) -> tuple[Image.Image, np.ndarray, int]:
    """Alpha-blend per-detection colored masks + bbox on top of `img`."""
    W, H = img.size
    accum, kept = accumulate_masks_indexed(state, (H, W), min_score=min_score)
    base = img.convert("RGBA")
    canvas = base.copy()
    draw = ImageDraw.Draw(canvas)
    n = len(state.get("scores", []))
    k = 0
    for i in range(n):
        score = float(state["scores"][i].item())
        if score < min_score:
            continue
        k += 1
        color = _COLORS[i % len(_COLORS)]
        mbin = accum == k
        rgba = np.zeros((*mbin.shape, 4), dtype=np.uint8)
        rgba[mbin] = (*color, int(255 * alpha))
        canvas = Image.alpha_composite(canvas, Image.fromarray(rgba))
        draw = ImageDraw.Draw(canvas)
        box = state["boxes"][i].detach().cpu().tolist()
        x0, y0, x1, y1 = [float(v) for v in box]
        draw.rectangle([x0, y0, x1, y1], outline=(*color, 255), width=3)
        draw.text((x0 + 4, max(0, y0 - 14)), f"{score:.2f}",
                  fill=(*color, 255), font=_font(13))
    return canvas.convert("RGB"), accum, kept


def _sha256_first_mb(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
    return h.hexdigest()[:16]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True, type=Path,
                   help=".pt from extract_radio_features.py (backbone tokens)")
    p.add_argument("--query", required=True, help="Text prompt, e.g. 'truck'")
    p.add_argument("--image", type=Path, default=None,
                   help="Image to overlay on. Default: path recorded in .pt. "
                        "Ignored when --mask-only is set.")
    p.add_argument("--out", type=Path, required=True,
                   help="Output path. Overlay PNG by default; indexed mask "
                        "PNG when --mask-only is set.")
    p.add_argument("--raw-mask-out", type=Path, default=None,
                   help="Additional indexed-mask PNG (0=bg, i=object i). "
                        "Ignored when --mask-only is set.")
    p.add_argument("--mask-only", action="store_true",
                   help="Skip loading the source image and skip overlay "
                        "rendering. Writes only the indexed mask to --out. "
                        "CachedTrunk makes pixel values irrelevant at "
                        "mask-estimation time — only (W, H) from the .pt is "
                        "needed to frame the output.")
    p.add_argument("--confidence-threshold", type=float, default=0.3)
    p.add_argument("--sam3-checkpoint", default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    blob = torch.load(args.features, map_location="cpu", weights_only=False)
    cached = blob["backbone_tokens"]
    in_h, in_w = blob["input_size_hw"]
    if in_h != in_w or in_h != 1152:
        print(f"[segment] WARNING: features at {in_h}x{in_w}, SAM3+RADIO expects 1152x1152.")

    # Image handling: in mask-only mode we never open the source file; a
    # zero-valued PIL.Image of the recorded (W, H) produces bit-exact masks
    # because CachedTrunk ignores pixel values at mask-estimation time.
    img_w, img_h = blob["image_size_wh"]
    if args.mask_only:
        probe_img = Image.new("RGB", (img_w, img_h))
        canvas_img = None
        tag = "<mask-only>"
    else:
        image_path = args.image or Path(blob["image_path"])
        if not image_path.exists():
            raise SystemExit(f"Image not found: {image_path}")
        if args.image is None and _sha256_first_mb(image_path) != blob.get("image_sha256_1mb"):
            print("[segment] WARNING: cached image hash mismatches current file — features may be stale.")
        canvas_img = Image.open(image_path).convert("RGB")
        probe_img = canvas_img
        tag = image_path.name

    # Load RADIO with sam3 adaptor, then run JUST the adaptor via trunk bypass.
    print(f"[segment] loading RADIO (for sam3 adaptor)...")
    radio = build_radio_with_adaptors(size=blob["radio_size"], adaptors=["sam3"], device=args.device)
    sam3_feats = apply_sam3_adaptor(radio, cached, (in_h, in_w), args.device)
    print(f"[segment] sam3-adaptor features: {tuple(sam3_feats.shape)}")

    # Free RADIO weights now — SAM3 will need memory.
    del radio
    torch.cuda.empty_cache()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    bpe_path = str(Path(sam3.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz")
    print(f"[segment] building SAM3 model ({tag} | q={args.query!r})")
    sam3_model = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=args.sam3_checkpoint,
        load_from_HF=(args.sam3_checkpoint is None),
        eval_mode=True,
        device=args.device,
    )
    sam3_model.backbone.vision_backbone.trunk = CachedTrunk(sam3_feats).to(args.device).eval()

    processor = create_sam3_radio_processor(
        sam3_model, confidence_threshold=args.confidence_threshold, resolution=in_h,
    )

    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(probe_img)
        state = processor.set_text_prompt(state=state, prompt=args.query)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.mask_only:
        accum, n_kept = accumulate_masks_indexed(
            state, (img_h, img_w), min_score=args.confidence_threshold,
        )
        Image.fromarray(accum, mode="L").save(args.out)
        print(f"[segment/mask-only] q={args.query!r} -> {args.out}  "
              f"objs={n_kept}/{len(state['scores'])}")
    else:
        overlay, accum, n_kept = mask_overlay(
            canvas_img, state, min_score=args.confidence_threshold,
        )
        overlay.save(args.out)
        print(f"[segment] {tag} q={args.query!r} -> {args.out}  "
              f"objs={n_kept}/{len(state['scores'])}")
        if args.raw_mask_out is not None:
            args.raw_mask_out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(accum, mode="L").save(args.raw_mask_out)
            print(f"[segment] raw mask -> {args.raw_mask_out}")


if __name__ == "__main__":
    main()
