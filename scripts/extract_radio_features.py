"""Extract C-RADIOv4 features for one image and save to disk.

Writes a .pt file whose tensor is directly pluggable into SAM3's vision
backbone in place of the ViT trunk output (see the paired
`segment_from_features.py`). Default adaptor is `sam3` because that's the
head SAM3's decoder expects; other adaptors are also runnable for standalone
feature-extraction pipelines, but they won't work with the paired segmenter.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party" / "RADIO"))

from radiov4.model.adaptors import C_RADIOV4_ADAPTORS, build_radio_with_adaptors
from radiov4.model.preprocessing import load_image

# Must match RADIO_Adaptor.input_size in sam3-radio's sam3_radio_utils.py.
# SAM3 + RADIO runs at 1152 (vs SAM3 native's 1008) so the 16×16-patch RADIO
# grid lines up with SAM3's 72×72 expected neck input.
SAM3_INPUT_SIZE = 1152


def _sha256_first_mb(path: Path) -> str:
    """Fast identity hash — enough to detect 'wrong image' at segment time
    without paying full-file hashing on large inputs."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
    return h.hexdigest()[:16]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--out", type=Path, default=None,
                   help="Output .pt path. Default: <image>.radio-<adaptor>.pt")
    p.add_argument("--adaptor", default="sam3", choices=("sam3", "siglip2-g", "dino_v3_7b", "backbone"),
                   help="Which head's features to save. 'sam3' is required for segment_from_features.py.")
    p.add_argument("--size", default="so400m", choices=("so400m", "huge"))
    p.add_argument("--resolution", type=int, default=SAM3_INPUT_SIZE,
                   help=f"Input resolution (HxW). Default {SAM3_INPUT_SIZE} matches SAM3+RADIO.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16",
                   help="Saved-tensor dtype. float16 is what sam3-radio uses on the wire.")
    args = p.parse_args()

    if not args.image.exists():
        raise SystemExit(f"Image not found: {args.image}")

    out_path = args.out or args.image.with_suffix(f".radio-{args.adaptor}.pt")

    warnings.filterwarnings("ignore")
    # Include backbone features as a fallback when user picks that.
    want_adaptors = list(C_RADIOV4_ADAPTORS) if args.adaptor in C_RADIOV4_ADAPTORS else list(C_RADIOV4_ADAPTORS)
    model = build_radio_with_adaptors(size=args.size, adaptors=want_adaptors, device=args.device)
    patch = int(model.patch_size)

    # Load + resize to the requested square resolution. SAM3's processor does the
    # same thing internally (letterbox-then-resize), so for a faithful cache we
    # mirror its behavior: a simple resize to (res, res).
    pil = load_image(args.image)
    orig_size_wh = pil.size
    pil_resized = pil.resize((args.resolution, args.resolution), Image.BICUBIC)

    from torchvision.transforms.functional import pil_to_tensor
    x = pil_to_tensor(pil_resized).to(args.device, dtype=torch.float32).unsqueeze(0) / 255.0

    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(x)

    # Select features to save. For 'backbone' we use model backbone; for a named
    # adaptor we use out[name].features.
    if args.adaptor == "backbone":
        feats = out["backbone"].features         # (1, T, D_backbone)
    else:
        feats = out[args.adaptor].features        # (1, T, D_adaptor)

    h = args.resolution // patch
    w = args.resolution // patch
    # Rearrange to (B, D, H, W) — the exact format RADIO_Adaptor returns to
    # SAM3's neck. Critical for the paired segment script.
    feats = rearrange(feats, "b (h w) d -> b d h w", h=h, w=w).to(
        dtype={"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    ).contiguous().cpu()

    blob = {
        "features": feats,
        "feature_shape": tuple(feats.shape),
        "adaptor": args.adaptor,
        "radio_size": args.size,
        "radio_version": f"c-radio_v4-{args.size}",
        "patch_size": patch,
        "input_size_hw": (args.resolution, args.resolution),
        "image_path": str(args.image.resolve()),
        "image_size_wh": tuple(orig_size_wh),
        "image_sha256_1mb": _sha256_first_mb(args.image),
        "dtype": args.dtype,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, out_path)
    print(
        f"[extract] wrote {out_path}  "
        f"shape={tuple(feats.shape)} dtype={args.dtype}  "
        f"adaptor={args.adaptor} res={args.resolution}  "
        f"size={orig_size_wh}"
    )


if __name__ == "__main__":
    main()
