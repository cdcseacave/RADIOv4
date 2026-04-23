"""Extract C-RADIOv4 backbone tokens for one image and save them to disk.

Loads RADIO with no adaptors, resizes the image to a fixed square
resolution, runs the ViT trunk once, and saves its raw output tokens plus
metadata to a `.pt` file. These tokens are upstream of RADIO's feature
normalizer and of every adaptor head, so any downstream consumer (the paired
`segment_from_features.py`, or a future retrieval/VLM pipeline) can apply
its own head without re-running the expensive ViT forward.

Stages and I/O:

    ┌──────────────────────────────────────────────────────────────────┐
    │ 1. parse CLI                                                     │
    │    in  : argv                                                    │
    │    out : args.image, args.out, args.resolution, args.dtype       │
    ├──────────────────────────────────────────────────────────────────┤
    │ 2. load_image + resize                                           │
    │    in  : args.image (JPEG/PNG, arbitrary H×W)                    │
    │    op  : PIL.open → .convert('RGB') → .resize(R, R) BICUBIC      │
    │    out : PIL.Image R×R   (R = args.resolution, default 1152)     │
    ├──────────────────────────────────────────────────────────────────┤
    │ 3. to tensor [0,1]                                               │
    │    in  : PIL.Image R×R                                           │
    │    op  : pil_to_tensor → /255 → unsqueeze(0) → .cuda()           │
    │    out : x    shape (1, 3, R, R) float32                         │
    ├──────────────────────────────────────────────────────────────────┤
    │ 4. build RADIO backbone-only                                     │
    │    in  : --size so400m|huge                                      │
    │    op  : torch.hub.load('third_party/RADIO', 'radio_model',      │
    │             version=c-radio_v4-<size>, adaptor_names=[])         │
    │    out : RADIOModel (ViT trunk only; no adaptor MLPs)            │
    ├──────────────────────────────────────────────────────────────────┤
    │ 5. forward trunk                                                 │
    │    in  : x    shape (1, 3, R, R)                                 │
    │    op  : x_cond = model.input_conditioner(x)     # z-score       │
    │          y     = model.model.forward_features(x_cond)            │
    │    out : y    shape (1, T, D_backbone)                           │
    │          T = (R/16)² + num_summary_tokens   D_backbone = 1152    │
    │          (pre-feature-normalizer, pre-adaptor — richest form)    │
    ├──────────────────────────────────────────────────────────────────┤
    │ 6. save                                                          │
    │    in  : y    shape (1, T, 1152)                                 │
    │    op  : y.to(args.dtype).cpu() → torch.save({...})              │
    │    out : .pt file  ~12 MB @ float16 for R=1152                   │
    │          {backbone_tokens, token_shape, input_size_hw, …}        │
    └──────────────────────────────────────────────────────────────────┘

Example:

    python scripts/extract_radio_features.py \\
        --image ~/virginia/datasets/tnt/training/Truck/images/000126.jpg \\
        --out   ~/virginia/datasets/tnt/training/Truck/Rv4output/05_extract_segment/000126.radio-backbone.pt

Pairs with `segment_from_features.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import warnings
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party" / "RADIO"))

from radiov4.model.adaptors import build_radio_with_adaptors

# SAM3 + RADIO runs at 1152x1152 (vs SAM3-native 1008) so RADIO's 16-patch grid
# lines up with SAM3's expected 72x72 neck input.
SAM3_INPUT_SIZE = 1152


def _sha256_first_mb(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
    return h.hexdigest()[:16]


def extract_backbone_features(
    model,
    pil_image: Image.Image,
    resolution: int,
    device: str,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Run only the RADIO trunk and return `y` plus the (H, W) of the input."""
    from torchvision.transforms.functional import pil_to_tensor

    img = pil_image.resize((resolution, resolution), Image.BICUBIC)
    x = pil_to_tensor(img).to(device, dtype=torch.float32).unsqueeze(0) / 255.0
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        x_cond = model.input_conditioner(x)
        y = model.model.forward_features(x_cond)
    return y.detach(), (resolution, resolution)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--out", type=Path, default=None,
                   help="Output .pt path. Default: <image>.radio-backbone.pt")
    p.add_argument("--size", default="so400m", choices=("so400m", "huge"))
    p.add_argument("--resolution", type=int, default=SAM3_INPUT_SIZE,
                   help=f"Input resolution (H=W). Default {SAM3_INPUT_SIZE} matches SAM3+RADIO.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    args = p.parse_args()

    if not args.image.exists():
        raise SystemExit(f"Image not found: {args.image}")
    out_path = args.out or args.image.with_suffix(".radio-backbone.pt")

    warnings.filterwarnings("ignore")
    # No adaptors at extract time — trunk output alone is sufficient.
    model = build_radio_with_adaptors(size=args.size, adaptors=[], device=args.device)

    pil = Image.open(args.image).convert("RGB")
    orig_size_wh = pil.size
    y, (h, w) = extract_backbone_features(model, pil, args.resolution, args.device)

    save_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    y_cpu = y.to(save_dtype).contiguous().cpu()

    blob = {
        "backbone_tokens": y_cpu,            # raw trunk output, pre-_extract_final
        "token_shape": tuple(y_cpu.shape),
        "radio_size": args.size,
        "radio_version": f"c-radio_v4-{args.size}",
        "patch_size": int(model.patch_size),
        "input_size_hw": (h, w),
        "image_path": str(args.image.resolve()),
        "image_size_wh": tuple(orig_size_wh),
        "image_sha256_1mb": _sha256_first_mb(args.image),
        "dtype": args.dtype,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, out_path)
    print(
        f"[extract] wrote {out_path}  "
        f"shape={tuple(y_cpu.shape)} dtype={args.dtype} "
        f"res={h}x{w} size={orig_size_wh}"
    )


if __name__ == "__main__":
    main()
