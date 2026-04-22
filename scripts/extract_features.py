"""Run C-RADIOv4 on one image; save summary + spatial feature map to a .pt file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radiov4.model.model_builder import HF_REPOS, build_radio_model
from radiov4.model.preprocessing import (
    load_image,
    prepare_pixel_values,
    resize_to_supported,
    spatial_to_map,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--size", choices=sorted(HF_REPOS), default="so400m")
    p.add_argument("--resolution", type=int, default=None,
                   help="Long-side resize target; snapped to model.min_resolution_step. "
                        "Default: use model.preferred_resolution.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    # Load in fp32; autocast handles mixed precision on the compute path so the
    # model's internal fp32 normalizer buffers stay compatible with the input.
    model, _ = build_radio_model(size=args.size, device=args.device, dtype=None)

    target = args.resolution if args.resolution is not None else max(model.preferred_resolution)
    image = resize_to_supported(load_image(args.image), model, target=target)
    x = prepare_pixel_values(image, device=args.device, dtype=torch.float32)
    h, w = x.shape[-2:]

    use_autocast = dtype in (torch.float16, torch.bfloat16) and str(args.device).startswith("cuda")
    ctx = torch.autocast(device_type="cuda", dtype=dtype) if use_autocast else torch.autocast(device_type="cuda", enabled=False)
    with torch.inference_mode(), ctx:
        summary, spatial = model(x)

    feature_map = spatial_to_map(spatial, h=h, w=w, patch_size=model.patch_size)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "summary": summary.detach().cpu(),
            "spatial_features": spatial.detach().cpu(),
            "feature_map": feature_map.detach().cpu(),
            "patch_size": model.patch_size,
            "input_hw": (h, w),
            "hf_repo": HF_REPOS[args.size],
            "dtype": str(dtype),
            "image_path": str(args.image),
        },
        args.out,
    )
    print(
        f"[extract] saved {args.out}  "
        f"summary={tuple(summary.shape)}  "
        f"spatial={tuple(spatial.shape)}  "
        f"map={tuple(feature_map.shape)}  "
        f"input_hw={(h, w)}"
    )


if __name__ == "__main__":
    main()
