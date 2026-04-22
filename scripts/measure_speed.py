"""Throughput benchmark for C-RADIOv4 across a few input resolutions."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radiov4.model.model_builder import HF_REPOS, build_radio_model


def bench(model, h: int, w: int, device: str, dtype: torch.dtype, warmup: int, iters: int) -> float:
    # Input stays fp32; autocast handles the mixed-precision math. RADIO's internal
    # normalizer keeps fp32 buffers, so casting the whole model breaks that path.
    x = torch.rand(1, 3, h, w, device=device, dtype=torch.float32)
    use_autocast = dtype in (torch.float16, torch.bfloat16) and device.startswith("cuda")
    ctx = (
        torch.autocast(device_type="cuda", dtype=dtype)
        if use_autocast
        else torch.autocast(device_type="cuda", enabled=False)
    )
    with torch.inference_mode(), ctx:
        for _ in range(warmup):
            model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
    return (t1 - t0) / iters * 1000.0  # ms/image


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=sorted(HF_REPOS), default="so400m")
    p.add_argument("--resolutions", default="384,512,768",
                   help="Comma-separated long-side resolutions")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    args = p.parse_args()

    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    # Load model in fp32; let autocast handle mixed precision in `bench`.
    model, _ = build_radio_model(size=args.size, device=args.device, dtype=None)

    print(f"[bench] size={args.size} dtype={args.dtype} patch={model.patch_size} "
          f"step={model.min_resolution_step}")
    for tgt in (int(x) for x in args.resolutions.split(",")):
        h, w = model.get_nearest_supported_resolution(tgt, tgt)
        ms = bench(model, h, w, args.device, dtype, args.warmup, args.iters)
        tokens = (h // model.patch_size) * (w // model.patch_size)
        print(f"[bench] {h:4d}x{w:4d}  tokens={tokens:6d}  {ms:7.2f} ms/img  "
              f"{1000.0/ms:6.1f} img/s")


if __name__ == "__main__":
    main()
