"""Pre-download a C-RADIOv4 checkpoint + processor into the HF hub cache."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radiov4.model.model_builder import HF_REPOS, build_radio_model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=sorted(HF_REPOS), default="so400m")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    print(f"[download] pulling {HF_REPOS[args.size]} ...")
    model, processor = build_radio_model(size=args.size, device=args.device)
    n = sum(p.numel() for p in model.parameters())
    print(f"[download] OK  params={n/1e6:.1f}M  patch={model.patch_size}  "
          f"preferred={model.preferred_resolution}  step={model.min_resolution_step}")


if __name__ == "__main__":
    main()
