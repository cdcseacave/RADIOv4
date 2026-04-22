"""Thin loader for NVIDIA C-RADIOv4 vision foundation models.

Loads the HF checkpoint with custom code (`trust_remote_code=True`) and returns
the model plus the matching image processor. Downstream scripts should read
`model.patch_size`, `model.preferred_resolution`, and
`model.min_resolution_step` instead of hardcoding values.
"""

from __future__ import annotations

import torch
from transformers import AutoModel, CLIPImageProcessor

HF_REPOS: dict[str, str] = {
    "so400m": "nvidia/C-RADIOv4-SO400M",
    "huge": "nvidia/C-RADIOv4-H",
}


def build_radio_model(
    size: str = "so400m",
    device: str | torch.device = "cuda",
    dtype: torch.dtype | None = None,
):
    if size not in HF_REPOS:
        raise ValueError(
            f"Unknown RADIO size {size!r}; expected one of {list(HF_REPOS)}"
        )
    hf_repo = HF_REPOS[size]
    processor = CLIPImageProcessor.from_pretrained(hf_repo)
    model = AutoModel.from_pretrained(hf_repo, trust_remote_code=True)
    if dtype is not None:
        model = model.to(dtype=dtype)
    model = model.eval().to(device)
    return model, processor
