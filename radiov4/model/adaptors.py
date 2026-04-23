"""Load C-RADIOv4 with adaptor heads via the NVlabs/RADIO torch.hub path.

The HF AutoModel checkpoint does not carry adaptor weights; those live in the
torch.hub snapshot at `RESOURCE_MAP[version]`. We resolve them through a local
clone at `third_party/RADIO` so the load is reproducible and offline after
first checkpoint fetch.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Iterable

import torch
from einops import rearrange

C_RADIOV4_VERSIONS: dict[str, str] = {
    "so400m": "c-radio_v4-so400m",
    "huge": "c-radio_v4-h",
}

C_RADIOV4_ADAPTORS: tuple[str, ...] = ("siglip2-g", "dino_v3_7b", "sam3")
"""Teacher/adaptor names baked into C-RADIOv4 checkpoints."""


def _radio_repo_root() -> Path:
    root = Path(__file__).resolve().parents[2] / "third_party" / "RADIO"
    if not (root / "hubconf.py").exists():
        raise FileNotFoundError(
            f"NVlabs/RADIO clone missing at {root}. "
            "Run: git clone --depth 1 https://github.com/NVlabs/RADIO.git third_party/RADIO"
        )
    return root


def build_radio(
    size: str = "so400m",
    adaptors: Iterable[str] | None = None,
    device: str | torch.device = "cuda",
    vitdet_window_size: int | None = None,
):
    """Load a C-RADIOv4 model via torch.hub.

    adaptors:
        None (default) — load the ViT trunk only, no adaptor MLPs.
        Iterable of names — load the listed teacher adaptors. Pass
        ``C_RADIOV4_ADAPTORS`` for all three (siglip2-g, dino_v3_7b, sam3).
    """
    if size not in C_RADIOV4_VERSIONS:
        raise ValueError(f"Unknown size {size!r}; expected one of {list(C_RADIOV4_VERSIONS)}")
    repo = _radio_repo_root()
    # Make `radio.*` importable for the torch.hub local loader.
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    model = torch.hub.load(
        str(repo),
        "radio_model",
        source="local",
        version=C_RADIOV4_VERSIONS[size],
        adaptor_names=list(adaptors) if adaptors else [],
        vitdet_window_size=vitdet_window_size,
        progress=False,
        skip_validation=True,
    )
    return model.eval().to(device)


def apply_adaptor(
    radio_model,
    cached_tokens: torch.Tensor,
    input_hw: tuple[int, int],
    adaptor_name: str,
    device: str | torch.device = "cuda",
    return_fmt: str = "NCHW",
) -> torch.Tensor:
    """Run RADIO with its ViT trunk bypassed — only the named adaptor MLP runs.

    Monkey-patches ``radio_model.model.forward_features`` to return the cached
    backbone tokens, then calls the full forward so ``_extract_final`` applies
    the feature normalizer and the adaptor. The trunk is NOT invoked.

    Args:
        radio_model: model loaded with `build_radio(adaptors=[<adaptor_name>, ...])`.
        cached_tokens: shape (1, T, D_backbone), the raw trunk output from
            `extract_radio_features.py`.
        input_hw: (H, W) of the image that produced the tokens. Only the shape
            matters — the values are discarded because the trunk is bypassed.
        adaptor_name: key into `radio_model.adaptors`. Must be present on the model.
        return_fmt: 'NCHW' (default) -> (1, D_adaptor, H/patch, W/patch);
                    'NLC'           -> (1, T, D_adaptor) untouched.

    Returns:
        Adaptor features (contiguous) in the requested layout.
    """
    if adaptor_name not in radio_model.adaptors:
        raise KeyError(
            f"RADIO model has no {adaptor_name!r} adaptor; loaded adaptors are "
            f"{list(radio_model.adaptors)}. Pass adaptors=[{adaptor_name!r}] to build_radio()."
        )
    cached_tokens = cached_tokens.to(device=device)

    orig_forward_features = radio_model.model.forward_features
    param_dtype = next(radio_model.model.parameters()).dtype

    def patched(self, x):  # noqa: ARG001
        return cached_tokens.to(dtype=param_dtype)

    radio_model.model.forward_features = types.MethodType(patched, radio_model.model)

    try:
        h, w = input_hw
        # Dummy image with correct spatial shape — `_extract_final` reads x.shape
        # for grid math and passes x as AdaptorInput.images. Pixel values are
        # unused by GenericAdaptor when upsample_factor=1.
        dummy = torch.zeros(1, 3, h, w, device=device, dtype=torch.float32)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = radio_model(dummy)
    finally:
        radio_model.model.forward_features = orig_forward_features

    feats = out[adaptor_name].features
    if return_fmt == "NLC":
        return feats.contiguous()
    if return_fmt != "NCHW":
        raise ValueError(f"return_fmt must be 'NCHW' or 'NLC', got {return_fmt!r}")
    if feats.dim() == 3:
        patch = int(radio_model.patch_size)
        feats = rearrange(feats, "b (h w) d -> b d h w", h=h // patch, w=w // patch)
    return feats.contiguous()
