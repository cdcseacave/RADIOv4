"""Load C-RADIOv4 with adaptor heads via the NVlabs/RADIO torch.hub path.

The HF AutoModel checkpoint does not carry adaptor weights; those live in the
torch.hub snapshot at `RESOURCE_MAP[version]`. We resolve them through a local
clone at `third_party/RADIO` so the load is reproducible and offline after
first checkpoint fetch.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import torch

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
