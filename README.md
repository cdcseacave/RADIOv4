# RADIOv4 pipeline

Feature-extraction pipeline around NVIDIA **C-RADIOv4** vision foundation models
(`nvidia/C-RADIOv4-SO400M` by default). Designed to coexist with the sibling
`sam3` pipeline at `/home/ubuntu/sam3` — both share the `sam3` conda env.

## Quick start

```bash
conda activate sam3
pip install -e .

# Pre-warm the HF cache (~1.7 GB for SO400M)
python scripts/download_model.py --size so400m

# Extract features on one image
python scripts/extract_features.py \
    --image assets/radio.png \
    --out outputs/radio.pt

# PCA-colorize the spatial feature map
python scripts/visualize_features.py \
    --features outputs/radio.pt \
    --out outputs/radio_pca.png

# Benchmark throughput
python scripts/measure_speed.py --size so400m --resolutions 384,512,768
```

## Model I/O

Inputs are float tensors in `[0, 1]`, shape `(B, 3, H, W)`. RADIO normalizes
internally. `H` and `W` must each be a multiple of `model.min_resolution_step`
(16 for C-RADIOv4). Use `model.get_nearest_supported_resolution(h, w)` or the
helper `radiov4.model.preprocessing.resize_to_supported`.

Forward returns `(summary, spatial_features)`:
- `summary`: `(B, C)` — image-level embedding (ViT CLS-like).
- `spatial_features`: `(B, H·W/patch², D)` — dense tokens. Reshape with
  `spatial_to_map` to get `(B, D, H/patch, W/patch)`.

Useful attributes on the loaded model:
- `model.patch_size` — `16` for C-RADIOv4.
- `model.preferred_resolution` — training resolution tuple.
- `model.min_resolution_step` — required divisor for H and W.
- `model.make_preprocessor_external()` — returns a module for out-of-model normalization.

## Layout

```
radiov4/            # package — model loader and preprocessing
scripts/            # argparse entry points
examples/           # notebooks
configs/            # reference YAML config
assets/             # sample images for smoke tests
outputs/            # (gitignored) script outputs
```

The package mirrors the `sam3/` package layout so shared helpers can be
imported across both pipelines, e.g. `from sam3.model.io_utils import ...` for
video frame loading.

## Licensing

- Model weights (`nvidia/C-RADIOv4-*`): **NVIDIA Open Model License** (commercial-permissive).
- Pipeline code in this repo: MIT (see `pyproject.toml`).
- SAM3 weights (separate package): **Meta license** — distinct terms.

## Next phases (not yet wired)

- Adaptor heads (`siglip2-g`, `dino_v3`, `sam3`) via `torch.hub.load('NVlabs/RADIO', 'radio_model', adaptor_names=[...])`.
- Replacing the SAM3 vision encoder with C-RADIOv4 — reference impl at
  `github.com/mranzinger/sam3-radio/blob/main/demo_sam3_radio.py`.
- Hydra configs promoted from `configs/default.yaml`.
