# RADIOv4 pipeline

Feature-extraction and text-prompted segmentation pipeline around NVIDIA
**C-RADIOv4** vision foundation models (`nvidia/C-RADIOv4-SO400M` by default).
Built to coexist with the sibling `sam3` pipeline at `/home/ubuntu/sam3` — both
share the `sam3` conda env and can run in the same Python process.

Two usage modes:

- **Standalone feature extraction** — load RADIO, get dense + summary features
  for arbitrary downstream use (retrieval, VLM bridges, dense prediction).
- **Text-prompted segmentation via SAM3** — RADIO backbone tokens cached to disk,
  SAM3's ViT trunk replaced at inference time by a small module that streams
  those cached features straight into SAM3's mask decoder.

## Quick start

```bash
conda activate sam3
pip install -e .

# Fetch the three pinned upstream repos into third_party/
bash scripts/setup_third_party.sh

# Pre-warm the HF cache (~1.7 GB for SO400M)
python scripts/download_model.py --size so400m
```

## Project layout

```
RADIOv4/
├── README.md                           — this file
├── CLAUDE.md                           — project memory / guidance for Claude Code
├── pyproject.toml                      — radiov4 package + runtime deps
├── .gitignore                          — excludes outputs/, checkpoints/, third_party/
│
├── radiov4/                            — pip-installable package
│   ├── __init__.py
│   ├── viz.py                          — PCA-to-RGB, grid composition, font loader
│   ├── model/
│   │   ├── __init__.py
│   │   ├── model_builder.py            — HF AutoModel loader (simple path)
│   │   ├── adaptors.py                 — torch.hub loader with adaptor_names
│   │   └── preprocessing.py            — resize_to_supported, spatial_to_map
│   └── tasks/
│       ├── __init__.py
│       └── adaptors.py                 — hydra-callable adaptor task
│
├── scripts/                            — argparse entry points
│   ├── setup_third_party.sh            — clone + pin upstream commits
│   ├── download_model.py               — pre-warm HF cache
│   │
│   ├── extract_features.py             — generic RADIO feature dump (.pt)
│   ├── visualize_features.py           — PCA RGB overlay for a dumped .pt
│   ├── measure_speed.py                — throughput benchmark (bf16 autocast)
│   │
│   ├── phase1_adaptors.py              — 5-panel PCA grid per frame: backbone + 3 adaptors
│   ├── phase2_sam3_radio.py            — SAM3 native vs SAM3+RADIO, text-prompted masks
│   ├── phase4_featsharp.py             — training-free tile-2x/3x feature upsampling
│   ├── phase5_queries.py               — orchestrator: N frames × N queries → composite PNGs
│   ├── run_hydra.py                    — hydra entry point (phase 3)
│   │
│   ├── extract_radio_features.py       — cache RADIO backbone tokens for one image
│   ├── segment_from_features.py        — backbone .pt + text query → mask/overlay PNG
│   └── bench_extract_segment.py        — current vs previous mode timing harness
│
├── configs/
│   ├── default.yaml                    — reference config for argparse scripts
│   └── hydra/                          — composable hydra groups
│       ├── config.yaml
│       ├── model/                      — radio_so400m.yaml, radio_huge.yaml
│       ├── data/                       — truck.yaml
│       ├── task/                       — adaptors.yaml
│       └── viz/                        — grid.yaml
│
├── assets/
│   └── radio.png                       — smoke-test image (pulled from NVlabs/RADIO)
│
├── examples/                           — (reserved for notebooks)
│
├── outputs/                            — gitignored; script outputs (.pt, .png)
│
└── third_party/                        — gitignored; populated by setup_third_party.sh
    ├── RADIO/                          — NVlabs/RADIO            (commit fbd19ec)
    ├── sam3-radio/                     — mranzinger/sam3-radio   (commit 9fcfaac)
    └── FeatSharp/                      — NVlabs/FeatSharp        (commit 6ce9b18)
```

## Third-party dependencies

All three upstreams are checked out as git clones under `third_party/` (gitignored,
pinned by `scripts/setup_third_party.sh`). Each repo is kept whole rather than
vendored selectively because they're active research codebases — updating a pin
is one line.

### `third_party/RADIO` — [NVlabs/RADIO](https://github.com/NVlabs/RADIO)
**Why it's needed.** The HuggingFace `nvidia/C-RADIOv4-SO400M` checkpoint ships
only the ViT trunk weights; the teacher adaptor heads (siglip2-g, dino_v3_7b,
sam3) live on a separate torch.hub path backed by this repo. Every script that
uses adaptors (`phase1_adaptors.py`, `phase2_sam3_radio.py`,
`segment_from_features.py`, `phase5_queries.py`, `phase4_featsharp.py` via the
shared `RadioTileGenerator` wrapper) resolves the model through:
```python
torch.hub.load('third_party/RADIO', 'radio_model', source='local',
               version='c-radio_v4-so400m',
               adaptor_names=['siglip2-g', 'dino_v3_7b', 'sam3'])
```
The `radio/` package inside the repo also holds the adaptor MLP definitions
(`adaptor_mlp.py`, `adaptor_generic.py`) and the `RESOURCE_MAP` with pinned
checkpoint URLs. Used transitively by `radiov4.model.adaptors.build_radio_with_adaptors`.

### `third_party/sam3-radio` — [mranzinger/sam3-radio](https://github.com/mranzinger/sam3-radio)
**Why it's needed.** A fork of `facebookresearch/sam3` that adds
`sam3/sam3_radio_utils.py` — specifically the `RADIO_Adaptor` nn.Module that
replaces SAM3's ViT trunk, plus the helpers
`load_radio_model`, `replace_sam3_encoder`, and `create_sam3_radio_processor`.
It also adjusts the SAM3 image resolution from 1008 (native, patch-14) to
1152 (RADIO, patch-16) so the feature grids line up (72×72 vs SAM3's expected
72×72). Used by `phase2_sam3_radio.py`, `phase5_queries.py`, and
`segment_from_features.py`. Those scripts insert the fork at the front of
`sys.path` **only in their own process** so the upstream `sam3` package (at
`/home/ubuntu/sam3`) stays authoritative everywhere else.

### `third_party/FeatSharp` — [NVlabs/FeatSharp](https://github.com/NVlabs/FeatSharp)
**Why it's needed.** Implementation of the FeatSharp paper (ICML 2025,
[arXiv:2502.16025](https://arxiv.org/abs/2502.16025)) — "Your Vision Model
Features, Sharper". Contains upsampler architectures under
`featsharp/upsampler_modules/{featsharp,featup,tile,loftup,carafe,sapa,
resfu,jafar}.py` plus featurizer wrappers. **No pretrained upsampler
weights are shipped**, so `phase4_featsharp.py` uses `TileUpsampler` via
the `'tile-Nx'` magic-string branch of `load_from_file`, which is
training-free: split the input into an N×N grid, run the model on each
tile at native resolution, stitch. The repo also provides
`featsharp/featurizers/radio.py` (a RADIO→FeatSharp adapter, used as a
reference for `RadioTileGenerator` in `phase4_featsharp.py`).

## Scripts

### Core feature extraction

```bash
# Generic .pt dump (summary + spatial_features + feature_map + metadata)
python scripts/extract_features.py --image assets/radio.png --out outputs/radio.pt

# PCA-colorize a spatial feature map
python scripts/visualize_features.py --features outputs/radio.pt --out outputs/radio_pca.png

# Throughput benchmark at multiple resolutions (bf16 via autocast)
python scripts/measure_speed.py --size so400m --resolutions 384,512,768
```

### Phase scripts (dataset-level visualizations)

Defaults write to `~/virginia/datasets/tnt/training/Truck/Rv4output/<N_phase>/`.

```bash
# Phase 1 — per-adaptor PCA grids (backbone + siglip2-g + dino_v3_7b + sam3)
python scripts/phase1_adaptors.py --stride 25

# Phase 2 — SAM3 native vs SAM3+RADIO encoder, text-prompted masks
python scripts/phase2_sam3_radio.py --stride 25 --text-prompt truck

# Phase 3 — same adaptor task, driven by hydra
python scripts/run_hydra.py                              # defaults
python scripts/run_hydra.py model=radio_huge data.stride=10

# Phase 4 — training-free FeatSharp tile upsampling (2×, 3×)
python scripts/phase4_featsharp.py --stride 25

# Phase 5 — orchestrator: 11 frames × 3 text queries, composed into 2×2 PNGs
python scripts/phase5_queries.py --stride 25 --queries tree truck concrete
```

### Extract / segment pair (cached-features workflow)

Extract RADIO's **backbone tokens** (pre-adaptor, pre-normalizer) once per
image, then apply the sam3 adaptor + run SAM3 per query. The backbone cache is
adaptor-agnostic — one `.pt` can later feed any teacher head.

```bash
# 1. Extract raw trunk tokens (~12 MB fp16 .pt for 1152×1152)
python scripts/extract_radio_features.py \
    --image ~/virginia/datasets/tnt/training/Truck/images/000126.jpg \
    --out   outputs/000126.radio-backbone.pt

# 2. Segment for a text query (overlay PNG + optional indexed raw mask)
python scripts/segment_from_features.py \
    --features   outputs/000126.radio-backbone.pt \
    --query      truck \
    --out        outputs/000126_truck.png

# 3. Mask-only variant — skips PIL load and overlay rendering entirely.
#    Produces a bit-exact-identical indexed mask without opening the source
#    image, because once SAM3's trunk is replaced by CachedTrunk, only the
#    image dimensions recorded in the .pt matter.
python scripts/segment_from_features.py \
    --features   outputs/000126.radio-backbone.pt \
    --query      truck \
    --out        outputs/000126_truck.mask.png \
    --mask-only
```

### Benchmarks

```bash
# Compare current (backbone cache) vs previous (sam3-direct cache) modes
# in one Python process, per-stage wall time:
python scripts/bench_extract_segment.py
```
Last run on A100-40GB (one image, one query, cold):
| mode | extract | segment | total |
|---|---|---|---|
| current (backbone cache) | 4.4 s | 12.9 s | **17.3 s** |
| previous (sam3-direct) | 2.5 s | 7.8 s | **10.3 s** |

The 7 s gap is model-load overhead (current mode loads RADIO a second time at
segment time for adaptor flexibility). Amortized per-query cost once the .pt
is reused: ~60 ms in both modes.

## Environment

The `sam3` conda env is shared. Packages touched by this pipeline:

| package | source | notes |
|---|---|---|
| `torch` 2.10.0+cu128 | sam3 | Ampere+ TF32; A100 40GB tested |
| `transformers` 5.5.4 | sam3 | `AutoModel.from_pretrained(..., trust_remote_code=True)` |
| `timm` ≥1.0.17 | sam3 | RADIO ViT backbone code |
| `einops` | sam3 | token↔feature-map rearrangements |
| `huggingface_hub` | sam3 | checkpoint resolution |
| `sam3` 0.1.0 | `pip install -e /home/ubuntu/sam3` | **Not imported by this pipeline.** All sam3 imports resolve to `third_party/sam3-radio` via a `sys.path` insert. Kept only because the conda env already has it for unrelated work on upstream sam3. You could `pip uninstall sam3` and every RADIOv4 script would still work. |
| `open_clip_torch` 3.3.0 | added by this pipeline | RADIO custom code imports `open_clip` unconditionally |
| `hydra-core` 1.3.2 | added for phase 3 | config composition |

## Licensing

| Artifact | License |
|---|---|
| C-RADIOv4-* weights | NVIDIA Open Model License (commercial-permissive) |
| Pipeline code in this repo | MIT |
| SAM3 weights | Meta license — distinct terms |
| `third_party/RADIO` | NVIDIA Source Code License (non-commercial for research code; C-RADIO weights commercial-permissive per above) |
| `third_party/sam3-radio` | per its LICENSE file |
| `third_party/FeatSharp` | NVIDIA Source Code License v2 (research-only) |

Review each `third_party/*/LICENSE` before redistribution.
