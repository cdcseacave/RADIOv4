# RADIOv4 — project guidance for Claude Code

Read this before making changes. The README is user-facing; this file captures
the non-obvious things a future Claude session needs to avoid repeating
mistakes.

## What this project is

A pipeline around NVIDIA C-RADIOv4 vision foundation models that coexists with
the sibling `sam3` pipeline in `/home/ubuntu/sam3`. Two execution modes:
standalone feature extraction, and SAM3 text-prompted segmentation with RADIO
replacing SAM3's ViT trunk.

## Environment

- Conda env: **`sam3`**. Both pipelines must import cleanly in the same
  process — don't add a version of any dependency that conflicts with what
  `/home/ubuntu/sam3/pyproject.toml` pins.
- GPU target: A100-40GB; bf16 via `torch.autocast` is the standard path.
- Hardcoded dataset paths in phase scripts default to
  `~/virginia/datasets/tnt/training/Truck/images` → outputs to
  `~/virginia/datasets/tnt/training/Truck/Rv4output/`. Override with
  `--images-dir` / `--out-dir`.

## Third-party layout

`third_party/` is gitignored. After `git clone`, run
`bash scripts/setup_third_party.sh` to populate it at the pinned commits:

- `third_party/RADIO` (NVlabs/RADIO @ fbd19ec) — adaptor weights source via torch.hub.
- `third_party/sam3-radio` (mranzinger/sam3-radio @ 9fcfaac) — the fork of sam3
  that exposes `RADIO_Adaptor`, `replace_sam3_encoder`, and the 1152-res processor.
- `third_party/FeatSharp` (NVlabs/FeatSharp @ 6ce9b18) — `TileUpsampler` for
  training-free feature upsampling (phase 4).

## Non-obvious things a future session will trip on

### Adaptor names
The teacher/adaptor names in C-RADIOv4-SO400M are
**`siglip2-g`, `dino_v3_7b`, `sam3`**. The README documentation says
"dino_v3" — that's wrong; passing `dino_v3` raises `KeyError` from the
adaptor registry. Ground truth is the checkpoint's `args.teachers` list.

### Dtype casting vs autocast
Do **not** call `.to(dtype=torch.bfloat16)` on RADIO models — the
`input_conditioner` keeps fp32 buffers for mean/std subtraction and the first
Linear inside it will throw `expected mat1 and mat2 to have the same dtype`.
The correct pattern is keep weights in fp32, wrap forward in
`torch.autocast(device_type="cuda", dtype=torch.bfloat16)`. See
`scripts/measure_speed.py` and `scripts/extract_features.py`.

### sam3 fork vs upstream (and: the installed sam3 is not used here)
The sam3-radio fork is an **older snapshot** of facebookresearch/sam3 missing
the multiplex modules. All sam3-using scripts in this repo put
`third_party/sam3-radio` at the front of `sys.path` **and** purge any
already-imported `sam3.*` modules from `sys.modules`, so `import sam3`
resolves to the fork.

**The installed `sam3 0.1.0` at `/home/ubuntu/sam3` is not imported by
anything in this pipeline.** `grep -rn '^\s*(import sam3|from sam3)'
scripts/ radiov4/` shows every hit lives in a script that sys-path-shadows
with the fork; the `radiov4/` package itself never imports sam3 (the only
occurrence is the literal string `"sam3"` in the adaptor names list). You
could `pip uninstall sam3` and every script here would keep working. It's
kept around because the conda env is shared with unrelated work on upstream
sam3, not because RADIOv4 needs it.

If a future session is tempted to "simplify" by removing the sys.path dance
and relying on the installed package: don't. The fork has `sam3_radio_utils`
which upstream does not.

### BPE vocab path
`build_sam3_image_model(bpe_path=...)` needs
`Path(sam3.__file__).parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"`, **not**
`repo_root / "assets" / ...`. The fork's README demo has this subtly wrong.

### Input resolution
- Standalone RADIO: `preferred_resolution=[512, 512]`, `min_resolution_step=16`.
- SAM3+RADIO: fixed at **1152×1152**. This is not 1008 (SAM3 native) — the
  `sam3-radio` fork expects 1152 because RADIO uses 16×16 patches vs SAM3's
  14×14 and the neck expects a 72×72 feature grid. `DEFAULT_RADIO_RESOLUTION`
  in `sam3_radio_utils.py` computes `1008 * 16 // 14 = 1152`.

### CachedTrunk and pixel independence
When SAM3's trunk has been replaced by `CachedTrunk` (in
`segment_from_features.py` and `phase5_queries.py`), `Sam3Processor.set_image`
only reads `image.size` — pixel values are passed to `CachedTrunk` which
discards them. This is empirically verified: passing a zero-valued PIL image
of the same `(W, H)` produces **bit-exact identical** masks, boxes, and scores.
`--mask-only` mode in `segment_from_features.py` exploits this to skip the PIL
load entirely. Do not "fix" the script to open the image — it's a deliberate
optimization.

### open_clip_torch
RADIO's HF custom code imports `open_clip` unconditionally at model load.
The PyPI package is **`open_clip_torch`** (import name `open_clip`). Already
installed in the sam3 env; if a future session rebuilds the env, this is one
of the few non-transitive deps that has to be added manually.

### Text-query surprises
SAM3's text encoder has scene-specific priors that aren't intuitive:
- `"ground"` scores low on cobblestone plazas (0.229 top-1 on our Truck data).
- `"cement"` scores ~0 — SAM3 treats "cement" as the powder, not the surface.
- `"concrete"`, `"paved"`, `"paving"`, `"road"` all score >0.4 on the same scene.
When a query returns 0 objects at the 0.3 threshold, check raw scores via the
probe pattern in the pre-turn investigations before assuming a bug.

### SigLIP2-g per-patch features are NOT text-aligned
A 2D feasibility test (now removed; findings preserved in
`docs/design/2d-siglip-similarity-findings.md`) conclusively showed that
cosine similarity between the siglip2-g adaptor's per-patch output and a
SigLIP-text-encoded query **does not discriminate between queries**. The
same top-5% mask came back for `"truck"`, `"tree"`, `"concrete"` on the
same frame; truck-region patches scored **below** background on the
`"truck"` query. Prompt ensembling, z-score whitening, softmax-over-vocab
and raw (unnormalized) dot products all failed. Root cause is the
MaskCLIP/SCLIP problem: SigLIP's contrastive loss aligns *pooled* image
embeddings to text, not per-patch tokens — see
`docs/design/per-patch-text-alignment.md` for what fixing that would take
(SCLIP-style surgery on SigLIP2's vision encoder, or re-distilling a new
dense-text RADIO adaptor).

**Recommended forward path: LangSplat-style per-mask pooled features.**
LangSplat (Qin et al., CVPR 2024) sidesteps the per-patch problem by
using SAM to decompose each view into hierarchical masks and taking the
*pooled* CLIP embedding of each mask crop — pooled CLIP *is*
text-aligned by construction. See
`docs/design/langsplat-adaptation-brainstorm.md` for the adapted pipeline
(SAM-ViT-H + SigLIP2-g on crops, aggregate to 3D points, cosine-sim
queries in milliseconds). If a future session proposes "train a
per-point SigLIP-cosine segmenter" or similar, point them at these docs
and redirect to the LangSplat path or to SAM3 multi-view (Approach B in
`3d-open-vocab-segmentation.md`).

**LangSplat-adapted 3D pipeline — SUCCESS end-to-end.**
`scripts/segment_3d_langsplat.py` lifts the 2D per-mask pooled
features to the COLMAP sparse point cloud via visibility tracks. On
the Truck scene with 26 views (stride 10), queries
`{truck, tree, concrete}` all produce spatially-coherent 3D
segmentations that project back to the correct regions in test views
— e.g. "truck" hits both the foreground cart AND the background white
truck in frame 126 (globally-consistent 3D, not per-view), "tree"
clusters on foliage, "concrete" clusters on the ground plane.
Produces `<query>__heatmap.ply` (full cloud colored by sim),
`<query>__mask.ply` (positives in red), `<query>__proj_<view>.png`
(3-panel projection viz), and `<query>__stats.json`. Per-view Stage-A
features cached under `<out-dir>/views/<stem>.pt`. Re-running with a
new text query is seconds. Stage A wall clock: ~12 s × views on
A100-40GB (SAM-ViT-H dominates). Results + next-steps in
`docs/design/langsplat-adaptation-brainstorm.md` (Results section).
See `docs/design/langsplat-2d-implementation-plan.md` for the 2D
primitive's validation that preceded this.

Pycolmap API gotchas discovered during this work (preserve for future
sessions): `image.cam_from_world()` is a METHOD returning a `Rigid3d`
whose `.matrix()` is also a method → `(3, 4)` ndarray. `Camera.img_from_cam`
takes `(N, 3)` 3D camera-space points and handles distortion internally —
do NOT pre-normalize. `Point2D.x`/`.y` are methods; use `.xy` array.
See the `_project_viz` helper in `scripts/segment_3d_langsplat.py`.

**LangSplat-adapted 2D validation — SUCCESS.**
`scripts/segment_2d_langsplat.py` implements the LangSplat recipe
adapted to SigLIP2-g: SAM-ViT-H AutomaticMaskGenerator → mask bbox
crops with non-mask pixels zeroed → batched SigLIP2 `vision_model.
pooler_output` per mask → per-pixel assignment (smallest containing
mask wins) → SigLIP2 `text_model.pooler_output` for the query →
cosine sim → threshold + connected components. Key trick: the only
features used for text alignment are the POOLED SigLIP2 image
embedding, which is contrastively aligned to text by training.
Per-patch tokens are never dotted against text. Validated on Truck
frames 000126 and 000176 with queries `{truck, tree, concrete}` —
`in_box_mean("truck")` > `out_box_mean("truck")` on both frames,
heatmaps localize queries correctly (cart for "truck", foliage for
"tree", paved ground for "concrete"). Sim range ±0.14 (vs ±0.05 for
failed per-patch approaches). Composites at
`~/virginia/.../Rv4output/08_langsplat_2d/`. This is now the
recommended 3D primitive — see
`docs/design/langsplat-2d-implementation-plan.md` (Results section)
and `docs/design/langsplat-adaptation-brainstorm.md` (Stage B for the
3D lift). SAM-ViT-H checkpoint is cached at
`~/.cache/sam/hfcache/` via `ybelkada/segment-anything` HF mirror
(since dl.fbaipublicfiles.com is blocked here).

**SCLIP empirical check is done — it does not work on SigLIP2.**
`scripts/sclip_check_siglip2.py` implements the MaskCLIP/SCLIP
training-free last-layer Q@Q^T trick directly on
`google/siglip2-giant-opt-patch16-384`. On Truck frames 126 and 176
with queries truck/tree/concrete, the SCLIP-modified per-patch cosine
heatmap has the **wrong sign** just like vanilla SigLIP2 —
truck-region patches still score BELOW background on the `"truck"`
query (in-box mean −0.020 vs out-box −0.011 at SCLIP on frame 126;
composites saved at
`~/virginia/.../Rv4output/07_sclip_check/`). The likely reason is
that SigLIP2 uses attention pooling, not a CLS token; SCLIP's trick
(proxy patch→CLS) has no clean analogue. **Do not propose Path 1 or
Path 2 from `docs/design/per-patch-text-alignment.md` without new
evidence** — both rely on SigLIP2's per-patch features behaving
text-alignably after surgery, and empirically they don't. Kept the
check script as a diagnostic for future "try-this-attention-variant"
experiments.

Note: `radiov4.model.adaptors.apply_adaptor` — the generic
trunk-bypass helper extracted during the failed experiment — was kept.
It's used by `segment_from_features.apply_sam3_adaptor` and will be
used again for the LangSplat adaptation (to read the siglip2-g adaptor's
`.summary` instead of `.features`, which is the pooled/text-aligned output).

## Conventions

- Scripts live in `scripts/`, package code in `radiov4/`, configs in
  `configs/` (hydra tree under `configs/hydra/`).
- Phase scripts default to sampling every 25th frame (251 → 11 frames).
- Outputs named `05_queries/`, `02_sam3_radio/`, etc. — numbered to match the
  phase that produced them.
- Filter noisy warnings with
  `2>&1 | grep -vE "UserWarning|FutureWarning|pkg_resources|new version|double-check|pin a revision|Loading weights"`
  — the RADIO custom-code load and timm deprecation warnings are harmless.

## Reproducing prior runs

- `scripts/bench_extract_segment.py` — timing comparison between the current
  backbone-cache mode and the previous sam3-direct-cache mode. Both modes are
  inlined in the same script; no need to restore old versions.
- `third_party/*` commit hashes are pinned in `scripts/setup_third_party.sh`.

## Do / Don't

- **Do** preserve the `apply_sam3_adaptor` monkey-patch pattern — it's the
  reason segment time skips the expensive ViT forward.
- **Do** add `warnings.filterwarnings("ignore")` at the top of new scripts
  before the RADIO load; otherwise the console fills with `trust_remote_code`
  security notices.
- **Don't** commit anything under `outputs/`, `checkpoints/`, or `third_party/`
  (all gitignored).
- **Don't** use `Image.open(...).convert("RGB")` in a tight loop without
  closing it — phase scripts are mostly fine but long-running batch jobs will
  leak file descriptors on PIL >= 11.
