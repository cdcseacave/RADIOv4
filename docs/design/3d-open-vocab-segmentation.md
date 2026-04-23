# 3D open-vocabulary instance segmentation from per-point RADIO features

> **Status update.** The 2D feasibility test of Approach A
> (`2d-siglip-similarity-feasibility.md`) was executed and failed. See
> `2d-siglip-similarity-findings.md` for data; summary: SigLIP2-g's
> per-patch features are not contrastively aligned to text, so cosine
> similarity between per-point siglip2-g embeddings and a SigLIP text
> embedding does not discriminate between queries in any spatial pattern
> — the same pixels are selected regardless of prompt. **Approach A is
> ruled out.** SCLIP-style surgery on SigLIP2 was also empirically tested
> and didn't rescue it (`per-patch-text-alignment.md` § empirical check).
>
> **Current recommendation: LangSplat-adapted Approach D** —
> SAM-ViT-H defines mask crops per view, pooled SigLIP2 image embedding
> per mask (text-aligned by construction, unlike per-patch). 2D version
> validated in `langsplat-2d-implementation-plan.md` (Results section);
> `scripts/segment_2d_langsplat.py` produces correct heatmaps for
> `truck/tree/concrete` on the Truck scene. 3D lift via
> `langsplat-adaptation-brainstorm.md` Stage B.
>
> Approach B (multi-view SAM3 + mask fusion) remains a viable alternative
> when per-query performance matters more than per-scene caching.
> Approach A below is kept for historical context.

## Context

The 2D pipeline is working: `extract_radio_features.py` caches RADIO
backbone tokens for one image, then `segment_from_features.py` applies the
sam3 adaptor online and runs SAM3's decoder with a text query to produce 2D
instance masks.

The 3D target: input is a dense point cloud where every point already has
a 1152-dim RADIO backbone vector attached. For a text query like `"truck"`,
output a set of 3D instance point sets. **The lifting (2D image RADIO
features → per-point RADIO vectors) is being built separately by the user
and is out of scope for this plan.** This document assumes the per-point
feature tensor exists.

**The fundamental obstacle.** SAM3's decoder is 2D: it expects a
`(1, 1024, 72, 72)` feature map on a regular grid and emits masks in image
coordinates. Point clouds are irregular. There is no "SAM3 for point
clouds" we can drop in. So any 3D pipeline either (a) avoids SAM3's
decoder and uses a different semantic-to-instance path, or (b) re-projects
back to 2D views, runs SAM3, and lifts the resulting masks.

## Assumed inputs

When this plan executes, we expect the user's lifting pipeline to have
produced these artifacts for each scene:

- **`scene.ply`** — N points with xyz (+ optional normals, RGB).
- **`scene.radio-backbone.npy`** — `(N, 1152)` fp16 array, row-aligned to
  the PLY vertex order. Each row is the per-point RADIO backbone feature
  (pre-adaptor, analogous to the `backbone_tokens` we already cache in 2D
  via `extract_radio_features.py`).
- **(Optional) camera poses** — only required for approach B below. If
  present, COLMAP-style `cameras.txt` + `images.txt` or equivalent.

## Two viable segmentation approaches

### Approach A — Text-similarity + 3D clustering  (RULED OUT by the 2D test)

Pure 3D, training-free, **no camera poses needed**. Works for any point
cloud + features input.

```
1. Load RADIO with adaptors=['siglip2-g']
   (reuses build_radio from radiov4.model.adaptors).
2. Per-point forward through siglip2-g adaptor:
     tokens = (1, N, 1152)                        # per-point features as a "token sequence"
     feats_out = radio.adaptors['siglip2-g'].feat_mlp(tokens)
     point_emb = L2_normalize(feats_out)          # (N, 1536)
3. Text-encode the query using the siglip2-g adaptor's text branch:
     query_emb = radio.adaptors['siglip2-g'].encode_text(["truck"])[0]   # (1536,)
4. Semantic score per point:
     sim = point_emb @ query_emb                  # (N,) cosine sim in [-1, 1]
5. Threshold:
     semantic_mask = sim > tau                    # tau ~0.2 starting, tune per scene
6. Instance clustering on the semantic subset:
     - Build k-NN graph over xyz of the positive points
       (k=16, radius cap based on scene extent).
     - Connected components → instance ids.
     - Drop components smaller than min_points (denoise).
7. Output: colored PLY where positive points get rainbow-per-instance colors,
   negative points stay gray. Optional .npy of (instance_id, score) per input point.
```

Pros: no training, no projection, runs in 3D, leverages an adaptor we
already have, cheap enough to iterate queries at interactive speed once
`point_emb` is cached. Universal — works whether the scene has cameras or not.

Cons: no learned instance reasoning — instance separation is geometric
clustering, not SAM3's mask decoder. Known SigLIP text-prior quirks carry
over (from 2D benchmarks: `"ground"` underperforms vs `"concrete"` on the
same scene; pick queries empirically).

### Approach B — Multi-view SAM3 re-projection + 3D mask fusion  (RECOMMENDED)

Only runnable if camera poses are available for the scene. Reuses the full
2D SAM3+RADIO pipeline unchanged. Blueprint from **OpenMask3D** (NeurIPS
2023) and **SAI3D** (CVPR 2024).

```
1. Pick K representative views (K~12 to start; all if cheap enough).
2. For each view v:
     a. Project 3D points to v's image plane using camera pose.
        Build a z-buffer and record (pixel → 3D point id) per pixel that has any projection.
     b. Splat per-point RADIO features onto a (72, 72, 1152) grid aligned to SAM3's expected token layout:
          - The 3D point IDs covering each 16x16 pixel patch supply their mean RADIO feature.
          - Empty patches get the global mean feature (or zeros; SAM3 is robust to empty regions per our --mask-only verification).
     c. Reshape (72, 72, 1152) → (1, 5184 + summary_stub, 1152) to match the backbone_tokens layout our existing cache uses.
     d. Run the existing scripts/segment_from_features.py flow
        (apply_sam3_adaptor + CachedTrunk + SAM3 text prompt) → 2D instance masks for view v.
3. Back-project each 2D mask to 3D:
     - For each pixel inside the mask, map through the z-buffer → set of 3D point ids.
     - mask_to_3d[v, m] = set of 3D points that view v's mask m covers.
4. Aggregate into 3D instances (SAI3D-style graph fusion):
     - Each (view, mask) is a node. Edge weight = Jaccard(mask_to_3d[v1, m1], mask_to_3d[v2, m2]).
     - Threshold edges, take connected components → 3D instances.
     - Each 3D point → the component whose masks cover it most often.
5. Output: PLY colored by 3D instance id + an .npy of (instance_id, confidence) per point.
```

Pros: SAM3's learned instance prior applies. Cross-view consistency is a
byproduct. Reuses `segment_from_features.apply_sam3_adaptor` and
`CachedTrunk` verbatim.

Cons: K SAM3 forward passes; mask-aggregation graph is non-trivial (but
well-documented — SAI3D's algorithm is ~200 lines). Requires camera poses.
Feature-to-patch splatting is an approximation; it's what introduces the
most noise vs the lifting stage's approximation.

### Why we're skipping a third approach (trained 3D decoder)

A fully 3D decoder analog to SAM3's (point-transformer + text cross-attention
+ mask head, à la **Mask3D**, **Open3DIS**) would be best-in-class but needs
months of research, 3D instance-labelled training data, and is an entirely
separate project. Out of scope.

## Recommended path (post-2D-test)

Go straight to **Approach B**. Approach A was ruled out by the 2D
feasibility test — SigLIP2-g per-patch features do not carry
text-discriminative information at the per-patch/per-point level (see
`2d-siglip-similarity-findings.md`).

For B to work at the 3D stage, the critical new piece is:

1. **Feature splatting** — project per-point RADIO features onto a regular
   image grid aligned to SAM3+RADIO's expected `(72, 72, 1152)` neck
   input. Use the COLMAP camera for each view. Handle occlusion via
   z-buffering; fill empty patches with the global mean.
2. **SAM3 forward per view** — reuse `segment_from_features.py`'s flow
   unchanged, feeding the splatted feature grid as the "backbone tokens"
   cache.
3. **3D instance fusion** — SAI3D-style graph of (view, mask) nodes with
   Jaccard edges over the 3D point sets each mask covers, then connected
   components. Implementation is ~200 lines per the SAI3D paper.

## Critical files to reuse (already in the repo)

- **`radiov4/model/adaptors.py::build_radio`** — loader with optional
  adaptors. `build_radio(adaptors=['siglip2-g'])` for approach A;
  `build_radio(adaptors=['sam3'])` for approach B.
- **`scripts/segment_from_features.py::apply_sam3_adaptor`** — the
  monkey-patch trunk-bypass pattern. The same trick lets us feed arbitrary
  cached tokens through *any* adaptor MLP, not just sam3. Approach A reuses
  the pattern with `siglip2-g`; approach B reuses it verbatim.
- **`scripts/segment_from_features.py::CachedTrunk`** — drop-in for SAM3's
  ViT trunk. Approach B uses this unchanged.
- **`scripts/segment_from_features.py::accumulate_masks_indexed`** — indexed
  mask accumulation; useful for per-view mask bookkeeping in approach B.
- **`scripts/phase5_queries.py`** — "amortize model loads across many
  items" orchestration pattern. Approach B borrows its structure (load
  models once, loop views × queries).
- **`radiov4/viz.py::feature_map_to_rgb`** — PCA RGB; useful for coloring
  the per-point embedding space as a sanity check before any query.

## New files to create

Execution order:

1. **`scripts/segment_3d_from_features.py`** — approach A end-to-end.
   Inputs: `--points path/to/scene.ply`, `--features path/to/scene.radio-backbone.npy`,
   `--query "truck"`, `--threshold 0.2`, `--out out_dir/`.
   Outputs: colored `instance.ply` + `labels.npy`.

2. **`scripts/segment_3d_multiview_sam3.py`** — approach B. Takes everything
   A takes, plus `--cameras path/to/sparse/0/` (COLMAP directory) and
   `--views 12` (subsample count). Outputs same format as A.

3. **`radiov4/pointcloud/`** (optional, create only if the scripts get long):
   - `io.py` — PLY read/write + .npy alignment helpers.
   - `clustering.py` — k-NN graph + connected components + DBSCAN fallback.
   - `projection.py` — COLMAP camera math, z-buffered splatting (approach B only).

## Dependencies to add

- `open3d` (PLY IO, k-NN, DBSCAN, visualization hook) — not in sam3 env currently.
- `pycolmap` (only if approach B is attempted; COLMAP reader) — ditto.

Both install cleanly via pip without touching torch/timm.

## Verification

Smoke sequence (once the user's lifting pipeline produces its first .npy):

1. **Unit-level**: load the features, run one siglip2-g forward on 100
   points, print shape and norm range. Ensure values look plausible
   (should be small, post-L2-norm).
2. **Text query sanity** on a single query: run approach A with
   `--query truck` on the Truck scene. Visualize in Open3D; expect one
   large positive cluster matching the physical truck, gray everywhere
   else. If the whole cloud lights up, threshold is too low; if nothing
   lights up, threshold is too high or the adaptor path is wrong.
3. **Cross-check against 2D**: pick a camera view from the COLMAP set.
   Render the 3D positive points' projection to that view's image plane.
   Compare overlap with the 2D mask produced by
   `scripts/segment_from_features.py --query truck` on the same view's
   backbone cache. Target IoU ≥ 0.6 for the truck in the view.
4. **Multi-query benchmark**: repeat on `tree`, `concrete` — the queries we
   already characterized in 2D via `phase5_queries.py`. Expect the 3D
   results to mirror the 2D findings (concrete works, "ground" fails, tree
   lights up foliage).
5. **Scale**: run on full 1.6M-point `dense.ply` once a subsample validates.
   Wallclock budget: a few minutes on A100 for approach A (dominated by
   the single siglip2-g adaptor sweep); tens of minutes for B with K=12
   views.
6. **Once A works**: implement B. Compare instance counts and coverage.
   Expected: B produces tighter, fewer instances than A's geometric
   clustering at the same semantic threshold, because SAM3's mask decoder
   groups by learned object-ness, not Euclidean distance.

## Research references

- **OpenMask3D** — Takmaz et al., NeurIPS 2023. [arXiv:2306.13631](https://arxiv.org/abs/2306.13631). 2D SAM masks → lift → per-mask CLIP embedding → text ranks masks. Blueprint for approach B.
- **SAI3D** — Yin et al., CVPR 2024. [arXiv:2312.11557](https://arxiv.org/abs/2312.11557). Graph-based multi-view 2D→3D mask fusion. Concrete algorithm for B step 4.
- **OpenScene** — Peng et al., CVPR 2023. [arXiv:2211.15654](https://arxiv.org/abs/2211.15654). Per-point 2D→3D feature distillation + text cosine. Blueprint for approach A (sans the distillation — we already have per-point features).
- **Open3DIS** — Nguyen et al., CVPR 2024. [arXiv:2312.10671](https://arxiv.org/abs/2312.10671). Open-vocab 3D instance seg with 2D-3D fusion; similar spirit to B.
- **Mask3D** — Schult et al., 2023. [arXiv:2210.03105](https://arxiv.org/abs/2210.03105). Pure 3D instance transformer; blueprint for the out-of-scope third approach.
