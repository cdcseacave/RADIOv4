# Adapting LangSplat to our RADIO + point-cloud setup

Reference: Qin et al., *LangSplat: 3D Language Gaussian Splatting*, CVPR
2024. [arXiv:2312.16084](https://arxiv.org/abs/2312.16084).

User note that applies throughout: LangSplat uses 3D Gaussian splats,
but the feature-storage-and-query design is independent of splats vs
points. Everything below treats the representation as interchangeable.

## What LangSplat actually does

Five ideas, in order:

1. **The problem with per-patch CLIP.** LangSplat opens by restating the
   exact limitation we hit in our 2D feasibility test
   (`docs/design/2d-siglip-similarity-findings.md`): CLIP is *image*-aligned,
   not pixel-aligned. Running CLIP on patches or on arbitrary absolute-scale
   crops gives noisy, boundary-less features; prior work (LERF, 3D-OVS)
   papered over this with DINO co-regularization and multi-scale rendering,
   which is slow and still imprecise.

2. **Use SAM to define the crops.** For every input view, they feed SAM a
   regular 32×32 grid of point prompts. SAM's "whole / part / subpart"
   ambiguity output gives three hierarchical masks per prompt — they keep
   all three, yielding three segmentation maps `M^s`, `M^p`, `M^w` per image
   (subpart / part / whole).

3. **Extract CLIP embeddings per MASK, not per patch.** For each mask, they
   crop the image to that mask (non-mask pixels filled with a neutral
   background), feed the crop to the CLIP **image encoder** as a full image,
   and take the pooled CLIP embedding. This is the key trick: the CLIP
   image encoder's pooled output *is* contrastively text-aligned by
   construction. So every pixel ends up with a 3-tuple of text-aligned
   CLIP embeddings (one per hierarchy), where each entry is the pooled
   CLIP feature of the mask that contains that pixel at that level.

4. **Scene-wise language autoencoder (storage trick).** They need to attach
   features to ~2.5 M Gaussians. Storing 512-dim CLIP per Gaussian ×3
   hierarchies = 35× the regular-RGB memory. So they train a scene-specific
   autoencoder that maps 512-dim CLIP embeddings to 3-dim latent codes,
   and store only the 3-dim code per Gaussian. At query time the decoder
   lifts the rendered 3-dim code back to 512-dim for cosine sim with text.
   Scene-specific is key: the whole CLIP space is for arbitrary concepts,
   but one scene only contains a handful of concepts, so the latent can be
   very small.

5. **LERF-style relevancy score, picked per hierarchy.** For a text query
   `q`, compute the LERF relevancy score per pixel/point — a softmax-style
   comparison against a fixed set of "canonical" distractor concepts
   (`object`, `things`, `stuff`, `texture`). Do this three times (one per
   hierarchy). Smooth each map, select the hierarchy whose smoothed-max is
   highest. Threshold for segmentation, or argmax for localization.

## Why this sidesteps our per-patch problem

Our failed 2D test took the SigLIP2-g adaptor's *per-patch* output and
computed cosine sim with a SigLIP text embedding. Pooled-vs-patch
misalignment: per-patch features share the same 1536-dim space as the
pooled image embedding, but only the pooled embedding is contrastively
aligned to text.

LangSplat fundamentally avoids per-patch features. Every feature
anchored to the 3D scene is a **pooled CLIP vector of a full sub-image
crop**. Those vectors *are* text-aligned by training. The hierarchy
comes from SAM's mask decomposition, not from CLIP's internal spatial
structure.

So the fix isn't "make per-patch CLIP work" (MaskCLIP / SCLIP /
dense-head training, all of which we enumerated in
`docs/design/per-patch-text-alignment.md`). The fix is "don't use
per-patch CLIP at all — use mask-crop pooled CLIP and let SAM carry the
spatial information".

## Mapping LangSplat components onto our stack

| LangSplat piece | Our equivalent | Status |
|---|---|---|
| SAM + 32×32 point-prompt grid → 3 hierarchical masks per view | Need a mask generator. Two options: (a) pip install `segment_anything` (SAM-ViT-H) and use its `SamAutomaticMaskGenerator` — exact LangSplat recipe; (b) pip install `sam2` and use `SAM2AutomaticMaskGenerator`. SAM3 in our `third_party/` is text-prompt-oriented; its "everything" mode isn't what we want here. | SAM / SAM2 weights not yet installed |
| CLIP image encoder on mask crops → 512-dim pooled feature | **SigLIP2-g image encoder on mask crops → 1536-dim pooled feature**. Either (a) standalone `google/siglip2-giant-opt-patch16-384` via `transformers` (cleanest — fully decoupled from RADIO); or (b) RADIO + siglip2-g adaptor, grabbing the `.summary` output (1536-dim) which is the adaptor's pooled-level prediction. (b) reuses our build, but (a) is lighter per mask crop. | (a) trivially available; (b) already works via `radiov4.model.adaptors.apply_adaptor(..., return_fmt='NLC')` reading the summary instead of features |
| Scene-wise autoencoder 512→3 dim for storage | Not strictly needed for a point cloud (we don't render features per frame, we just cosine-sim at query time). Only matters if memory is tight. 1.6 M points × 3 hierarchies × 1536 dim × fp16 = ~14 GB. Without hierarchy: ~5 GB. Can skip the autoencoder unless we need the scene on disk/GPU at the same time. | — |
| 3D Gaussian Splatting with 3 extra language channels per Gaussian, rendered via tile-based rasterizer | **Replaced by per-point feature storage**. No rendering needed — we cosine-sim at query time and threshold + cluster in 3D. This is the point-cloud simplification that falls out of the user's note. | — |
| LERF relevancy score + smoothed max over 3 hierarchy levels | Directly applicable. For each point, 3 cosine sims (one per level) + canonical-distractor softmax → pick highest smoothed score. | — |

## Proposed adapted pipeline

For the Truck scene with COLMAP cameras + dense point cloud.

### Stage A — 2D validation first (cheap, decisive)

Before committing to 3D, mirror LangSplat's 2D stage on one image and
confirm text queries localize correctly. This is what our earlier
feasibility test was trying to do, but done the LangSplat way.

```
for each view (start with just frame 000126):
    masks_sw = SamAutomaticMaskGenerator(model=SAM-ViT-H).generate(image)
        # SAM returns a list of masks, each a dict with 'segmentation', 'bbox',
        # 'predicted_iou', 'point_coords', 'stability_score'.
        # The 32x32 grid + 3-level ambiguity gives us the hierarchy.
    for each mask m:
        crop = image restricted to mask.bbox, non-mask pixels set to black (or mean color).
        emb[m] = siglip2.image_encoder(crop).pooler_output   # (1536,)
        L2-normalize emb[m]

for each pixel v:
    level_s/p/w_emb[v] = emb[M^l(v)] for l in {s, p, w}

# At query time:
q = siglip2.text_encoder(["truck"]).pooler_output     # (1536,)
q = L2_normalize(q)
for each pixel:
    sim_l[v] = level_l_emb[v] · q     # cosine sim per level
smooth each sim map, pick max-smoothed-value level → final sim_full[v]
threshold + connected components → 2D instance masks
```

Success criterion: the "truck" query's argmax-hierarchy similarity map
peaks on the physical truck in frame 126, and after thresholding we get
one or more connected components spatially on the cart — the precise
thing our 2D test found was on the paved ground instead. **If stage A
works, stage B is just lifting the same embeddings to 3D points.**

### Stage B — Multi-view lift to the point cloud

Assume per-point RADIO backbone features are already attached to the
dense point cloud (the user's separate work). Add a second per-point
vector: the LangSplat-style per-mask SigLIP embedding, aggregated
across views.

```
for each view v with camera pose C_v:
    masks = stage-A masks for v, per hierarchy (s, p, w)
    for each 3D point p visible in v (Z > 0 after projection, not occluded):
        (u, v) = project(p, C_v)
        m_l = mask at level l containing pixel (u, v)
        accumulate emb[m_l] into point.emb_l[p] with weight w_pv
            (e.g. w_pv = cos(view_ray · point_normal) * (1/dist))

for each 3D point p and each level l:
    point.emb_l[p] = L2_normalize(weighted sum of emb[m_l] across views)
```

Memory: 1.6 M points × 3 hierarchies × 1536-dim fp16 ≈ 14 GB. Fits in
CPU RAM easily; GPU only during query. If we skip hierarchy (only
"whole") it's ~5 GB. If we add the scene-wise autoencoder
(LangSplat-style 1536→3), we drop to ~60 MB for all 3 hierarchies.

### Stage C — Query + cluster

```
q = siglip2.text_encoder([text_query]).pooler_output
q = L2_normalize(q)
for l in {s, p, w}:
    sim_l = point.emb_l @ q                  # (N,) cosine per point
    rel_l = LERF_relevancy(sim_l, canonical_embs)   # softmax against distractors
pick_level[p] = argmax over l of smoothed rel_l[p]   # per-point hierarchy choice
final_score[p] = rel_pick_level[p][p]
semantic_mask = final_score > tau
instance_labels = connected_components(k-NN graph of xyz, semantic_mask)
```

## How this differs from LangSplat (intentionally simpler)

- **No Gaussian splatting.** We have a point cloud; direct per-point
  cosine sim replaces feature rasterization entirely. Large simplification.
- **No autoencoder in the first iteration.** Memory is manageable at
  fp16 for the Truck-scale scene. Add compression later if we scale to
  larger clouds or multiple simultaneous scenes.
- **SigLIP2-g, not CLIP.** We already have SigLIP2-g in the pipeline
  and it's the teacher behind RADIO's siglip2-g adaptor. Sticking with
  it keeps the text encoder consistent across stages.
- **We can reuse our existing RADIO infrastructure** for the
  per-mask-crop encode if we want: `build_radio(adaptors=['siglip2-g'])`
  + one RADIO forward per crop + read `out['siglip2-g'].summary`. But
  standalone SigLIP2-g on crops is lighter (smaller model) and the
  cleanest starting point.

## Key engineering decisions / open questions

1. **Mask generator choice.** SAM-ViT-H (LangSplat's exact recipe) vs SAM2
   vs trying to coax SAM3 into an "everything" mode. Recommendation: SAM
   (original) for strict LangSplat fidelity on stage A; swap to SAM2 if
   we want 2–3× speedup later.

2. **Crop preprocessing.** LangSplat zeros out non-mask pixels in the
   crop. Also important: crop the mask's bounding box, then *resize to
   the vision encoder's native resolution* (224 or 384 for CLIP ViT-L;
   SigLIP2-g-384 is 384×384). Straightforward with a PIL resize.

3. **View sampling.** Stage B naively loops all 251 views. A random 24
   uniformly-sampled views is usually enough for instance-level
   segmentation on Truck (COLMAP density is high). Start with all, cap
   later if compute hurts.

4. **Visibility test.** COLMAP already stores per-point view-indices in
   `dense.ply` for the MVS output. Use them as an approximate visibility
   gate for the "point p visible in view v" check, falling back to a
   z-buffer test if unavailable.

5. **Aggregation weights.** Equal weighting, cosine-view-angle, or
   LangSplat's implicit "every visible view contributes one vote per
   hierarchy". Simplest: equal weight + L2-normalize at the end. Re-try
   with view-angle weighting if first results are fuzzy.

6. **Canonical-distractor set for LERF relevancy.** LangSplat uses
   `{object, things, stuff, texture}`. Keep the same set initially for
   direct comparability.

## Relationship to the other 3D plans

- **Approach A (pure text-similarity on per-patch features)** —
  ruled out by our 2D test. Nothing in LangSplat rescues it; LangSplat
  reinforces that patch-level CLIP is the wrong primitive.
- **Approach B (multi-view SAM3 + mask fusion)** — conceptually close
  but distinct from LangSplat. Approach B runs SAM3 *per query*:
  each text prompt triggers K SAM3 forwards. LangSplat runs SAM *once*
  per view (query-agnostic), caches per-mask features, and at query
  time only does cosine sim + cluster — **3D query is milliseconds**,
  not per-scene minutes. This is the big win of the LangSplat-style
  pipeline vs Approach B: query cost is O(N points × C) dot products,
  not K SAM3 decoder forwards.
- **Approach C (trained 3D decoder)** — still out of scope.
- **New: Approach D = LangSplat-adapted.** This plan. Recommendation:
  validate stage A on one image first (half a day's work: install SAM,
  install SigLIP2-g, run the pipeline on frame 126). If that localizes
  "truck" on the truck, commit to stage B.

## Recommended immediate next step

Implement stage A (2D validation) as a short script
`scripts/segment_2d_langsplat_style.py`:

```
python scripts/segment_2d_langsplat_style.py \
    --image  ~/virginia/datasets/tnt/training/Truck/images/000126.jpg \
    --query  truck \
    --sam-checkpoint  ~/cache/sam/sam_vit_h_4b8939.pth \
    --out    ~/virginia/datasets/tnt/training/Truck/Rv4output/07_langsplat_2d/000126_truck.png
```

4-panel output: original, SAM-mask rainbow, per-level relevancy
heatmap (max over hierarchy), thresholded instance mask. If "truck"
localizes correctly here, ship the 3D version; if not, we've learned
something independent of RADIO / our 2D test (would suggest even pooled
SigLIP on SAM crops doesn't cleanly resolve the scene, which would be
surprising but useful).

## Runtime/memory budget estimate (Truck scene, A100)

- Stage A, one view: ~30 masks × 20 ms SigLIP2-g crop forward = **~1 s per view**. 251 views ≈ 4 min total.
- SAM AutomaticMaskGenerator at 32×32 grid: ~2 s per view = **~8 min total**.
- Stage B: 1.6 M points × 251 views × average-visible-subset ≈ 50–100 M projection tests. Vectorized numpy in a few minutes.
- Per-query stage C: 1.6 M × 1536 dot products = tens of ms on GPU. **Interactive**.
- Storage: ~5 GB on disk for one hierarchy, ~14 GB for three hierarchies, fp16. Acceptable.

## What to build / what to reuse

New files:
- `scripts/segment_2d_langsplat_style.py` — stage A.
- Later: `scripts/extract_mask_features_3d.py` — stage B.
- Later: `scripts/segment_3d_langsplat_style.py` — stage C.

Reused:
- `radiov4.viz` for composites.
- COLMAP reader we'd need anyway (pycolmap or the small helper mentioned in the 3D plan).
- The `apply_adaptor` trunk-bypass pattern — reusable for
  `siglip2-g.summary` if we go via RADIO instead of standalone SigLIP2-g.

New deps:
- `pip install segment-anything` + download SAM-ViT-H checkpoint (2.4 GB).
- (Already have `transformers` for SigLIP2-g.)
- Optionally `pycolmap` for stage B.
