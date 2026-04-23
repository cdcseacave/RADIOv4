# 2D feasibility test — text-similarity segmentation via siglip2-g

## Context

Before committing to the 3D plan (`3d-open-vocab-segmentation.md`), we
want a cheap 2D test of **Approach A's core idea** — "compute per-position
siglip2-g features, compute cosine similarity against a text query,
threshold, cluster by connected components" — to confirm the approach
actually produces sensible masks before generalizing it to 3D.

The 2D test reuses exactly the same pieces that Approach A will use in 3D:
a cached RADIO backbone tensor, the siglip2-g adaptor applied via
trunk-bypass, the adaptor's text branch to encode a query, cosine
similarity, thresholding, and a geometric grouping step (connected
components on the 2D feature grid here; in 3D it becomes k-NN graph
components on xyz). If it works in 2D on the Truck scene, the 3D version
is mostly a matter of swapping "2D patch grid" for "3D point cloud".

**This is a feasibility test, not a production pipeline.** The scope is
"does the similarity-and-cluster story hold up on real data?" Not
replacing `segment_from_features.py` or `phase5_queries.py`.

## Goal

One image + one text query → a set of 2D instance masks **without** ever
calling SAM3's detector or mask decoder. The full pipeline runs entirely
through the siglip2-g adaptor + cosine similarity + simple morphology.

## Pipeline

```
┌──────────────────────────────────────────────────────────────────────┐
│ 1. Load cached backbone tokens (.pt from extract_radio_features.py)  │
│    in  : path to .pt                                                 │
│    out : cached  shape (1, T, 1152)                                  │
│          input_size_hw = (1152, 1152)                                │
│          image_size_wh recorded in .pt for the overlay canvas        │
├──────────────────────────────────────────────────────────────────────┤
│ 2. Build RADIO with siglip2-g adaptor only                           │
│    in  : --radio-size (so400m|huge)                                  │
│    op  : radio = build_radio(adaptors=['siglip2-g'])                 │
│    out : radio with siglip2-g adaptor loaded                         │
├──────────────────────────────────────────────────────────────────────┤
│ 3. Apply siglip2-g adaptor via trunk bypass                          │
│    in  : cached  (1, T, 1152)                                        │
│    op  : reuse the pattern from                                      │
│             segment_from_features.apply_sam3_adaptor                 │
│          but grab out['siglip2-g'].features instead of out['sam3']   │
│          rearrange (1, T, 1536) → (1, 1536, 72, 72)                  │
│          L2-normalize along the channel dim                          │
│    out : point_emb  shape (1, 1536, 72, 72)  fp32                    │
├──────────────────────────────────────────────────────────────────────┤
│ 4. Encode text query via the adaptor's text branch                   │
│    in  : args.query (e.g. "truck")                                   │
│    op  : query_emb = radio.adaptors['siglip2-g'].encode_text([q])    │
│            (API per NVlabs/RADIO/radio/open_clip_adaptor.py)         │
│          L2-normalize                                                │
│    out : query_emb  shape (1536,)  fp32                              │
├──────────────────────────────────────────────────────────────────────┤
│ 5. Cosine similarity map                                             │
│    in  : point_emb (1, 1536, 72, 72) + query_emb (1536,)             │
│    op  : sim = einsum('1chw,c->1hw', point_emb, query_emb)           │
│    out : sim  shape (1, 72, 72) in [-1, 1]                           │
├──────────────────────────────────────────────────────────────────────┤
│ 6. Upsample similarity to image resolution                           │
│    in  : sim  shape (1, 72, 72)                                      │
│    op  : F.interpolate(sim[None], size=(H, W), mode='bilinear')      │
│    out : sim_full  shape (H, W) aligned to the source image          │
├──────────────────────────────────────────────────────────────────────┤
│ 7. Threshold → semantic mask                                         │
│    in  : sim_full, args.threshold (default 0.2)                      │
│    op  : m = sim_full > threshold                                    │
│    out : m  shape (H, W) bool                                        │
├──────────────────────────────────────────────────────────────────────┤
│ 8. Connected components → instance labels                            │
│    in  : m                                                           │
│    op  : labels = scipy.ndimage.label(m)    # 8-connectivity         │
│          drop components smaller than args.min_pixels                │
│    out : labels  shape (H, W) uint16, 0=bg, i=instance i             │
├──────────────────────────────────────────────────────────────────────┤
│ 9. Render 4-panel composite                                          │
│    panels: original, sim heatmap, thresholded binary, instances      │
│    out : PNG at args.out                                             │
└──────────────────────────────────────────────────────────────────────┘
```

## New files

1. **`scripts/segment_2d_siglip_similarity.py`** — the end-to-end script.
   CLI:
   ```
   python scripts/segment_2d_siglip_similarity.py \
       --features ~/virginia/datasets/tnt/training/Truck/Rv4output/05_extract_segment/000126.radio-backbone.pt \
       --query    truck \
       --threshold 0.2 \
       --min-pixels 400 \
       --out      ~/virginia/datasets/tnt/training/Truck/Rv4output/06_siglip_2d/000126_truck.png
   ```
2. **`radiov4/model/adaptors.py` — small addition**: a generic
   `apply_adaptor(radio, cached_tokens, input_hw, adaptor_name)` that
   factors out the trunk-bypass pattern currently in
   `scripts/segment_from_features.py::apply_sam3_adaptor`. This is a
   ~10-line refactor that makes the pattern reusable for any adaptor
   (siglip2-g, dino_v3_7b, sam3). Keep `apply_sam3_adaptor` as a thin
   wrapper for backcompat of existing phase scripts.

## Files to reuse

- `radiov4.model.adaptors.build_radio(adaptors=['siglip2-g'])`
- `scripts.segment_from_features.apply_sam3_adaptor` — the pattern; will be
  generalized (see new files, #2 above).
- `radiov4.viz._font`, `radiov4.viz.upsample_rgb` — for the composite.
- The existing `.pt` files at
  `~/virginia/datasets/tnt/training/Truck/Rv4output/05_extract_segment/000126.radio-backbone.pt`
  and `…/000176.radio-backbone.pt` — no re-extraction needed for the first run.

## Visualization

One 4-panel PNG per (image, query). Layout (2×2):

```
┌──────────────────┬──────────────────┐
│ original image   │ similarity       │
│ + filename hdr   │ heatmap (jet cmap│
│                  │ overlaid @ 0.5α) │
├──────────────────┼──────────────────┤
│ thresholded mask │ instance overlay │
│ (binary white on │ (distinct color  │
│ black)           │ per CC, on orig) │
│                  │ + object count   │
└──────────────────┴──────────────────┘
```

The similarity heatmap makes threshold tuning visual (is `tau=0.2` the
right cutoff for this scene?). The instance panel shows the clustering
payoff.

## Dependencies to add

- `scipy` — for `scipy.ndimage.label`. Probably already in the sam3 env
  (sam3's `[train]` extras include scipy); check with `python -c
  "import scipy.ndimage"` first, only install if missing.

No other new deps.

## Verification

On the Truck scene, against the 2D ground truth we already know from
`phase5_queries.py`:

1. **`query = "truck"`** — the similarity heatmap should peak inside the
   cart's mask region. After threshold + CC, we expect 1–3 instance
   blobs matching what `phase5_queries.py` found via SAM3 (frame 126: 2;
   frame 176: 9). Exact counts will differ — SAM3 does object-level
   separation we lack here — but coverage should overlap.
2. **`query = "concrete"`** — heatmap should light up the paved plaza
   ground, matching the 3-object result from phase 5.
3. **`query = "ground"`** — from the 2D investigation we know this is a
   weak prompt on this scene (top score 0.229 via SAM3's text encoder).
   Expect similarly weak peaks in the siglip2-g heatmap. If siglip2-g
   performs similarly weakly on "ground" we've reconfirmed the text-prior
   issue is upstream of SAM3 (in the text encoder itself).
4. **`query = "tree"`** — heatmap should cover foliage regions.
5. **Threshold sweep**: save composites for `threshold ∈
   {0.15, 0.2, 0.25, 0.3}` on frame 126 with `query=truck`. Compare: this
   calibrates what threshold value to recommend as default for the 3D
   variant.
6. **IoU vs SAM3**: compute pixel IoU between the thresholded mask from
   this pipeline and SAM3's accumulated mask from
   `phase5_queries.py::mask_overlay` on the same frame/query. Target
   IoU ≥ 0.5 for strong queries (truck, tree, concrete). This number is
   the single most informative datapoint — it tells us how much of SAM3's
   quality comes from the text-image alignment (what we keep) vs the mask
   decoder (what we drop). If IoU ≥ 0.5 across strong queries, Approach
   A is viable in 3D.

## Decision criteria for 3D greenlight

Approach A (3D) is worth implementing **if**:
- 2D IoU vs SAM3 ≥ 0.5 on at least 2 of the 3 strong queries (truck/tree/concrete) on the Truck scene.
- Threshold tuning is stable across frames (one global `tau` works for most frames at a given query).
- Similarity heatmap is spatially coherent (not random noise).

If **any of those fail**, revisit the plan: it may mean the 3D version
needs SAM3's multi-view mask decoder (Approach B) from day one, or that
the text-similarity path needs text-prompt refinement (prompt ensembling,
multiple-synonym averaging, etc.) before it's viable.

## Relation to the 3D plan

This 2D test is the controlled experiment. If it succeeds, the 3D version
in `3d-open-vocab-segmentation.md` becomes a mechanical translation:

| 2D step | 3D equivalent |
|---|---|
| cached backbone tokens (1, T, 1152) | per-point features (N, 1152) |
| siglip2-g adaptor on tokens → (1, 1536, 72, 72) | siglip2-g adaptor on points → (N, 1536) |
| cosine similarity map (72, 72) | per-point cosine score (N,) |
| threshold + CC on 2D grid | threshold + CC on xyz k-NN graph |
| 4-panel PNG | colored .ply |

The only 3D-specific piece is the k-NN graph construction, which is a
standard Open3D call.
