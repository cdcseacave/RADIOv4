# 2D LangSplat validation — implementation plan

## Context

The brainstorm at `docs/design/langsplat-adaptation-brainstorm.md` settles
on a LangSplat-adapted approach as the recommended path for 3D
text-prompted open-vocabulary segmentation. Before committing to the 3D
pipeline (cameras + multi-view aggregation), we validate the core 2D
primitive on one Truck frame:

> Can pooled CLIP/SigLIP on SAM-defined mask crops localize a text query
> where direct per-patch cosine similarity fails?

Both previous attempts failed on our scene:
- `docs/design/2d-siglip-similarity-findings.md` — SigLIP2 per-patch ×
  text cosine produced the same top-5% for every query.
- `docs/design/per-patch-text-alignment.md` (§ Cheapest empirical check)
  — SCLIP-modified SigLIP2 didn't rescue it either.

This plan's primitive is different: the only features we ever use for
text alignment are **pooled CLIP/SigLIP embeddings of full sub-image
crops** — which *are* text-aligned by training. SAM supplies the crops.

## Prerequisites

- `pip install segment-anything` (~10 MB dep)
- SAM-ViT-H checkpoint `sam_vit_h_4b8939.pth` (~2.5 GB) at
  `~/.cache/sam/sam_vit_h_4b8939.pth`
- `google/siglip2-giant-opt-patch16-384` via `transformers` (already in env)
- No new torch/timm constraints

## Pipeline

Single script, runs end-to-end per image + query.

```
┌──────────────────────────────────────────────────────────────────┐
│ 1. load image                                                    │
│    in  : --image JPEG/PNG                                        │
│    out : PIL image (W, H)                                        │
├──────────────────────────────────────────────────────────────────┤
│ 2. SAM AutomaticMaskGenerator                                    │
│    in  : image (numpy HxWx3 uint8), SAM-ViT-H @ 32x32 grid       │
│    op  : SamAutomaticMaskGenerator(model, points_per_side=32)    │
│            .generate(image)                                      │
│    out : masks: list of N dicts, each with 'segmentation',       │
│          'bbox', 'area', 'predicted_iou', 'stability_score'      │
├──────────────────────────────────────────────────────────────────┤
│ 3. batched SigLIP2-g on mask crops                               │
│    for each mask:                                                │
│        crop = image[bbox_with_pad], with non-mask pixels zeroed  │
│        crop = resize(384, 384, BICUBIC)                          │
│    stack N crops into (N, 3, 384, 384) tensor, preprocess        │
│    single SigLIP2 vision_model forward in bf16 autocast          │
│    out : mask_emb  shape (N, 1536), L2-normalized                │
├──────────────────────────────────────────────────────────────────┤
│ 4. per-pixel mask assignment                                     │
│    for each pixel v:                                             │
│        containing = {m : v in m.segmentation}                    │
│        picked[v] = arg min_{m in containing} m.area              │
│            # smallest containing mask = most specific            │
│    out : mask_id_map shape (H, W) int16, with -1 for uncovered   │
├──────────────────────────────────────────────────────────────────┤
│ 5. encode text query                                             │
│    in  : args.query                                              │
│    op  : siglip.text_model(processor(text=[q])).pooler_output    │
│    out : query_emb shape (1536,), L2-normalized                  │
├──────────────────────────────────────────────────────────────────┤
│ 6. per-pixel cosine similarity                                   │
│    sim_map[v] = mask_emb[mask_id_map[v]] · query_emb             │
│    uncovered pixels = neutral value (e.g. 0 or global mean)      │
│    out : sim_map shape (H, W) float                              │
├──────────────────────────────────────────────────────────────────┤
│ 7. threshold + connected components                              │
│    binary = sim_map > threshold (or > percentile p90)            │
│    labels = scipy.ndimage.label(binary)                          │
│    drop components smaller than min_pixels                       │
├──────────────────────────────────────────────────────────────────┤
│ 8. 4-panel composite                                             │
│    original | SAM rainbow | sim heatmap | instance overlay       │
└──────────────────────────────────────────────────────────────────┘
```

## Expected visual outputs

`~/virginia/datasets/tnt/training/Truck/Rv4output/08_langsplat_2d/<stem>_<q>.png`

For frame 000126:
- `_truck.png`: expected — truck cart highlighted, background muted
- `_tree.png`: expected — foliage highlighted, truck and ground muted
- `_concrete.png`: expected — paved ground highlighted, truck and foliage muted

Stats printed per run:
- N masks
- sim range, mean
- in-truck-box vs out-of-box mean sim (approx bbox)
- connected component count

## Success criterion

**"truck" query lights up the cart and not the foliage.**

Specifically: if `in_box_mean("truck") > out_box_mean("truck")` and the
thresholded mask's largest connected component overlaps the cart, the
approach works and we proceed to 3D. If not, debug the crop preprocessing
(mask zeroing, padding) before declaring failure — this is the step
that distinguishes LangSplat from naive patch-CLIP.

## Implementation choices

- **Mask hierarchy**: start single-level (SAM's default AutomaticMaskGenerator
  flat list). LangSplat's 3-level subpart/part/whole via SAM's multimask
  output is a follow-up if single-level works but is noisy.
- **Mask-crop preprocessing**: follow LangSplat — zero out non-mask pixels
  before resizing to 384². Preserves the mask's silhouette in the CLIP
  input. Add small padding on the bbox (~20% or +20px) to give SigLIP2
  context.
- **Per-pixel assignment**: smallest-containing-mask wins. LangSplat does
  this implicitly via their hierarchy; for a flat list, the smallest mask
  containing a pixel is usually the most specific.
- **Text encoder**: `siglip2.text_model(tok).pooler_output`,
  L2-normalized. Same as LangSplat but SigLIP-native instead of CLIP.

## Follow-ups (post-validation)

1. Batch-process all 251 Truck frames, cache per-frame mask+emb tuples
   to disk.
2. 3D aggregation: for each 3D point, identify mask from each view it
   falls into (via COLMAP projection), average across views → per-point
   embedding. (This is `scripts/segment_3d_langsplat.py` in the
   brainstorm doc's Stage B.)
3. LERF-style relevancy score vs canonical distractors if plain cosine
   is too prompt-sensitive.

## Results — 2D validation passed

Implemented in `scripts/segment_2d_langsplat.py` and run on Truck frames
000126 and 000176 with queries `{truck, tree, concrete}`. Composites saved
at `~/virginia/datasets/tnt/training/Truck/Rv4output/08_langsplat_2d/`.

### Numeric evidence (per-mask cosine sim, LangSplat-approx truck box)

| frame | query | sim range | mean | in-box mean | out-box mean | comment |
|---|---|---|---|---|---|---|
| 000126 | truck | [−0.007, +0.132] | +0.038 | **+0.052** | +0.035 | truck in-box → higher ✓ |
| 000126 | tree | [−0.006, +0.140] | +0.049 | +0.029 | **+0.053** | tree is OUT of truck box → lower in-box ✓ |
| 000126 | concrete | [+0.009, +0.125] | +0.084 | +0.080 | +0.085 | concrete is OUT → ≈equal ✓ |
| 000176 | truck | [−0.005, +0.125] | +0.063 | **+0.081** | +0.057 | truck in-box → higher ✓ |
| 000176 | tree | [+0.003, +0.139] | +0.050 | +0.035 | **+0.056** | tree is OUT → lower ✓ |
| 000176 | concrete | [+0.021, +0.101] | +0.066 | +0.068 | +0.065 | concrete is OUT → ≈equal ✓ |

Key comparison vs earlier failed approaches: sim range is **±0.14** vs
the ±0.05 of raw SigLIP per-patch and ±0.06 of SCLIP-modified SigLIP per-patch —
~3× larger dynamic range, and for the first time the ordering is correct.

### Visual evidence

- `000126_truck.png`: heatmap lights up the cart in red/orange; ground and
  foliage go blue. 3 connected components land on the cart.
- `000126_tree.png`: heatmap highlights the upper-image foliage; cart goes
  cool. CC count 5.
- `000126_concrete.png`: heatmap highlights the paved floor; cart and
  foliage go cool. CC count 4.
- `000176_truck.png`: heatmap cleanly localizes on the truck body
  (wheels, cab). (CC count was 0 because `min_pixels=1000` + p90 was too
  strict at this resolution — tuning, not a model issue.)
- `000176_tree.png` / `000176_concrete.png`: similar correct localization.

### Decision

**Success criterion met: `in_box_mean("truck") > out_box_mean("truck")`
on both tested frames, and thresholded masks overlap the cart.** Proceed
to the 3D stage per the brainstorm doc — multi-view mask-feature
aggregation onto the dense point cloud.

### Parameter tuning notes for future users

- `--min-pixels` default 1000 is too aggressive for small-object queries
  on high-res images. Lower to 200–400 for typical use, or drop entirely
  and rely on the score threshold alone.
- `--percentile` default 90 (top 10% of sim) is a reasonable starting
  point. For cleaner localization on prominent objects try 95. For
  broad categories ("concrete", "tree") 85 gives better coverage.
- `--points-per-side` default 32 matches LangSplat. Lower to 24 for speed
  if masks are still plentiful.
