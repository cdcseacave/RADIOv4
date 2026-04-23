# 2D feasibility test — results

The plan in `2d-siglip-similarity-feasibility.md` was executed on two
cached Truck frames (`000126`, `000176`). **Approach A fails the
decision criteria.** This document records what we observed, why it
fails, and what it means for the 3D plan.

## What we ran

`scripts/segment_2d_siglip_similarity.py` on frames 126 and 176 with
queries `truck`, `tree`, `concrete`, `ground` at both an absolute
threshold (τ=0.2) and a percentile threshold (p95 = top 5% of pixels).
Output composites and raw masks are in
`~/virginia/datasets/tnt/training/Truck/Rv4output/06_siglip_2d/`.

## Key numbers (frame 126)

| query | sim range | sim mean | p95 | truck-box mean-z | background mean-z |
|---|---|---|---|---|---|
| truck | [−0.053, +0.041] | −0.001 | +0.023 | **−0.499** | +0.100 |
| tree | [−0.040, +0.060] | +0.009 | +0.040 | −0.488 | +0.085 |
| concrete | [−0.028, +0.066] | +0.012 | +0.037 | −0.195 | −0.111 |
| ground | [−0.047, +0.037] | −0.007 | +0.020 | — | — |

(The truck-box was approximated as y ∈ [30, 50], x ∈ [10, 55] on the 72×72
feature grid — visually the cart's rough extent.)

**The truck region scored BELOW average on the "truck" query, not above.**
After per-query z-score whitening the effect flips neither: truck-region
mean-z is −0.499 while background is +0.100 — i.e. truck patches look
*less* like "truck" than random patches do.

## What the composites look like

At p95 thresholding, the `truck`, `tree`, and `concrete` masks on frame
126 **all highlight essentially the same spatial regions** — the paved
ground plus scattered small blobs near image borders. The text query
has no meaningful effect on which patches are selected.

## Additional rescues tried (all failed)

1. **Prompt ensembling** — averaging embeddings for
   `["truck", "a truck", "a photo of a truck", "picture of a truck",
   "wooden cart", "blue truck"]`. Slightly raised the mean similarity
   (−0.001 → +0.013) but did not shift the spatial distribution onto the
   truck region.
2. **Per-query z-score whitening** — removes the base-rate bias across
   queries. Still puts truck-region below average for "truck".
3. **Softmax over a vocabulary** `[truck, tree, concrete, sky,
   background]` with logit scaling ×100. "Truck" wins argmax on 2964 of
   5184 patches, but only 463/2964 (16%) are in the truck box — no better
   than random, and the softmax probability for truck is spatially diffuse.
4. **Raw dot product** (unnormalized image embedding × normalized text) —
   truck-box mean **+0.16** vs background mean **+0.38**. Background is
   still higher. The signal is not just weak; it's **inverted** in this
   direction too.

## Why Approach A fails

SigLIP2-g is trained with contrastive loss between **pooled** image
embeddings (via attention pooling) and **pooled** text embeddings. The
per-patch image features that RADIO's siglip2-g adaptor predicts live in
the same ambient 1536-dim space but are *not themselves* contrastively
aligned to text. The pooled vector is the one that sits in the
text-aligned subspace; individual patch tokens carry spatial structure
that the pooler *then* mixes into alignment.

This is a known failure mode documented in the literature:

- **MaskCLIP** (Zhou et al., ECCV 2022) — shows raw CLIP patch tokens
  give arbitrary per-pixel segmentations. Their fix: modify the final
  self-attention to use q=k (identity-like) instead of softmax, which
  preserves per-patch text alignment at the cost of destroying spatial
  mixing.
- **SCLIP** (Wang et al., ECCV 2024) — same finding with a different
  attention re-parameterization.
- **DenseCLIP / CLIPSurgery** — similar conclusions.

All three papers effectively rebuild the vision encoder. We can't do
this cleanly without either (a) modifying SigLIP2's source code (not
available in our pipeline) or (b) re-training/distilling a new dense-text
head. Both are out of scope for a 2D feasibility test.

## Decision

Approach A (training-free SigLIP cosine-similarity segmentation of
per-point features) is **ruled out** for the 3D plan.

The 3D plan should now assume **Approach B** (multi-view SAM3 +
back-projected mask fusion) as the primary path — the 2D analogue of
which is already working (`segment_from_features.py`). SAM3's decoder
succeeds at per-pixel text-prompt segmentation because its training
objective places text alignment at the *mask-decoder cross-attention*
level, not at a pooled contrastive level. That's what's absent from
SigLIP.

## What survived from the 2D test

- `radiov4/model/adaptors.py::apply_adaptor` — the generic trunk-bypass
  pattern, refactored out of `segment_from_features.apply_sam3_adaptor`.
  Reusable for any adaptor (siglip2-g, dino_v3_7b, sam3). Phase 6.A in
  the 3D plan would have used it for SigLIP; Phase 6.B will use it for
  SAM3.
- The finding that **per-query argmax has a strong base-rate bias** is
  itself useful when planning 3D querying: any 3D method that relies on
  relative per-point scoring (softmax over a vocabulary, per-query
  z-scoring) will inherit the same problem. Design around this.

## Files produced

The experimental script (`scripts/segment_2d_siglip_similarity.py`)
and its output composites
(`~/virginia/datasets/tnt/training/Truck/Rv4output/06_siglip_2d/`) were
**removed** as part of the post-experiment cleanup — the experiment ran
once, produced the evidence summarized above, and nothing downstream
still depends on it. What was kept:

- `radiov4.model.adaptors.apply_adaptor` — the generic trunk-bypass
  helper that was extracted during the experiment. Now used by
  `segment_from_features.apply_sam3_adaptor` and intended for reuse by
  the planned LangSplat adaptation.
- `docs/design/2d-siglip-similarity-feasibility.md` — the plan.
- `docs/design/per-patch-text-alignment.md` — the deeper explanation of
  *why* pooled-vs-patch misalignment exists and what would fix it.
- `docs/design/3d-open-vocab-segmentation.md` — updated to mark
  Approach A as ruled out and promote Approach B to the primary path.
- `docs/design/langsplat-adaptation-brainstorm.md` — the recommended
  forward path (LangSplat-style per-mask pooled features instead of
  per-patch).

Reproducing the experiment later, if needed, is ~150 lines of code
given the apply_adaptor helper is still available.
