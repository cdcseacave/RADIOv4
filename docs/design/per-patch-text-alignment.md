# Fixing the MaskCLIP / SCLIP problem for per-patch text alignment

## TL;DR

SigLIP/CLIP per-patch features aren't directly useful for
text-similarity segmentation because the training loss only aligns the
*pooled* image embedding to text — individual patches are never
supervised against text. The standard fixes (MaskCLIP, SCLIP,
DenseCLIP, etc.) rebuild the vision encoder's last layer(s) in ways we
can't do directly against RADIO's distilled features. Four paths exist;
the only zero-training one for our pipeline is to swap in SAM3 via
multi-view lifting (already the Approach B of the 3D plan).

## Two explanations of the same problem

### Plain-English version (beginner)

Imagine training an orchestra to play famous pieces. A music critic sits
in the audience and, after each performance, writes a label: "That was
Mozart." The orchestra learns by getting feedback on each *whole
performance*.

After months of this training, the orchestra is excellent at matching
its full sound to labels — play a piece and the critic will know it's
Mozart. **But here's the catch.** If you now pull one violinist aside
and ask her *"Are you Mozart?"*, she doesn't know how to answer. During
all her training, she was part of a group sound. No one ever told her
*"violinist, your notes individually should match 'Mozart'."* Only the
full orchestra's sound was ever graded.

That's exactly what happens with SigLIP and the patches of an image:

| Orchestra analogy | Inside SigLIP |
|---|---|
| Individual musicians | Individual patch tokens (72 × 72 = 5184 of them) |
| Conductor gathering all musicians into one sound | The attention-pooling layer that turns patches into one image vector |
| The unified performance | The pooled image embedding |
| Critic's label ("Mozart") | The text caption, via the contrastive loss |
| Training feedback on the whole performance | Text only sees the pooled vector, never individual patches |

When we ask "does this *patch* look like 'truck'?", it's the same as
asking a violinist "do *you* play Mozart?" The patches have never been
graded individually against text.

**What fixes look like in the orchestra analogy**:
- **MaskCLIP**: Have each musician play *solo* for the last minute. No
  group sound. Each musician has to individually match a label. Works,
  but you lose the ensemble texture.
- **SCLIP**: Let musicians confer only within their section (strings
  with strings, winds with winds). Preserves local ensemble structure
  while blocking global mixing.
- **Train with individual reviews**: Expensive. Now the critic has to
  grade each musician separately, meaning you need individual
  labels — the equivalent of pixel-level segmentation data.
- **Hire a different orchestra**: Switch to a musical group that was
  trained from the start with individual critic reviews (e.g. OpenSeg,
  LSeg).
- **Use a commentator (SAM3)**: Don't change the orchestra at all; add
  a live commentator who was trained to listen to a whole performance
  and point out which musicians are playing Mozart-like parts. That's
  what SAM3's mask decoder does — it has its own training that re-adds
  text-to-patch alignment on top of frozen image features.

### Technical version

In a CLIP/SigLIP-style model, the vision encoder produces per-patch
tokens, which are then collapsed to a single vector via an
attention-pooling head. The contrastive loss is:

```
loss = contrastive( pool(patch_tokens), text_encoder(caption) )
```

Gradient flow during training touches each patch through the pooling
layer's weights only — the patch's *individual* direction in
embedding space is never directly optimized against any text.
After training, the per-patch tokens live in the same ambient
d-dimensional space as the pooled vector, but they are **not**
contrastively aligned. Per-patch cosine similarity against a text
embedding has no optimization target and is empirically close to
random (our 2D feasibility test:
`docs/design/2d-siglip-similarity-findings.md`).

The standard fixes all modify the forward pass of the vision encoder's
final block(s):

- **MaskCLIP** (Zhou et al., ECCV 2022). In the last self-attention
  layer, replace `softmax(Q Kᵀ/√d) · V` with just the value projection
  (or, equivalently, identity-valued attention: each patch attends
  only to itself). The patch tokens then emerge as "what each patch
  would have individually contributed to the pool". Training-free.
- **SCLIP** (Wang et al., ECCV 2024). Same mechanism, softer:
  substitute `Q Qᵀ` for `Q Kᵀ` so attention weights are built from
  query self-similarity. Patches mix only with semantically similar
  neighbors. Training-free, usually outperforms MaskCLIP on dense
  tasks.
- **DenseCLIP / CLIPSurgery / ClearCLIP** — variants that tweak which
  layer to modify, whether to drop the final FFN, whether to rescale
  attention.
- **LSeg / OpenSeg / CLIPSeg / RegionCLIP / MaskCLIP+** — the
  *training-based* alternatives. Keep the vision encoder frozen and
  learn a small dense head against explicit pixel/region labels.

Why naive MaskCLIP/SCLIP can't drop into our pipeline: we don't run
SigLIP2-g at inference. We distilled its post-final-attention patch
tokens into RADIO's ViT trunk via the siglip2-g adaptor. The
SCLIP-style fixes target the self-attention inside the vision encoder,
which, in our case, is not SigLIP2's — it's RADIO's. Applying q=q
attention to RADIO's last block feeds out-of-distribution input to the
adaptor MLP (which was trained against vanilla trunk outputs). The fix
has to happen either (a) live on the SigLIP2 encoder, or (b) by
re-training an adaptor against already-fixed features.

## Why our setup is doubly stuck

1. **We don't run SigLIP2-g.** We ship its distilled patch features via
   RADIO. The conventional "patch the last attention layer" recipes
   assume you control the vision encoder you're running.
2. **Our distillation target is vanilla SigLIP2-g patch features** —
   the problematic, text-unaligned ones. So even a perfect RADIO trunk
   only reproduces those features. The problem is baked into the
   training target.

Fixing (1) means running SigLIP2-g live at inference. Fixing (2) means
changing what we distill against, i.e., training a new adaptor.

## Four paths forward

| Path | Work | Result | Runtime cost |
|---|---|---|---|
| **1. Run SigLIP2-g directly + SCLIP** | ~half a day: load `google/siglip2-giant-opt-patch16-384` via `transformers`, monkey-patch the last `SiglipAttention.forward` to use `Q Qᵀ` instead of `Q Kᵀ`, rerun on each image | Per-patch features become text-discriminative | +1 full SigLIP2-g forward per image (on top of RADIO) |
| **2. Train a new "dense-text" RADIO adaptor** | 1–2 weeks: generate SCLIP-modified SigLIP2-g patch features on a large image set → use those as distillation targets for a new adaptor MLP following the blueprint in `third_party/RADIO/radio/siglip2_adaptor.py` | Text-discriminative, drop-in replacement for the current `siglip2-g` adaptor, reuses all cached backbone .pt files | Free at inference — one MLP forward per image |
| **3. Replace the teacher entirely** | 1–2 days: stand up OpenSeg / LSeg / CLIPSeg; extract dense features ahead of the existing `CachedTrunk` pattern | Works end-to-end without touching RADIO | Different model's cost per image; loses the RADIO-is-the-backbone story |
| **4. Accept the limitation; use SAM3 via multi-view lifting** | 0: `segment_from_features.py` + `phase5_queries.py` already work | Best instance quality observed on Truck (60 ms/query amortized) | K SAM3 forwards per 3D scene (K = number of views aggregated) |

## Recommendation

For the 3D segmentation goal stated in the parent plan: **Path 4**.
SAM3's mask decoder was trained end-to-end with text→mask
cross-attention — that's the precise training signal that per-patch
CLIP/SigLIP is missing. The 2D pipeline already works (phase 5
composites, `segment_from_features.py`) and the 3D extension is
documented in `3d-open-vocab-segmentation.md` (Approach B). Per-scene
compute is the only cost; no training, no encoder surgery.

Path 2 is the only other option that keeps the cached-backbone story
intact. Worth the training investment only if we need interactive text
queries at tens of ms each (not per scene). Defer until the use case
demands it.

## Cheapest empirical check before committing to Path 2

Implemented and run — see `scripts/sclip_check_siglip2.py`. Loads
`google/siglip2-giant-opt-patch16-384` in eager attention, monkey-patches
the last `SiglipAttention.forward` to use `Q @ Qᵀ`, and compares vanilla
vs SCLIP per-patch cosine heatmaps on the same image + text query.

### Result — SCLIP does **not** rescue SigLIP2-g per-patch alignment

Tested on Truck frames 000126 and 000176 with queries
`{truck, tree, concrete}`. Numeric evidence for the "truck" query (mean
cosine similarity in an approximate truck-bounding-box vs outside it):

| frame | mode | sim range | in-box mean | out-box mean | in > out? |
|---|---|---|---|---|---|
| 000126 | vanilla SigLIP2 | [−0.055, +0.055] | −0.008 | +0.000 | **no** |
| 000126 | + SCLIP last-layer | [−0.061, +0.037] | −0.020 | −0.011 | **no** |
| 000176 | vanilla SigLIP2 | [−0.048, +0.068] | −0.003 | +0.001 | **no** |
| 000176 | + SCLIP last-layer | [−0.061, +0.047] | −0.015 | −0.011 | **no** |

Visual: the cart region is cool-colored (low similarity) and foliage is
warm-colored (high similarity) on the `"truck"` query, in both vanilla
and SCLIP. SCLIP does produce slightly smoother/more-coherent heatmap
patterns — the spatial structure is visibly different — but the sign is
still wrong. `tree` and `concrete` queries are also spatially diffuse
and don't peak where they should.

Composites saved at
`~/virginia/datasets/tnt/training/Truck/Rv4output/07_sclip_check/`
(kept as reference evidence alongside `*_stats.json` for each frame).

### Why SCLIP likely fails on SigLIP2

SCLIP was designed and tested on OpenCLIP-style ViTs that use a `[CLS]`
token as the image representation. The Q@Qᵀ trick essentially forces
each patch's output to look like what the `[CLS]` token would see — a
per-patch proxy for the global image embedding. SigLIP2 is
architecturally different: its final image representation comes from an
**attention-pooling head** applied on top of the per-patch outputs, not
from a designated CLS token. The SCLIP proxy doesn't have a clean
analogue — replacing one attention block's softmax map doesn't substitute
for the pooling head's learned attention weights.

### Decision update

**Path 2 (re-distilling a RADIO dense-text adaptor against SCLIP-modified
SigLIP2-g features) is no longer recommended.** If the offline SigLIP2 +
SCLIP baseline doesn't localize queries, distillation onto RADIO won't
improve it — distillation targets cannot outperform the teacher. The
same argument rules out **Path 1** (SigLIP2 + SCLIP live).

The viable paths are:

- **Path 3 (teacher swap)** — use a model already trained for
  per-pixel dense text alignment (OpenSeg, LSeg, MaskCLIP+, CLIPSeg).
  Adds a new dependency but avoids the whole per-patch-CLIP problem by
  picking a teacher that solved it during its own training.
- **Path 4 (SAM3 multi-view)** — `segment_from_features.py` already
  works end-to-end in 2D; lift via Approach B from
  `3d-open-vocab-segmentation.md`.
- **LangSplat-style per-mask pooled features** (see
  `langsplat-adaptation-brainstorm.md`) — SAM defines mask crops,
  SigLIP2's image encoder runs on each crop producing *pooled*
  text-aligned embeddings (the trick: we never use per-patch features,
  only per-mask pooled ones). **Current recommendation.**

`scripts/sclip_check_siglip2.py` is kept as a diagnostic template in
case we want to test a different attention recipe (k=k, random-valued
attention, multi-layer SCLIP, etc.) on SigLIP2 or another backbone in
the future.

## Relation to the 2D feasibility test and the 3D plan

- `docs/design/2d-siglip-similarity-feasibility.md` — the plan that
  was executed.
- `docs/design/2d-siglip-similarity-findings.md` — numeric evidence
  that the naive per-patch similarity approach fails.
- `docs/design/3d-open-vocab-segmentation.md` — now marks Approach A
  as "ruled out" and promotes Approach B (multi-view SAM3) as the
  recommended path. The Path 4 recommendation above is just the 3D
  restatement of that decision.
- This document — deeper explanation of *why* and *what the fixes
  would take* if we ever want to revisit a patch-features-only path.
