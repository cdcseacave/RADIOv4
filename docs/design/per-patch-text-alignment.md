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

If you want to confirm that SCLIP-style surgery on SigLIP2-g would
actually solve the per-patch problem *before* investing in training a
new adaptor, run this ~100-line experiment:

```python
import torch, torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

m = AutoModel.from_pretrained("google/siglip2-giant-opt-patch16-384").cuda().eval()
proc = AutoProcessor.from_pretrained("google/siglip2-giant-opt-patch16-384")

# SCLIP modification: replace last vision-encoder attention with Q @ Q.T
last = m.vision_model.encoder.layers[-1].self_attn
_orig_forward = last.forward
def sclip_forward(hidden_states, attention_mask=None, output_attentions=False):
    B, N, C = hidden_states.shape
    q = last.q_proj(hidden_states).view(B, N, last.num_heads, -1).transpose(1, 2)
    v = last.v_proj(hidden_states).view(B, N, last.num_heads, -1).transpose(1, 2)
    attn = torch.softmax(q @ q.transpose(-2, -1) / (q.shape[-1] ** 0.5), dim=-1)
    out = (attn @ v).transpose(1, 2).reshape(B, N, -1)
    return last.out_proj(out), (attn if output_attentions else None)
last.forward = sclip_forward

# Run on one Truck frame, compute per-patch cosine sim against "truck" text embedding,
# check that the peak lands on the truck.
```

If the heatmap localizes correctly on the Truck scene, Path 2 is worth
building. If it still doesn't localize, even the modified SigLIP2-g
features are too weak and we stay on Path 4 permanently.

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
