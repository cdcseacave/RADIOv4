"""Cheapest empirical check from docs/design/per-patch-text-alignment.md.

Loads google/siglip2-giant-opt-patch16-384 directly, monkey-patches the
last vision-encoder self-attention with SCLIP's `Q @ Qᵀ` (instead of
`Q @ Kᵀ`), and compares per-patch cosine-similarity heatmaps against a
text query — vanilla SigLIP2 vs SCLIP-modified — on the same image.

If the SCLIP heatmap localizes `"truck"` onto the physical truck while
vanilla does not, Path 2 (re-distilling a RADIO dense-text adaptor
against SCLIP-modified SigLIP2 features) is worth pursuing. If SCLIP
also doesn't localize, Path 4 (SAM3 via multi-view lifting, or the
LangSplat-style per-mask pooled approach) is the only viable direction.

Stages and I/O:

    1. load SigLIP2-g-384 in eager attention mode
    2. clone the model; on the clone, monkey-patch the last self-attn
       to use Q@Q^T (shared weights — no extra memory)
    3. run BOTH models on the image, collect (1, 576, 1536) last_hidden_state
    4. L2-normalize patches; encode text via text_model.pooler_output
    5. cosine sim per patch (reshape to 24x24 grid)
    6. upsample to image resolution, save a composite:
         original | vanilla heatmap | SCLIP heatmap

The SCLIP modification is training-free. Only inference cost.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from radiov4.viz import _font  # noqa: E402


def patch_attention_sclip(attn_module: torch.nn.Module):
    """Replace `attn_module.forward` with SCLIP's Q@Q^T self-similarity attention.
    Leaves q_proj/k_proj/v_proj/out_proj weights untouched — k_proj is simply
    unused at inference time."""
    head_dim = int(attn_module.head_dim)
    num_heads = int(attn_module.num_heads)

    def sclip_forward(hidden_states, attention_mask=None, output_attentions=False, **kwargs):
        B, N, C = hidden_states.shape
        q = attn_module.q_proj(hidden_states)
        v = attn_module.v_proj(hidden_states)
        # Reshape to (B, H, N, D)
        q = q.view(B, N, num_heads, head_dim).transpose(1, 2)
        v = v.view(B, N, num_heads, head_dim).transpose(1, 2)
        # SCLIP: attention from query self-similarity
        attn = torch.softmax(q @ q.transpose(-2, -1) * (head_dim ** -0.5), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = attn_module.out_proj(out)
        return (out, attn if output_attentions else None)

    original_forward = attn_module.forward
    attn_module.forward = sclip_forward
    return original_forward


def run_vision(model, pixel_values: torch.Tensor) -> torch.Tensor:
    """Returns the per-patch feature map, shape (1, H/16, W/16, D)."""
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model.vision_model(pixel_values)
    feats = out.last_hidden_state.float()  # (1, N, D)
    _, N, D = feats.shape
    side = int(N ** 0.5)
    assert side * side == N, f"Non-square patch grid N={N}"
    return feats.view(1, side, side, D)


def encode_queries(model, processor, queries: list[str], device: str) -> torch.Tensor:
    toks = processor(text=queries, padding="max_length", max_length=64, return_tensors="pt").to(device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model.text_model(**toks)
    return out.pooler_output.float()  # (Q, D)


def sim_map(patch_grid: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """patch_grid: (1, H, W, D), query: (D,). Returns (H, W) cosine sim."""
    p = F.normalize(patch_grid[0], dim=-1)  # (H, W, D)
    q = F.normalize(query, dim=-1)           # (D,)
    return (p * q).sum(dim=-1)               # (H, W)


def heatmap_rgb(sim: np.ndarray, vmin=None, vmax=None) -> np.ndarray:
    """Per-run adaptive heatmap (blue→green→red) normalized to that map's range."""
    if vmin is None:
        vmin = sim.min()
    if vmax is None:
        vmax = sim.max()
    v = np.clip((sim - vmin) / (vmax - vmin + 1e-9), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def alpha_blend(base: np.ndarray, over: np.ndarray, alpha: float) -> np.ndarray:
    return (base.astype(np.float32) * (1 - alpha) + over.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)


def compose(panels_and_titles: list[tuple[Image.Image, str]], tile=512, pad=6, header=30) -> Image.Image:
    W = len(panels_and_titles) * tile + (len(panels_and_titles) + 1) * pad
    H = tile + header + 2 * pad
    canvas = Image.new("RGB", (W, H), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    font = _font(14)
    for i, (panel, title) in enumerate(panels_and_titles):
        x = pad + i * (tile + pad)
        fit = panel.resize((tile, tile), Image.BICUBIC)
        canvas.paste(fit, (x, header + pad))
        draw.text((x + 4, 4), title, fill=(240, 240, 240), font=font)
    return canvas


def stats_line(sim: np.ndarray, label: str, truck_box=None) -> dict:
    s = {"label": label,
         "min": float(sim.min()), "max": float(sim.max()),
         "mean": float(sim.mean()), "std": float(sim.std())}
    if truck_box is not None:
        (y0, y1, x0, x1) = truck_box
        in_box = sim[y0:y1, x0:x1]
        mask_out = np.ones_like(sim, dtype=bool); mask_out[y0:y1, x0:x1] = False
        out_box = sim[mask_out]
        s["in_box_mean"] = float(in_box.mean())
        s["out_box_mean"] = float(out_box.mean())
        s["in_gt_out"] = bool(in_box.mean() > out_box.mean())
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--queries", nargs="+", default=["truck", "tree", "concrete"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--repo", default="google/siglip2-giant-opt-patch16-384")
    p.add_argument("--device", default="cuda")
    # Optional truck-box (y0, y1, x0, x1) in original image coordinates, to compute in-box vs background stats.
    p.add_argument("--truck-box", type=int, nargs=4, default=None, metavar=("Y0", "Y1", "X0", "X1"))
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModel, AutoProcessor
    print(f"[sclip] loading {args.repo} (eager attention)")
    proc = AutoProcessor.from_pretrained(args.repo)
    model = AutoModel.from_pretrained(args.repo, attn_implementation="eager").to(args.device).eval()

    # Prepare image + text
    pil = Image.open(args.image).convert("RGB")
    W0, H0 = pil.size
    pv = proc(images=pil, return_tensors="pt").pixel_values.to(args.device)
    print(f"[sclip] image {pil.size} -> pixel_values {tuple(pv.shape)}")

    query_embs = encode_queries(model, proc, list(args.queries), args.device)  # (Q, D)
    print(f"[sclip] queries={args.queries} text_emb shape={tuple(query_embs.shape)}")

    # ---- Pass 1: VANILLA SigLIP2 ----
    print("[sclip] pass 1: vanilla SigLIP2")
    vanilla_grid = run_vision(model, pv)           # (1, h, w, D)

    # ---- Patch attention, Pass 2: SCLIP ----
    print("[sclip] patching last self-attn to Q@Q^T (SCLIP)")
    last_attn = model.vision_model.encoder.layers[-1].self_attn
    restore = patch_attention_sclip(last_attn)
    try:
        sclip_grid = run_vision(model, pv)          # (1, h, w, D)
    finally:
        last_attn.forward = restore  # leave the process clean in case we re-run

    # Optional truck-box mapping: incoming coords are on the original image.
    # The vision model works on 384x384; convert the box to (H_grid, W_grid) space.
    truck_box_orig = None
    truck_box_grid = None
    if args.truck_box is not None:
        y0, y1, x0, x1 = args.truck_box
        y0 = max(0, min(H0, y0)); y1 = max(0, min(H0, y1))
        x0 = max(0, min(W0, x0)); x1 = max(0, min(W0, x1))
        truck_box_orig = (y0, y1, x0, x1)
        hG, wG = vanilla_grid.shape[1:3]
        truck_box_grid = (
            int(round(y0 / H0 * hG)),
            int(round(y1 / H0 * hG)),
            int(round(x0 / W0 * wG)),
            int(round(x1 / W0 * wG)),
        )

    # ---- Per-query: compute sim maps, save composites ----
    base_rgb = np.array(pil)
    target_hw = (H0, W0)
    print("\n=== per-query comparison ===")
    results = []
    for qi, q in enumerate(args.queries):
        qe = query_embs[qi]
        v_sim = sim_map(vanilla_grid, qe).cpu().numpy()
        s_sim = sim_map(sclip_grid,   qe).cpu().numpy()

        v_stats = stats_line(v_sim, "vanilla", truck_box_grid)
        s_stats = stats_line(s_sim, "sclip",   truck_box_grid)
        results.append({"query": q, "vanilla": v_stats, "sclip": s_stats})

        # Upsample and overlay
        def upsample(arr):
            t = torch.from_numpy(arr).float()[None, None]
            up = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
            return up[0, 0].numpy()

        v_up = upsample(v_sim)
        s_up = upsample(s_sim)
        # Use each map's own [min, max] so structure is visible despite small absolute range.
        v_overlay = alpha_blend(base_rgb, heatmap_rgb(v_up), 0.55)
        s_overlay = alpha_blend(base_rgb, heatmap_rgb(s_up), 0.55)

        if truck_box_orig is not None:
            def draw_box(arr):
                img = Image.fromarray(arr.copy())
                d = ImageDraw.Draw(img)
                d.rectangle(
                    [truck_box_orig[2], truck_box_orig[0], truck_box_orig[3], truck_box_orig[1]],
                    outline=(255, 255, 255), width=4,
                )
                return np.array(img)
            v_overlay = draw_box(v_overlay)
            s_overlay = draw_box(s_overlay)

        panels = [
            (pil, f"{args.image.name}  q={q!r}"),
            (Image.fromarray(v_overlay), f"vanilla   sim=[{v_stats['min']:+.3f}, {v_stats['max']:+.3f}]  "
                f"in-box={v_stats.get('in_box_mean', float('nan')):+.3f}  out={v_stats.get('out_box_mean', float('nan')):+.3f}"),
            (Image.fromarray(s_overlay), f"SCLIP     sim=[{s_stats['min']:+.3f}, {s_stats['max']:+.3f}]  "
                f"in-box={s_stats.get('in_box_mean', float('nan')):+.3f}  out={s_stats.get('out_box_mean', float('nan')):+.3f}"),
        ]
        canvas = compose(panels, tile=512)
        out_path = args.out_dir / f"{args.image.stem}_{q.replace(' ', '_')}.png"
        canvas.save(out_path)
        # Short console line
        def tag(st):
            return (f"in={st.get('in_box_mean', float('nan')):+.3f} "
                    f"out={st.get('out_box_mean', float('nan')):+.3f} "
                    f"{'in>out' if st.get('in_gt_out') else 'OUT>IN' if truck_box_grid else ''}").strip()
        print(f"  q={q!r:12s}  vanilla [{v_stats['min']:+.3f}, {v_stats['max']:+.3f}] {tag(v_stats):<28s} | "
              f"sclip [{s_stats['min']:+.3f}, {s_stats['max']:+.3f}] {tag(s_stats):<28s} -> {out_path.name}")

    # Dump numeric results as JSON next to the composites
    import json
    (args.out_dir / f"{args.image.stem}_stats.json").write_text(json.dumps(results, indent=2))
    print(f"\n[sclip] stats -> {args.out_dir / f'{args.image.stem}_stats.json'}")


if __name__ == "__main__":
    main()
