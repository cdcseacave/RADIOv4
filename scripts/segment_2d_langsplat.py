"""2D LangSplat-adapted validation — per-mask pooled SigLIP2 features.

Implements the 2D primitive of `docs/design/langsplat-2d-implementation-plan.md`:

    1. SAM-ViT-H AutomaticMaskGenerator → list of mask dicts per image
    2. For each mask: bbox-crop, zero non-mask pixels, resize to 384×384,
       feed through SigLIP2-g vision_model.pooler_output → text-aligned 1536-dim
    3. Per-pixel assignment: smallest containing mask wins
    4. Encode text query via siglip.text_model.pooler_output
    5. Per-pixel cosine similarity, threshold (absolute or percentile),
       connected components
    6. 4-panel composite: original | SAM rainbow | sim heatmap | instance overlay

Why this avoids the MaskCLIP/SCLIP problem: the only features used for
text alignment are the POOLED SigLIP2 image embedding (`.pooler_output`),
which is contrastively aligned to text by training. Per-patch tokens are
never dotted against text. SAM supplies the spatial decomposition.

Example:

    python scripts/segment_2d_langsplat.py \\
        --image  ~/virginia/datasets/tnt/training/Truck/images/000126.jpg \\
        --query  truck \\
        --out    ~/virginia/datasets/tnt/training/Truck/Rv4output/08_langsplat_2d/000126_truck.png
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
from scipy.ndimage import label as cc_label

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from radiov4.viz import _font  # noqa: E402


def _resolve_sam_checkpoint(path: Path | None) -> Path:
    """Resolve the SAM-ViT-H checkpoint: explicit path, or HF-hub mirror."""
    if path is not None and path.exists():
        return path
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(
        repo_id="ybelkada/segment-anything",
        filename="checkpoints/sam_vit_h_4b8939.pth",
        cache_dir=str(Path.home() / ".cache" / "sam" / "hfcache"),
    )
    return Path(p)


def run_sam(image_rgb_uint8: np.ndarray, sam_checkpoint: Path, device: str,
            points_per_side: int = 32) -> list[dict]:
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    sam = sam_model_registry["vit_h"](checkpoint=str(sam_checkpoint))
    sam.to(device=device)
    gen = SamAutomaticMaskGenerator(
        sam,
        points_per_side=points_per_side,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        min_mask_region_area=256,
    )
    masks = gen.generate(image_rgb_uint8)
    # Sort by area descending — so drawing order puts big masks first, small on top
    masks.sort(key=lambda d: d["area"], reverse=True)
    return masks


def build_crops(
    image_rgb_uint8: np.ndarray,
    masks: list[dict],
    siglip_size: int = 384,
    bbox_pad_frac: float = 0.20,
    zero_outside_mask: bool = True,
) -> torch.Tensor:
    """Return (N, 3, siglip_size, siglip_size) uint8 stack of preprocessed crops."""
    H, W, _ = image_rgb_uint8.shape
    crops = np.empty((len(masks), siglip_size, siglip_size, 3), dtype=np.uint8)
    for i, m in enumerate(masks):
        x, y, w, h = m["bbox"]
        pad_x = int(w * bbox_pad_frac) + 4
        pad_y = int(h * bbox_pad_frac) + 4
        x0 = max(0, x - pad_x); y0 = max(0, y - pad_y)
        x1 = min(W, x + w + pad_x); y1 = min(H, y + h + pad_y)
        patch = image_rgb_uint8[y0:y1, x0:x1].copy()
        if zero_outside_mask:
            seg = m["segmentation"][y0:y1, x0:x1]
            patch[~seg] = 0
        pil = Image.fromarray(patch).resize((siglip_size, siglip_size), Image.BICUBIC)
        crops[i] = np.asarray(pil)
    return crops


def encode_crops_siglip(model, processor, crops_uint8: np.ndarray, device: str) -> torch.Tensor:
    """Batched SigLIP2 vision forward — returns (N, 1536) L2-normalized."""
    # processor normalizes + scales, expects list of PIL or ndarrays
    # We feed numpy arrays in [0, 255] uint8 — processor handles the rest.
    inputs = processor(images=list(crops_uint8), return_tensors="pt").to(device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model.vision_model(inputs["pixel_values"])
    emb = out.pooler_output.float()                    # (N, 1536)
    return F.normalize(emb, dim=-1)


def encode_text_siglip(model, processor, queries: list[str], device: str) -> torch.Tensor:
    inputs = processor(
        text=queries, padding="max_length", max_length=64, return_tensors="pt",
    ).to(device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model.text_model(**inputs)
    return F.normalize(out.pooler_output.float(), dim=-1)


def per_pixel_mask_id(masks: list[dict], image_hw: tuple[int, int]) -> np.ndarray:
    """Assign each pixel to the SMALLEST containing mask (LangSplat-style
    "subpart"-level proxy). Returns int32 array, -1 where uncovered."""
    H, W = image_hw
    # Initialize to "no mask" and to +inf area
    ids = np.full((H, W), -1, dtype=np.int32)
    best_area = np.full((H, W), np.iinfo(np.int64).max, dtype=np.int64)
    for i, m in enumerate(masks):
        seg = m["segmentation"]
        a = int(m["area"])
        beat = seg & (best_area > a)
        ids[beat] = i
        best_area[beat] = a
    return ids


def per_pixel_sim(mask_emb: torch.Tensor, query_emb: torch.Tensor,
                  mask_id_map: np.ndarray) -> np.ndarray:
    """For each pixel, cosine-sim between its mask's embedding and the query.
    Uncovered pixels get the global mean sim so thresholding still behaves."""
    sims_per_mask = (mask_emb @ query_emb).cpu().numpy()           # (N,)
    H, W = mask_id_map.shape
    ids = mask_id_map.copy()
    out = np.empty((H, W), dtype=np.float32)
    covered = ids >= 0
    out[covered] = sims_per_mask[ids[covered]]
    if (~covered).any():
        out[~covered] = float(sims_per_mask.mean())
    return out


def threshold_and_label(sim_full: np.ndarray, threshold: float,
                        min_pixels: int) -> tuple[np.ndarray, int]:
    binary = sim_full > threshold
    labels, n = cc_label(binary, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return np.zeros_like(labels, dtype=np.uint16), 0
    out = np.zeros_like(labels, dtype=np.uint16)
    kept = 0
    for i in range(1, n + 1):
        m = labels == i
        if int(m.sum()) < min_pixels:
            continue
        kept += 1
        out[m] = kept
    return out, kept


def heatmap_rgb(sim: np.ndarray) -> np.ndarray:
    v = np.clip((sim - sim.min()) / (sim.max() - sim.min() + 1e-9), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def rainbow_masks(masks: list[dict], image_hw: tuple[int, int]) -> np.ndarray:
    """Render each mask in a distinct color for visualization."""
    H, W = image_hw
    out = np.zeros((H, W, 3), dtype=np.uint8)
    rng = np.random.default_rng(0)
    for i, m in enumerate(masks):
        color = rng.integers(40, 255, size=3, dtype=np.uint8)
        seg = m["segmentation"]
        out[seg] = color
    return out


def alpha_blend(base: np.ndarray, over: np.ndarray, alpha: float) -> np.ndarray:
    return (base.astype(np.float32) * (1 - alpha)
            + over.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)


_COLORS = [
    (255, 80, 80), (80, 200, 120), (100, 140, 255), (255, 210, 90),
    (200, 90, 220), (90, 220, 220), (255, 140, 60), (150, 255, 80),
    (255, 80, 180), (80, 120, 255), (210, 180, 140), (180, 255, 180),
]


def instance_overlay(base: np.ndarray, labels: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    H, W = labels.shape
    over = np.zeros((H, W, 3), dtype=np.uint8)
    n = int(labels.max())
    for i in range(1, n + 1):
        over[labels == i] = _COLORS[(i - 1) % len(_COLORS)]
    mask3 = (labels > 0)[:, :, None]
    blended = alpha_blend(base, over, alpha)
    return np.where(mask3, blended, base).astype(np.uint8)


def compose_4panel(orig, sam_rgb, sim_rgb, inst_rgb, title_lines,
                   tile=448, pad=6, header=34) -> Image.Image:
    W = 4 * tile + 5 * pad
    H = tile + header + 2 * pad
    canvas = Image.new("RGB", (W, H), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    font = _font(13)
    for i, (arr, title) in enumerate(zip([orig, sam_rgb, sim_rgb, inst_rgb], title_lines)):
        x = pad + i * (tile + pad)
        im = Image.fromarray(arr) if isinstance(arr, np.ndarray) else arr
        fit = im.resize((tile, tile), Image.BICUBIC)
        canvas.paste(fit, (x, header + pad))
        draw.text((x + 4, 4), title, fill=(240, 240, 240), font=font)
    return canvas


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--query", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sam-checkpoint", type=Path, default=None)
    p.add_argument("--siglip-repo", default="google/siglip2-giant-opt-patch16-384")
    p.add_argument("--points-per-side", type=int, default=32)
    p.add_argument("--threshold", type=float, default=None,
                   help="Absolute cosine cutoff. If unset, use --percentile.")
    p.add_argument("--percentile", type=float, default=90.0,
                   help="Percentile cutoff over sim values (0-100). Default 90 = top 10%%.")
    p.add_argument("--min-pixels", type=int, default=1000)
    p.add_argument("--truck-box", type=int, nargs=4, default=None,
                   metavar=("Y0", "Y1", "X0", "X1"),
                   help="Optional bounding box for in-vs-out mean stats.")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    pil = Image.open(args.image).convert("RGB")
    img = np.asarray(pil)
    H, W, _ = img.shape
    print(f"[langsplat] image {args.image.name}  {W}x{H}  q={args.query!r}")

    # --- SAM -------------------------------------------------------------
    sam_ckpt = _resolve_sam_checkpoint(args.sam_checkpoint)
    print(f"[langsplat] SAM-ViT-H from {sam_ckpt.name}")
    masks = run_sam(img, sam_ckpt, args.device, points_per_side=args.points_per_side)
    print(f"[langsplat] SAM produced {len(masks)} masks "
          f"(area range {min(m['area'] for m in masks)} – {max(m['area'] for m in masks)})")

    # --- SigLIP2 ---------------------------------------------------------
    from transformers import AutoModel, AutoProcessor
    print(f"[langsplat] loading {args.siglip_repo}")
    proc = AutoProcessor.from_pretrained(args.siglip_repo)
    model = AutoModel.from_pretrained(args.siglip_repo).to(args.device).eval()

    crops = build_crops(img, masks)
    mask_emb = encode_crops_siglip(model, proc, crops, args.device)      # (N, 1536)
    query_emb = encode_text_siglip(model, proc, [args.query], args.device)[0]  # (1536,)
    print(f"[langsplat] mask_emb={tuple(mask_emb.shape)} query_emb={tuple(query_emb.shape)}")

    # --- per-pixel sim ---------------------------------------------------
    mask_id_map = per_pixel_mask_id(masks, (H, W))
    sim_full = per_pixel_sim(mask_emb, query_emb, mask_id_map)
    uncovered_frac = float((mask_id_map < 0).mean())
    print(f"[langsplat] sim range [{sim_full.min():+.4f}, {sim_full.max():+.4f}] "
          f"mean={sim_full.mean():+.4f}  uncovered={uncovered_frac:.1%}")

    # Threshold
    if args.threshold is not None:
        tau = float(args.threshold)
        tau_src = f"abs={tau:.3f}"
    else:
        tau = float(np.quantile(sim_full, args.percentile / 100.0))
        tau_src = f"p{args.percentile:g}={tau:+.3f}"

    # Optional stats vs a reference truck box
    if args.truck_box is not None:
        y0, y1, x0, x1 = args.truck_box
        y0 = max(0, min(H, y0)); y1 = max(0, min(H, y1))
        x0 = max(0, min(W, x0)); x1 = max(0, min(W, x1))
        in_box = sim_full[y0:y1, x0:x1]
        mask_out = np.ones_like(sim_full, dtype=bool); mask_out[y0:y1, x0:x1] = False
        out_box = sim_full[mask_out]
        print(f"[langsplat] in-box mean={in_box.mean():+.4f}  "
              f"out-box mean={out_box.mean():+.4f}  "
              f"in>out? {in_box.mean() > out_box.mean()}")

    labels, n_inst = threshold_and_label(sim_full, tau, args.min_pixels)

    # --- composite -------------------------------------------------------
    sam_rgb = rainbow_masks(masks, (H, W))
    sam_blend = alpha_blend(img, sam_rgb, 0.55)
    sim_rgb = alpha_blend(img, heatmap_rgb(sim_full), 0.55)
    inst_rgb = instance_overlay(img, labels, alpha=0.55)

    titles = [
        f"{args.image.name}  {W}x{H}  q={args.query!r}",
        f"SAM masks  N={len(masks)}",
        f"per-mask sim · τ={tau_src}  [{sim_full.min():+.3f}, {sim_full.max():+.3f}]",
        f"instances  {n_inst} object(s)",
    ]
    canvas = compose_4panel(pil, sam_blend, sim_rgb, inst_rgb, titles)
    canvas.save(args.out)
    print(f"[langsplat] -> {args.out}  cc={n_inst}")


if __name__ == "__main__":
    main()
