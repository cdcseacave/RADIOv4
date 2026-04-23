"""3D LangSplat lift — per-point pooled SigLIP from SAM masks across views.

Implements Stage B of `docs/design/langsplat-adaptation-brainstorm.md`,
building on the 2D primitive validated in
`docs/design/langsplat-2d-implementation-plan.md`:

    per-view: SAM-ViT-H → mask crops → SigLIP2 pooler_output per mask
    per-point: aggregate mask embeddings across views where the point is seen
    per-query: cosine sim per point → threshold → colored PLY

Visibility source: COLMAP sparse reconstruction (tracks). Every 3D point
in `points3D.bin` has a list of `(image_id, point2D_idx)` elements; each
gives the exact 2D keypoint pixel in that image. We look up the
smallest-containing-mask at that pixel in our cached mask_id_map and
read the corresponding SigLIP embedding. No re-projection math needed for
this version.

Caching: per-view artifacts (mask_id_map + mask_embs) live under
`<out-dir>/views/<image_stem>.pt`. Re-running with a new text query
only repeats Stage C (seconds), not SAM+SigLIP.

Example:

    python scripts/segment_3d_langsplat.py \\
        --colmap-dir  ~/virginia/datasets/tnt/training/Truck/sparse/0 \\
        --images-dir  ~/virginia/datasets/tnt/training/Truck/images \\
        --query       truck \\
        --view-stride 10 \\
        --out-dir     ~/virginia/datasets/tnt/training/Truck/Rv4output/09_langsplat_3d
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "scripts"))

from segment_2d_langsplat import (  # noqa: E402
    _resolve_sam_checkpoint,
    build_crops,
    encode_crops_siglip,
    encode_text_siglip,
    per_pixel_mask_id,
    run_sam,
)


# --------------------------------------------------------------------------
# Stage A — per-view cache
# --------------------------------------------------------------------------

def cache_view_features(
    view_names: list[str],
    images_dir: Path,
    cache_dir: Path,
    sam_checkpoint: Path,
    siglip_repo: str,
    device: str,
    points_per_side: int,
) -> None:
    """For each view, run SAM + SigLIP once and cache (mask_id_map, mask_embs)."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Lazy imports so the no-work case (cache already populated) is cheap.
    pending = [n for n in view_names if not (cache_dir / f"{Path(n).stem}.pt").exists()]
    if not pending:
        print(f"[langsplat-3d] stage A: all {len(view_names)} views already cached")
        return

    from transformers import AutoModel, AutoProcessor
    print(f"[langsplat-3d] stage A: {len(pending)} views to process "
          f"(total {len(view_names)}, cached {len(view_names) - len(pending)})")
    t0 = time.perf_counter()
    print(f"[langsplat-3d] loading {siglip_repo}")
    proc = AutoProcessor.from_pretrained(siglip_repo)
    model = AutoModel.from_pretrained(siglip_repo).to(device).eval()
    t_load_siglip = time.perf_counter() - t0
    print(f"[langsplat-3d] SigLIP loaded in {t_load_siglip:.1f}s; SAM loads per-view")

    for i, name in enumerate(pending):
        img_path = images_dir / name
        out_path = cache_dir / f"{Path(name).stem}.pt"
        pil = Image.open(img_path).convert("RGB")
        img = np.asarray(pil)
        H, W, _ = img.shape

        tA = time.perf_counter()
        masks = run_sam(img, sam_checkpoint, device, points_per_side=points_per_side)
        tB = time.perf_counter()
        crops = build_crops(img, masks)
        mask_emb = encode_crops_siglip(model, proc, crops, device)  # (N, 1536) fp32 L2-norm
        tC = time.perf_counter()
        mask_id_map = per_pixel_mask_id(masks, (H, W))              # int32, -1=uncovered
        # Store as int16 (N≤32767) or int32; N can exceed 32767 only rarely — fall back if so.
        dtype = np.int16 if mask_id_map.max() < 32767 else np.int32
        blob = {
            "mask_id_map": torch.from_numpy(mask_id_map.astype(dtype)),
            "mask_embs": mask_emb.half().cpu(),  # (N, 1536) fp16
            "image_size_hw": (H, W),
            "num_masks": int(mask_emb.shape[0]),
        }
        torch.save(blob, out_path)
        tD = time.perf_counter()
        print(f"[stage-A] {i+1}/{len(pending)} {name}  "
              f"SAM {tB-tA:.1f}s  SigLIP {tC-tB:.1f}s  lift+save {tD-tC:.1f}s  "
              f"masks={mask_emb.shape[0]}  -> {out_path.name}")
    del model, proc
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# Stage B — aggregate per 3D point
# --------------------------------------------------------------------------

def aggregate_to_points(
    rec,
    cache_dir: Path,
    view_names_set: set[str],
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (point_ids, xyz, rgb, per_point_emb) for points that got at least
    one valid mask hit across the cached views. Points with zero hits are
    dropped from the output."""
    # Pre-load cached views into memory (keeps bookkeeping simple).
    cache_by_name: dict[str, dict] = {}
    for name in sorted(view_names_set):
        p = cache_dir / f"{Path(name).stem}.pt"
        if p.exists():
            cache_by_name[name] = torch.load(p, map_location="cpu", weights_only=False)
    print(f"[langsplat-3d] stage B: loaded {len(cache_by_name)} cached views, "
          f"aggregating across {rec.num_points3D()} 3D points...")

    # Image-id → name (so we can find cached masks by name).
    id_to_name = {img.image_id: img.name for img in rec.images.values()}

    # Accumulators
    n_pts = rec.num_points3D()
    ids = np.empty(n_pts, dtype=np.int64)
    xyz = np.empty((n_pts, 3), dtype=np.float32)
    rgb = np.empty((n_pts, 3), dtype=np.uint8)
    emb = np.zeros((n_pts, 1536), dtype=np.float32)
    hits = np.zeros(n_pts, dtype=np.int32)

    t0 = time.perf_counter()
    for idx, (pid, pt) in enumerate(rec.points3D.items()):
        ids[idx] = pid
        xyz[idx] = np.asarray(pt.xyz, dtype=np.float32)
        rgb[idx] = np.asarray(pt.color, dtype=np.uint8)

        for el in pt.track.elements:
            name = id_to_name.get(el.image_id)
            if name is None or name not in cache_by_name:
                continue
            blob = cache_by_name[name]
            H, W = blob["image_size_hw"]
            # 2D keypoint pixel in this image. (In this pycolmap version,
            # Point2D.x/.y are methods; the `.xy` array is the safe read.)
            p2d = rec.images[el.image_id].points2D[el.point2D_idx]
            uv = list(p2d.xy)
            iu, iv = int(round(uv[0])), int(round(uv[1]))
            if not (0 <= iu < W and 0 <= iv < H):
                continue
            mid = int(blob["mask_id_map"][iv, iu])
            if mid < 0:
                continue
            emb[idx] += blob["mask_embs"][mid].to(torch.float32).numpy()
            hits[idx] += 1

    tA = time.perf_counter() - t0
    print(f"[stage-B] aggregation done in {tA:.1f}s")
    covered = hits > 0
    print(f"[stage-B] {covered.sum()}/{n_pts} points got ≥1 mask hit "
          f"({covered.mean():.1%})   median hits/point: {int(np.median(hits[covered])) if covered.any() else 0}")

    # Finalize: mean + L2 normalize, then filter to covered
    emb[covered] /= hits[covered, None]
    emb[covered] /= (np.linalg.norm(emb[covered], axis=1, keepdims=True) + 1e-12)
    return ids[covered], xyz[covered], rgb[covered], emb[covered]


# --------------------------------------------------------------------------
# Stage C — text query + colored PLY
# --------------------------------------------------------------------------

def encode_one_query(siglip_repo: str, query: str, device: str) -> np.ndarray:
    from transformers import AutoModel, AutoProcessor
    proc = AutoProcessor.from_pretrained(siglip_repo)
    model = AutoModel.from_pretrained(siglip_repo).to(device).eval()
    emb = encode_text_siglip(model, proc, [query], device)[0].cpu().numpy()
    return emb / (np.linalg.norm(emb) + 1e-12)


def heatmap_colors(sim: np.ndarray, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    if vmin is None:
        vmin = float(sim.min())
    if vmax is None:
        vmax = float(sim.max())
    v = np.clip((sim - vmin) / (vmax - vmin + 1e-9), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def _project_viz(rec, images_dir: Path, view_name: str,
                 xyz: np.ndarray, sim: np.ndarray, pos: np.ndarray,
                 out_dir: Path, query: str) -> Path:
    """Project 3D points to a chosen image and save a 3-panel composite:
       original | sim heatmap dots | positive-only dots. Useful as a poor-man's
       3D viewer — tells us whether the 3D result clusters where the query is
       visually in that view."""
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(_REPO))
    from radiov4.viz import _font
    # Find the image in COLMAP
    target_img = None
    for img in rec.images.values():
        if img.name == view_name:
            target_img = img; break
    if target_img is None:
        raise SystemExit(f"view {view_name!r} not found in COLMAP reconstruction")
    cam = rec.cameras[target_img.camera_id]
    W, H = cam.width, cam.height

    # World → camera (pycolmap API: cam_from_world is a method -> Rigid3d -> .matrix())
    T = target_img.cam_from_world().matrix()              # (3, 4) [R | t]
    R = np.asarray(T[:, :3], dtype=np.float64)
    t = np.asarray(T[:, 3], dtype=np.float64)
    xyz_cam = xyz.astype(np.float64) @ R.T + t             # (N, 3)
    in_front = xyz_cam[:, 2] > 1e-6
    # pycolmap's img_from_cam takes (N, 3) 3D camera-space points and handles
    # OPENCV distortion internally. Zero out back-projected points so the
    # batched call doesn't blow up on Z≤0 entries; we'll mask them via in_front.
    cam_pts = xyz_cam.copy()
    cam_pts[~in_front] = [0.0, 0.0, 1.0]
    uv_pix = np.asarray(cam.img_from_cam(cam_pts))          # (N, 2) in image pixels
    # Filter to visible pixels
    in_frame = (
        in_front
        & (uv_pix[:, 0] >= 0) & (uv_pix[:, 0] < W - 1)
        & (uv_pix[:, 1] >= 0) & (uv_pix[:, 1] < H - 1)
    )
    u = uv_pix[in_frame, 0].astype(np.int32)
    v = uv_pix[in_frame, 1].astype(np.int32)
    s = sim[in_frame]
    p_in = pos[in_frame]
    print(f"[viz] projecting {len(xyz)} pts onto {view_name}: "
          f"{in_front.sum()} in front, {in_frame.sum()} in frame, {p_in.sum()} positive")

    # Load original image
    orig = Image.open(images_dir / view_name).convert("RGB")
    orig_np = np.asarray(orig)

    # Dot size scales with image — 8px radius works on ~2k-wide images
    def splat(base_rgb: np.ndarray, colors: np.ndarray, radius: int = 6) -> np.ndarray:
        out = base_rgb.copy()
        # Draw dots via dilation — simple: write a (2r+1) block around each projected point.
        # Use PIL for simplicity.
        canvas = Image.fromarray(out)
        draw = ImageDraw.Draw(canvas, "RGBA")
        for xi, yi, c in zip(u, v, colors):
            draw.ellipse((xi - radius, yi - radius, xi + radius, yi + radius),
                         fill=(int(c[0]), int(c[1]), int(c[2]), 210))
        return np.asarray(canvas)

    # sim heatmap panel
    heat = heatmap_colors(s, vmin=float(sim.min()), vmax=float(sim.max()))
    heat_panel = splat(orig_np, heat, radius=5)

    # positives-only panel (big red dots)
    pos_colors = np.tile(np.array([255, 40, 40], dtype=np.uint8), (p_in.sum(), 1))
    # use only positive subset
    if p_in.any():
        upos = u[p_in]; vpos = v[p_in]
        pos_canvas = Image.fromarray(orig_np.copy())
        draw = ImageDraw.Draw(pos_canvas, "RGBA")
        for xi, yi in zip(upos, vpos):
            draw.ellipse((xi - 7, yi - 7, xi + 7, yi + 7), fill=(255, 40, 40, 220))
        pos_panel = np.asarray(pos_canvas)
    else:
        pos_panel = orig_np.copy()

    # 3-panel composite
    tile = 600
    pad, header = 6, 30
    panel_W = 3 * tile + 4 * pad
    panel_H = tile + header + 2 * pad
    canvas = Image.new("RGB", (panel_W, panel_H), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    font = _font(13)
    for i, (arr, title) in enumerate([
        (orig_np, f"{view_name}  {W}x{H}  q={query!r}"),
        (heat_panel, f"3D sim projected  [{sim.min():+.3f}, {sim.max():+.3f}]  {in_frame.sum()} pts in frame"),
        (pos_panel, f"3D positives (>τ)  {p_in.sum()} of {in_frame.sum()} in frame"),
    ]):
        pil = Image.fromarray(arr).resize((tile, tile), Image.BICUBIC)
        x = pad + i * (tile + pad)
        canvas.paste(pil, (x, header + pad))
        draw.text((x + 4, 4), title, fill=(240, 240, 240), font=font)

    stem = f"{query.replace(' ', '_')}"
    out_path = out_dir / f"{stem}__proj_{Path(view_name).stem}.png"
    canvas.save(out_path)
    return out_path


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray, extra: dict | None = None) -> None:
    from plyfile import PlyData, PlyElement
    N = xyz.shape[0]
    # Required PLY properties
    verts = np.zeros(N, dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    verts["x"] = xyz[:, 0]; verts["y"] = xyz[:, 1]; verts["z"] = xyz[:, 2]
    verts["red"] = rgb[:, 0]; verts["green"] = rgb[:, 1]; verts["blue"] = rgb[:, 2]
    el = PlyElement.describe(verts, "vertex")
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([el], text=False).write(str(path))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--colmap-dir", required=True, type=Path,
                   help="Directory containing cameras.bin / images.bin / points3D.bin")
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--query", default="truck")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--view-stride", type=int, default=10,
                   help="Use every Nth image from the sorted list")
    p.add_argument("--view-limit", type=int, default=None)
    p.add_argument("--sam-checkpoint", type=Path, default=None)
    p.add_argument("--siglip-repo", default="google/siglip2-giant-opt-patch16-384")
    p.add_argument("--points-per-side", type=int, default=32)
    p.add_argument("--threshold", type=float, default=None,
                   help="Absolute cosine cutoff. If unset, use --percentile.")
    p.add_argument("--percentile", type=float, default=90.0)
    p.add_argument("--viz-view", type=str, default=None,
                   help="If set (e.g. '000126.jpg'), project the 3D sim scores onto "
                        "that view's image and save a 3-panel composite next to the PLYs.")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "views"

    import pycolmap
    print(f"[langsplat-3d] loading COLMAP {args.colmap_dir}")
    rec = pycolmap.Reconstruction(str(args.colmap_dir))
    print(f"[langsplat-3d] cameras={rec.num_cameras()} images={rec.num_images()} "
          f"points3D={rec.num_points3D()}")

    # --- Pick subset of views -----------------------------------------------
    all_names = sorted(img.name for img in rec.images.values())
    view_names = all_names[::args.view_stride]
    if args.view_limit:
        view_names = view_names[:args.view_limit]
    print(f"[langsplat-3d] using {len(view_names)} of {len(all_names)} views "
          f"(stride {args.view_stride})")

    # --- Stage A: cache per-view features -----------------------------------
    sam_ckpt = _resolve_sam_checkpoint(args.sam_checkpoint)
    cache_view_features(
        view_names=view_names,
        images_dir=args.images_dir,
        cache_dir=cache_dir,
        sam_checkpoint=sam_ckpt,
        siglip_repo=args.siglip_repo,
        device=args.device,
        points_per_side=args.points_per_side,
    )

    # --- Stage B: aggregate to 3D points ------------------------------------
    ids, xyz, rgb, per_point_emb = aggregate_to_points(
        rec, cache_dir, set(view_names), args.device,
    )
    N = per_point_emb.shape[0]
    print(f"[langsplat-3d] per-point emb: {per_point_emb.shape} dtype={per_point_emb.dtype}")

    # --- Stage C: text query -> colored PLY --------------------------------
    print(f"[langsplat-3d] encoding query {args.query!r}")
    q = encode_one_query(args.siglip_repo, args.query, args.device)
    sim = per_point_emb @ q                                              # (N,)
    print(f"[langsplat-3d] sim: min={sim.min():+.4f}  max={sim.max():+.4f}  "
          f"mean={sim.mean():+.4f}  std={sim.std():.4f}")
    for pct in (50, 90, 95, 99):
        print(f"    p{pct}: {np.quantile(sim, pct / 100):+.4f}")

    tau = (float(args.threshold) if args.threshold is not None
           else float(np.quantile(sim, args.percentile / 100)))
    pos = sim > tau
    print(f"[langsplat-3d] threshold τ={tau:+.4f}  positives={int(pos.sum())}/{N} "
          f"({pos.mean():.2%})")

    # (a) "heatmap" PLY: every point colored by sim value
    heat_rgb = heatmap_colors(sim)
    stem = f"{args.query.replace(' ', '_')}"
    heat_ply = args.out_dir / f"{stem}__heatmap.ply"
    write_ply(heat_ply, xyz, heat_rgb)
    print(f"[langsplat-3d] wrote {heat_ply}")

    # (b) "mask" PLY: positives in red, rest in the cloud's original RGB dimmed
    mask_rgb = (rgb * 0.35).astype(np.uint8)
    mask_rgb[pos] = np.array([255, 40, 40], dtype=np.uint8)
    mask_ply = args.out_dir / f"{stem}__mask.ply"
    write_ply(mask_ply, xyz, mask_rgb)
    print(f"[langsplat-3d] wrote {mask_ply}")

    # (c) optional projection visualization — render 3D sim onto a 2D image
    if args.viz_view is not None:
        viz_path = _project_viz(
            rec=rec, images_dir=args.images_dir, view_name=args.viz_view,
            xyz=xyz, sim=sim, pos=pos, out_dir=args.out_dir, query=args.query,
        )
        print(f"[langsplat-3d] viz -> {viz_path}")

    # Stats dump (for reproducibility)
    import json
    stats = {
        "query": args.query,
        "n_points_covered": int(N),
        "n_points_total": rec.num_points3D(),
        "n_positives": int(pos.sum()),
        "tau": tau,
        "sim_min": float(sim.min()),
        "sim_max": float(sim.max()),
        "sim_mean": float(sim.mean()),
        "sim_std": float(sim.std()),
        "sim_p50": float(np.quantile(sim, 0.5)),
        "sim_p90": float(np.quantile(sim, 0.9)),
        "sim_p95": float(np.quantile(sim, 0.95)),
        "sim_p99": float(np.quantile(sim, 0.99)),
        "views_used": len(view_names),
    }
    (args.out_dir / f"{stem}__stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[langsplat-3d] stats -> {args.out_dir / f'{stem}__stats.json'}")


if __name__ == "__main__":
    main()
