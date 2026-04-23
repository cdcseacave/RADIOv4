"""Benchmark: current (backbone-cache) vs previous (sam3-direct-cache) modes.

Runs everything in one Python process so there's no interpreter-startup noise.
Each stage is run twice — the first iteration is discarded as warmup (picks
up the lazy JIT/kernel selection path), the second is the reported time.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import torch
from einops import rearrange
from PIL import Image

_REPO = Path(__file__).resolve().parent.parent
_SAM3_RADIO = _REPO / "third_party" / "sam3-radio"
_RADIO = _REPO / "third_party" / "RADIO"
for p in (str(_SAM3_RADIO), str(_RADIO), str(_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)
for _k in list(sys.modules):
    if _k == "sam3" or _k.startswith("sam3."):
        del sys.modules[_k]

import sam3
from sam3 import build_sam3_image_model
from sam3.sam3_radio_utils import create_sam3_radio_processor

from radiov4.model.adaptors import build_radio_with_adaptors
sys.path.insert(0, str(_REPO / "scripts"))
from segment_from_features import apply_sam3_adaptor, CachedTrunk  # noqa: E402

IMG_PATH = Path.home() / "virginia/datasets/tnt/training/Truck/images/000126.jpg"
QUERY = "truck"
RES = 1152
DEVICE = "cuda"


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(label: str, fn):
    _sync(); t0 = time.perf_counter()
    out = fn()
    _sync(); dt = time.perf_counter() - t0
    print(f"  {label:<42s} {dt*1000:8.1f} ms")
    return out, dt


def main() -> None:
    warnings.filterwarnings("ignore")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    pil = Image.open(IMG_PATH).convert("RGB")
    pil_in = pil.resize((RES, RES), Image.BICUBIC)
    from torchvision.transforms.functional import pil_to_tensor
    x_img = pil_to_tensor(pil_in).to(DEVICE, dtype=torch.float32).unsqueeze(0) / 255.0

    # ===== (A) Current mode — extract = backbone only, segment = adaptor+SAM3 =====
    print("\n=== CURRENT MODE: backbone-cache ===")
    print("[model loads]")
    _sync(); t0 = time.perf_counter()
    radio_bb = build_radio_with_adaptors(size="so400m", adaptors=[], device=DEVICE)
    _sync(); load_radio_bb = time.perf_counter() - t0
    print(f"  load RADIO (backbone-only)                {load_radio_bb*1000:8.1f} ms")

    print("[extract — backbone tokens]")
    # warmup then measure
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _ = radio_bb.model.forward_features(radio_bb.input_conditioner(x_img))
    def _run_bb_fwd():
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return radio_bb.model.forward_features(radio_bb.input_conditioner(x_img)).detach()
    y, cur_extract_compute = timed("forward_features (backbone only)", _run_bb_fwd)
    cached_tokens = y.to(torch.float16).contiguous().cpu()
    del radio_bb; torch.cuda.empty_cache()

    print("[segment — adaptor + SAM3 decoder]")
    _sync(); t0 = time.perf_counter()
    radio_ada = build_radio_with_adaptors(size="so400m", adaptors=["sam3"], device=DEVICE)
    _sync(); load_radio_ada = time.perf_counter() - t0
    print(f"  load RADIO (sam3 adaptor)                 {load_radio_ada*1000:8.1f} ms")

    # warmup then measure adaptor
    _ = apply_sam3_adaptor(radio_ada, cached_tokens, (RES, RES), DEVICE)
    feats, cur_adapt_compute = timed("sam3 adaptor (trunk bypassed)", lambda: apply_sam3_adaptor(
        radio_ada, cached_tokens, (RES, RES), DEVICE))
    del radio_ada; torch.cuda.empty_cache()

    bpe = str(Path(sam3.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz")
    _sync(); t0 = time.perf_counter()
    sm = build_sam3_image_model(bpe_path=bpe, checkpoint_path=None, load_from_HF=True,
                                eval_mode=True, device=DEVICE)
    _sync(); load_sam3 = time.perf_counter() - t0
    print(f"  load SAM3                                 {load_sam3*1000:8.1f} ms")

    sm.backbone.vision_backbone.trunk = CachedTrunk(feats).to(DEVICE).eval()
    # warmup SAM3 + processor
    proc = create_sam3_radio_processor(sm, confidence_threshold=0.3, resolution=RES)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        st = proc.set_image(pil)
        _ = proc.set_text_prompt(state=st, prompt=QUERY)
    def _run_sam3():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            st = proc.set_image(pil)
            return proc.set_text_prompt(state=st, prompt=QUERY)
    state, cur_sam3_compute = timed("SAM3 set_image + text_prompt", _run_sam3)
    del sm; torch.cuda.empty_cache()

    cur_extract_total = load_radio_bb + cur_extract_compute
    cur_segment_total = load_radio_ada + cur_adapt_compute + load_sam3 + cur_sam3_compute
    print(f"\n[current/one-image+one-query]")
    print(f"  extract  = load {load_radio_bb*1000:7.1f} + compute {cur_extract_compute*1000:6.1f}  = {cur_extract_total*1000:8.1f} ms")
    print(f"  segment  = load_radio {load_radio_ada*1000:6.1f} + adaptor {cur_adapt_compute*1000:6.1f}"
          f" + load_sam3 {load_sam3*1000:6.1f} + decoder {cur_sam3_compute*1000:6.1f} = {cur_segment_total*1000:8.1f} ms")
    print(f"  TOTAL    = {(cur_extract_total + cur_segment_total)*1000:8.1f} ms")

    # ===== (B) Previous mode — extract = RADIO full forward w/ sam3 adaptor, segment = SAM3 only =====
    print("\n=== PREVIOUS MODE: sam3-direct cache ===")
    print("[model loads]")
    _sync(); t0 = time.perf_counter()
    radio_full = build_radio_with_adaptors(size="so400m", adaptors=["sam3"], device=DEVICE)
    _sync(); load_radio_full = time.perf_counter() - t0
    print(f"  load RADIO (sam3 adaptor, full)           {load_radio_full*1000:8.1f} ms")

    print("[extract — full forward, save sam3 features]")
    # warmup then measure full radio forward
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _ = radio_full(x_img)
    def _run_full():
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = radio_full(x_img)
        feats_ = out["sam3"].features
        if feats_.dim() == 3:
            feats_ = rearrange(feats_, "b (h w) d -> b d h w",
                               h=RES // radio_full.patch_size, w=RES // radio_full.patch_size)
        return feats_
    prev_feats, prev_extract_compute = timed("radio forward(full) + rearrange", _run_full)
    cached_sam3 = prev_feats.to(torch.float16).contiguous().cpu()
    del radio_full; torch.cuda.empty_cache()

    print("[segment — SAM3 decoder only, no RADIO]")
    _sync(); t0 = time.perf_counter()
    sm2 = build_sam3_image_model(bpe_path=bpe, checkpoint_path=None, load_from_HF=True,
                                 eval_mode=True, device=DEVICE)
    _sync(); load_sam3_2 = time.perf_counter() - t0
    print(f"  load SAM3                                 {load_sam3_2*1000:8.1f} ms")

    sm2.backbone.vision_backbone.trunk = CachedTrunk(cached_sam3.to(DEVICE)).to(DEVICE).eval()
    proc2 = create_sam3_radio_processor(sm2, confidence_threshold=0.3, resolution=RES)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        st = proc2.set_image(pil)
        _ = proc2.set_text_prompt(state=st, prompt=QUERY)
    def _run_sam3_b():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            st = proc2.set_image(pil)
            return proc2.set_text_prompt(state=st, prompt=QUERY)
    _, prev_sam3_compute = timed("SAM3 set_image + text_prompt", _run_sam3_b)
    del sm2; torch.cuda.empty_cache()

    prev_extract_total = load_radio_full + prev_extract_compute
    prev_segment_total = load_sam3_2 + prev_sam3_compute
    print(f"\n[previous/one-image+one-query]")
    print(f"  extract  = load {load_radio_full*1000:7.1f} + compute {prev_extract_compute*1000:6.1f} = {prev_extract_total*1000:8.1f} ms")
    print(f"  segment  = load_sam3 {load_sam3_2*1000:6.1f} + decoder {prev_sam3_compute*1000:6.1f}                          = {prev_segment_total*1000:8.1f} ms")
    print(f"  TOTAL    = {(prev_extract_total + prev_segment_total)*1000:8.1f} ms")

    # ===== Summary =====
    print("\n=== SUMMARY — wall time for one image + one query (cold, in-process) ===")
    print(f"  current  extract {cur_extract_total*1000:8.1f} ms   segment {cur_segment_total*1000:8.1f} ms   total {(cur_extract_total+cur_segment_total)*1000:8.1f} ms")
    print(f"  previous extract {prev_extract_total*1000:8.1f} ms   segment {prev_segment_total*1000:8.1f} ms   total {(prev_extract_total+prev_segment_total)*1000:8.1f} ms")
    print("\n=== Per-query cost when the .pt is reused (amortized model loads) ===")
    # For amortized, drop only the second SAM3 decoder call (the first pays for set_image cache etc).
    # For 'current' amortized, the adaptor forward is per-image not per-query, so once features are cached via SAM3's state, additional queries on the SAME image only pay set_text_prompt.
    print(f"  current  per-query (SAM3 decoder only):   {cur_sam3_compute*1000:7.1f} ms")
    print(f"  previous per-query (SAM3 decoder only):   {prev_sam3_compute*1000:7.1f} ms")


if __name__ == "__main__":
    main()
