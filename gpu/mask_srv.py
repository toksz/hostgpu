#!/usr/bin/env python3
"""Mask service: POST / (CLIPSeg text mask), /segment (CLIPSeg + SAM refine), /sam (SAM box).

Hybrid device support:
  CLIPSEG_DEVICE=cpu|cuda   SAM_DEVICE=cpu|cuda   (legacy MASK_DEVICE=cpu|cuda|auto sets both)
  MASK_FALLBACK_DEVICE=cpu  used if a CUDA path fails
  SAM_EMBEDDING_CACHE_SIZE=16, SAM_EMBEDDING_DISK_CACHE=1, SAM_EMBEDDING_CACHE_TTL_HOURS=24,
  SAM_EMBEDDING_CACHE_DIR=~/mask_emb_cache, PORT=8898

SAM caching rule: only IMAGE EMBEDDINGS (+ original_sizes + reshaped_input_sizes) are cached
(RAM LRU + optional disk, CPU tensors). input_boxes are computed per call via SamProcessor,
so a cached embedding is never reused with another call's boxes.
Every response carries "timings" (seconds) and cache source.
"""
import base64
import hashlib
import io
import json
import os
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (
    CLIPSegForImageSegmentation,
    CLIPSegProcessor,
    SamModel,
    SamProcessor,
)


def _dev(name: str, fallback: str = "cpu") -> str:
    name = (name or "cpu").strip().lower()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        print(f"WARN cuda not available -> {fallback}", flush=True)
        return fallback
    return name


_LEGACY = os.getenv("MASK_DEVICE")
CDEV = _dev(os.getenv("CLIPSEG_DEVICE", _LEGACY or "cpu"))
SDEV = _dev(os.getenv("SAM_DEVICE", _LEGACY or "cpu"))
FALLBACK = _dev(os.getenv("MASK_FALLBACK_DEVICE", "cpu"), "cpu")
EMB_CACHE_MAX = int(os.getenv("SAM_EMBEDDING_CACHE_SIZE", "16"))
EMB_DISK = os.getenv("SAM_EMBEDDING_DISK_CACHE", "1").strip().lower() in ("1", "true", "yes", "on")
EMB_TTL_S = float(os.getenv("SAM_EMBEDDING_CACHE_TTL_HOURS", "24")) * 3600.0
EMB_DIR = Path(os.getenv("SAM_EMBEDDING_CACHE_DIR", str(Path.home() / "mask_emb_cache")))
EMB_DISK_MAX_MB = float(os.getenv("SAM_EMBEDDING_DISK_MAX_MB", "512"))
CUDA_RETRY_S = float(os.getenv("SAM_CUDA_RETRY_S", "300"))
SAM_DEVICE_CFG = os.getenv("SAM_DEVICE", _LEGACY or "cpu").strip().lower()
PORT = int(os.getenv("PORT", "8898"))
LOCK = threading.Lock()

print(f"loading clipseg on {CDEV}...", flush=True)
CPROC = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
CMODEL = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").eval().to(CDEV)
print(f"loading sam on {SDEV}...", flush=True)
SMODEL = SamModel.from_pretrained("facebook/sam-vit-base").eval().to(SDEV)
SPROC = SamProcessor.from_pretrained("facebook/sam-vit-base")
EMB_CACHE: "OrderedDict[str, dict]" = OrderedDict()
if EMB_DISK:
    EMB_DIR.mkdir(parents=True, exist_ok=True)
CUDA_RETRY_AT = [time.time() + CUDA_RETRY_S]   # early retry allowed after startup
print("ready", CDEV, SDEV, "disk_cache" if EMB_DISK else "ram_cache_only", flush=True)


def img_from(req):
    return Image.open(io.BytesIO(base64.b64decode(req["image_b64"]))).convert("RGB")


def _emb_key(img: Image.Image) -> str:
    h = hashlib.sha1()
    h.update(str(img.size).encode())
    h.update(img.tobytes())
    return h.hexdigest()


def _purge_disk():
    """Remove expired entries and enforce the disk cache size limit (oldest first)."""
    if not EMB_DISK or not EMB_DIR.is_dir():
        return
    now = time.time()
    files = []
    for f in EMB_DIR.glob("*.pt"):
        try:
            st = f.stat()
            if now - st.st_mtime > EMB_TTL_S:
                f.unlink(missing_ok=True)
                continue
            files.append((st.st_mtime, st.st_size, f))
        except OSError as err:
            print(f"WARN purge stat {f.name}: {err}", flush=True)
    total = sum(sz for _, sz, _ in files)
    limit = EMB_DISK_MAX_MB * 1024 * 1024
    for mtime, sz, f in sorted(files):
        if total <= limit:
            break
        try:
            f.unlink()
            total -= sz
        except OSError as err:
            print(f"WARN purge unlink {f.name}: {err}", flush=True)


def _load_emb_from_ram(key):
    if key in EMB_CACHE:
        EMB_CACHE.move_to_end(key)
        return EMB_CACHE[key], "ram"
    return None, None


def _load_emb_from_disk(key):
    if not EMB_DISK:
        return None
    f = EMB_DIR / (key + ".pt")
    try:
        if not f.is_file():
            return None
        if time.time() - f.stat().st_mtime > EMB_TTL_S:
            f.unlink(missing_ok=True)
            return None
        d = torch.load(f, map_location="cpu", weights_only=True)
        return {"embeddings": d["embeddings"], "original_sizes": d["original_sizes"],
                "reshaped_input_sizes": d["reshaped_input_sizes"]}
    except Exception as err:  # corrupt/old cache entry: ignore but log
        print(f"WARN disk emb cache {key[:8]} failed: {err}", flush=True)
        return None


def _store_emb(key, emb: dict):
    cpu = {"embeddings": emb["embeddings"].detach().to("cpu"),
           "original_sizes": emb["original_sizes"], "reshaped_input_sizes": emb["reshaped_input_sizes"]}
    EMB_CACHE[key] = cpu
    EMB_CACHE.move_to_end(key)
    while len(EMB_CACHE) > EMB_CACHE_MAX:
        EMB_CACHE.popitem(last=False)
    if EMB_DISK:
        try:
            tmp = EMB_DIR / (key + ".pt.tmp")
            torch.save(cpu, tmp)
            tmp.replace(EMB_DIR / (key + ".pt"))
            _purge_disk()
        except Exception as err:
            print(f"WARN disk emb cache write failed: {err}", flush=True)


def _promote_ram(key, emb):
    EMB_CACHE[key] = emb
    EMB_CACHE.move_to_end(key)
    while len(EMB_CACHE) > EMB_CACHE_MAX:
        EMB_CACHE.popitem(last=False)


def _maybe_retry_cuda():
    """After a CUDA fallback, try to move SAM back to CUDA when the retry window elapsed."""
    global SDEV
    if SDEV == "cuda" or SAM_DEVICE_CFG not in ("cuda", "auto") or FALLBACK == "cuda":
        return
    if not torch.cuda.is_available() or time.time() < CUDA_RETRY_AT[0]:
        return
    try:
        SMODEL.to("cuda")
        SDEV = "cuda"
        EMB_CACHE.clear()
        print("INFO sam retry: back on cuda", flush=True)
    except Exception as err:
        CUDA_RETRY_AT[0] = time.time() + CUDA_RETRY_S
        print(f"WARN sam retry failed: {err}", flush=True)


def _sam_fallback(err: Exception):
    global SDEV
    print(f"WARN sam cuda failed ({err}); falling back to {FALLBACK} for {CUDA_RETRY_S}s", flush=True)
    SDEV = FALLBACK
    CUDA_RETRY_AT[0] = time.time() + CUDA_RETRY_S
    try:
        SMODEL.to(SDEV)
    except Exception as err2:
        print(f"ERROR sam fallback failed: {err2}", flush=True)
    EMB_CACHE.clear()


def _sync():
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass


def refine(img, box):
    t = {}
    _maybe_retry_cuda()
    key = _emb_key(img)
    emb, src = _load_emb_from_ram(key)
    if emb is None:
        emb = _load_emb_from_disk(key)
        if emb is not None:
            src = "disk"
            _promote_ram(key, emb)     # disk hit -> RAM LRU, avoids repeated disk reads
        else:
            src = "miss"
    if emb is None:
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                base_in = SPROC(images=img, return_tensors="pt")
                pv = base_in["pixel_values"].to(SDEV)
                _sync()
                out = SMODEL.get_image_embeddings(pv)
                _sync()
            emb = {"embeddings": out, "original_sizes": base_in["original_sizes"],
                   "reshaped_input_sizes": base_in["reshaped_input_sizes"]}
        except Exception as err:
            if SDEV != "cpu":
                _sam_fallback(err)
                with torch.no_grad():
                    base_in = SPROC(images=img, return_tensors="pt")
                    out = SMODEL.get_image_embeddings(base_in["pixel_values"].to(SDEV))
                emb = {"embeddings": out, "original_sizes": base_in["original_sizes"],
                       "reshaped_input_sizes": base_in["reshaped_input_sizes"]}
                src = "miss-fallback"
            else:
                raise
        t["sam_embed_s"] = round(time.perf_counter() - t0, 3)
        _store_emb(key, emb)
    t["emb_cache"] = src

    t0 = time.perf_counter()
    din = SPROC(images=img, input_boxes=[[box]], return_tensors="pt")
    try:
        with torch.no_grad():
            m = SMODEL(image_embeddings=emb["embeddings"].to(SDEV),
                       input_boxes=din["input_boxes"].to(SDEV), multimask_output=False)
    except Exception as err:
        if SDEV != "cpu":
            _sam_fallback(err)
            with torch.no_grad():
                m = SMODEL(image_embeddings=emb["embeddings"].to(SDEV),
                           input_boxes=din["input_boxes"].to(SDEV), multimask_output=False)
        else:
            raise
    masks = SPROC.image_processor.post_process_masks(
        m.pred_masks.cpu(), emb["original_sizes"], emb["reshaped_input_sizes"], binarize=False)[0]
    logits = masks[0, 0].numpy()
    prob = 1 / (1 + np.exp(-logits))
    msk = (prob > 0.5).astype("uint8") * 255
    t["sam_decode_s"] = round(time.perf_counter() - t0, 3)
    return Image.fromarray(msk), t


def coarse(img, texts):
    t0 = time.perf_counter()
    inputs = CPROC(text=texts, images=[img] * len(texts), padding=True, return_tensors="pt")
    inputs = {k: (v.to(CDEV) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = CMODEL(**inputs)
    p = torch.sigmoid(out.logits.cpu()).max(dim=0).values.unsqueeze(0).unsqueeze(0)
    p = torch.nn.functional.interpolate(p, size=(img.height, img.width), mode="bilinear", align_corners=False)[0, 0].numpy()
    return Image.fromarray((np.clip(p, 0, 1) * 255).astype("uint8")), round(time.perf_counter() - t0, 3)


@torch.inference_mode()
def segment(img, req, path):
    t0 = time.perf_counter()
    timings = {}
    if path == "/sam":
        m, t = refine(img, [float(v) for v in req["box"]])
        timings.update(t)
        timings["total_s"] = round(time.perf_counter() - t0, 3)
        return m, timings
    texts = [t for t in req.get("texts", []) if t.strip()][:4] or ["object"]
    rough, t_clip = coarse(img, texts)
    timings["clipseg_s"] = t_clip
    if path == "/segment":
        box = rough.point(lambda v: 255 if v >= 90 else 0).getbbox()
        if box:
            m, t = refine(img, list(box))
            timings.update(t)
        else:
            m = Image.new("L", img.size)
    else:
        m = rough
    timings["total_s"] = round(time.perf_counter() - t0, 3)
    timings["device"] = {"clipseg": CDEV, "sam": SDEV}
    return m, timings


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n))
            with LOCK:
                mask, timings = segment(img_from(req), req, self.path)
            buf = io.BytesIO()
            mask.save(buf, format="PNG")
            out_json = json.dumps({
                "mask_b64": base64.b64encode(buf.getvalue()).decode(),
                "refined": self.path in ("/segment", "/sam"),
                "texts": req.get("texts", []),
                "timings": timings,
            }).encode()
        except (ValueError, KeyError, OSError):
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out_json)))
        self.end_headers()
        self.wfile.write(out_json)

    def log_message(self, *a):
        pass


print(f"listening 127.0.0.1:{PORT}", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
