#!/usr/bin/env python3
"""Mask service: POST / (CLIPSeg text mask) plus POST /segment and POST /sam (SAM box-prompted mask).
JSON in, PNG mask out as base64. Defaults to CPU (no GPU slot use).

SAM caching rule: only IMAGE EMBEDDINGS (+ original_sizes + reshaped_input_sizes) are cached.
input_boxes are computed per call via SamProcessor, so a cached embedding is never reused
with another call's boxes.
"""
import base64
import hashlib
import io
import json
import os
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image
from transformers import (
    CLIPSegForImageSegmentation,
    CLIPSegProcessor,
    SamModel,
    SamProcessor,
)

DEV = os.getenv("MASK_DEVICE", "cpu")
if DEV == "auto":
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
LOCK = threading.Lock()
print("loading clipseg...", flush=True)
CPROC = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
CMODEL = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").eval().to(DEV)
print("loading sam...", flush=True)
SMODEL = SamModel.from_pretrained("facebook/sam-vit-base").eval().to(DEV)
SPROC = SamProcessor.from_pretrained("facebook/sam-vit-base")
EMB_CACHE = OrderedDict()
print("ready", flush=True)


def img_from(req):
    return Image.open(io.BytesIO(base64.b64decode(req["image_b64"]))).convert("RGB")


def refine(img, box):
    key = hashlib.sha1(str(img.size).encode() + img.tobytes()).hexdigest()
    if key in EMB_CACHE:
        emb = EMB_CACHE[key]
        EMB_CACHE.move_to_end(key)
    else:
        with torch.no_grad():
            base_in = SPROC(images=img, return_tensors="pt")
            out = SMODEL.get_image_embeddings(base_in["pixel_values"].to(DEV))
        emb = {
            "embeddings": out,
            "original_sizes": base_in["original_sizes"],
            "reshaped_input_sizes": base_in["reshaped_input_sizes"],
        }
        if len(EMB_CACHE) >= 6:
            EMB_CACHE.popitem(last=False)
        EMB_CACHE[key] = emb
    din = SPROC(images=img, input_boxes=[[box]], return_tensors="pt")
    with torch.no_grad():
        m = SMODEL(
            image_embeddings=emb["embeddings"],
            input_boxes=din["input_boxes"].to(DEV),
            multimask_output=False,
        )
    masks = SPROC.image_processor.post_process_masks(
        m.pred_masks.cpu(),
        emb["original_sizes"],
        emb["reshaped_input_sizes"],
        binarize=False,
    )[0]
    logits = masks[0, 0].numpy()
    prob = 1 / (1 + np.exp(-logits))
    msk = (prob > 0.5).astype("uint8") * 255
    return Image.fromarray(msk)


def coarse(img, texts):
    inputs = CPROC(text=texts, images=[img] * len(texts), padding=True, return_tensors="pt")
    with torch.no_grad():
        out = CMODEL(**inputs.to(DEV))
    p = torch.sigmoid(out.logits.cpu()).max(dim=0).values.unsqueeze(0).unsqueeze(0)
    p = torch.nn.functional.interpolate(
        p, size=(img.height, img.width), mode="bilinear", align_corners=False
    )[0, 0].numpy()
    return Image.fromarray((np.clip(p, 0, 1) * 255).astype("uint8"))


@torch.inference_mode()
def segment(img, req, path):
    if path == "/sam":
        return refine(img, [float(v) for v in req["box"]])
    texts = [t for t in req.get("texts", []) if t.strip()][:4] or ["object"]
    rough = coarse(img, texts)
    if path == "/segment":
        box = rough.point(lambda v: 255 if v >= 90 else 0).getbbox()
        return refine(img, list(box)) if box else Image.new("L", img.size)
    return rough


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n))
            with LOCK:
                mask = segment(img_from(req), req, self.path)
            buf = io.BytesIO()
            mask.save(buf, format="PNG")
            out_json = json.dumps({
                "mask_b64": base64.b64encode(buf.getvalue()).decode(),
                "refined": self.path in ("/segment", "/sam"),
                "texts": req.get("texts", []),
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


ThreadingHTTPServer(("127.0.0.1", 8898), H).serve_forever()
