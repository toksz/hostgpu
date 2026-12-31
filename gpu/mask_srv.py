#!/usr/bin/env python3
"""Mask service: POST / (CLIPSeg text mask) and POST /sam (SAM box-prompted mask).
JSON in, PNG mask out as base64. Runs on CPU (no GPU slot use).

SAM caching rule: only IMAGE EMBEDDINGS (+ original_sizes + reshaped_input_sizes) are cached.
input_boxes are computed per call via SamProcessor, so a cached embedding is never reused
with another call's boxes.
"""
import base64
import hashlib
import io
import json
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

DEV = "cpu"
print("loading clipseg...", flush=True)
CPROC = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
CMODEL = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").eval()
print("loading sam...", flush=True)
SMODEL = SamModel.from_pretrained("facebook/sam-vit-base").eval()
SPROC = SamProcessor.from_pretrained("facebook/sam-vit-base")
EMB_CACHE = {}
print("ready", flush=True)


def img_from(req):
    return Image.open(io.BytesIO(base64.b64decode(req["image_b64"]))).convert("RGB")


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(n))
        img = img_from(req)
        if self.path.startswith("/sam"):
            box = [float(v) for v in req["box"]]
            key = hashlib.sha1(img.tobytes()).hexdigest()
            if key in EMB_CACHE:
                emb = EMB_CACHE[key]
            else:
                with torch.no_grad():
                    base_in = SPROC(images=img, return_tensors="pt")
                    out = SMODEL.get_image_embeddings(base_in["pixel_values"])
                emb = {
                    "embeddings": out,
                    "original_sizes": base_in["original_sizes"],
                    "reshaped_input_sizes": base_in["reshaped_input_sizes"],
                }
                if len(EMB_CACHE) > 6:
                    EMB_CACHE.clear()
                EMB_CACHE[key] = emb
            din = SPROC(images=img, input_boxes=[[box]], return_tensors="pt")
            with torch.no_grad():
                m = SMODEL(
                    image_embeddings=emb["embeddings"],
                    input_boxes=din["input_boxes"],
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
            buf = io.BytesIO()
            Image.fromarray(msk).save(buf, format="PNG")
            out_json = json.dumps({"mask_b64": base64.b64encode(buf.getvalue()).decode()}).encode()
        else:
            texts = [t for t in req.get("texts", []) if t.strip()][:4] or ["object"]
            inputs = CPROC(text=texts, images=[img] * len(texts), padding=True, return_tensors="pt")
            with torch.no_grad():
                out = CMODEL(**inputs)
            p = torch.sigmoid(out.logits.cpu()).max(dim=0).values.unsqueeze(0).unsqueeze(0)
            p = torch.nn.functional.interpolate(
                p, size=(img.height, img.width), mode="bilinear", align_corners=False
            )[0, 0].numpy()
            buf = io.BytesIO()
            Image.fromarray((np.clip(p, 0, 1) * 255).astype("uint8")).save(buf, format="PNG")
            out_json = json.dumps(
                {"mask_b64": base64.b64encode(buf.getvalue()).decode(), "texts": texts}
            ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out_json)))
        self.end_headers()
        self.wfile.write(out_json)

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("127.0.0.1", 8898), H).serve_forever()
