"""Private, same-origin Studio endpoints. No changes to the OpenAI API contract."""
import base64
import hmac
import io
import json
import os
from pathlib import Path
import secrets
import urllib.request
import uuid

from PIL import Image, ImageOps

ROOT = Path(__file__).with_name("studio")
STATIC = {"index.html": "text/html", "studio.css": "text/css", "studio.js": "text/javascript",
          "keywords.json": "application/json"}
SIZES = {"1024x1024", "832x1216", "1216x832", "768x1344", "1344x768"}
MODES = {"fluxfill", "moss", "create"}


def static(handler, name):
    if name not in STATIC:
        return handler._fail(404, "Unknown asset")
    payload = (ROOT / name).read_bytes()
    handler.send_response(200)
    handler.send_header("Content-Type", STATIC[name] + "; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Referrer-Policy", "no-referrer")
    handler.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; "
                        "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


def choices(b):
    def names(key):
        return [v.strip() for v in os.getenv(key, "").split(",") if v.strip()]

    return {
        "models": names("STUDIO_FILL_MODELS"),
        "loras": names("STUDIO_FILL_LORAS"),
        "profiles": {**b.CFG["presets"], "ultra": 40},
        "enhance": bool(os.getenv("STUDIO_LLM_URL")),
        "vision": os.getenv("STUDIO_VISION") == "1" and bool(os.getenv("STUDIO_LLM_URL")),
        "mossSteps": b.CFG["moss_edit_steps"], "createSteps": b.CFG["moss_steps"],
        "defaults": {p: {"model": b.fill_model_name(p), "adapter": b.CFG["fill_loras"][p]}
                     for p in b.CFG["presets"]},
    }


def image(data):
    try:
        im = Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"])
        if im.width * im.height > 20000000 or min(im.size) < 64 or getattr(im, "is_animated", False):
            raise ValueError("Use a still photo between 64 px per side and 20 MP.")
        return ImageOps.exif_transpose(im)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image") from exc


def enhance(mode, prompt, target, photo):
    url = os.getenv("STUDIO_LLM_URL")
    if not url:
        raise ValueError("Configure STUDIO_LLM_URL first")
    system = (ROOT / "prompts" / "system.txt").read_text() + "\n" + (ROOT / "prompts" / (mode + ".txt")).read_text()
    content = [{"type": "text", "text": json.dumps({"request": prompt, "source_region": target})}]
    if photo and os.getenv("STUDIO_VISION") == "1":
        small = image(photo).convert("RGB")
        small.thumbnail((768, 768))
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=86)
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
    payload = {"model": os.getenv("STUDIO_LLM_MODEL", "studio"), "temperature": 0.25, "max_tokens": 512,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": content if len(content) > 1 else content[0]["text"]}],
               "response_format": {"type": "json_object"}}
    headers = {"Content-Type": "application/json"}
    if os.getenv("STUDIO_LLM_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["STUDIO_LLM_KEY"]
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            answer = json.loads(json.load(r)["choices"][0]["message"]["content"])
        result = {k: answer[k].strip() for k in ("prompt", "target", "negative")}
        if not result["prompt"] or len(result["prompt"]) > 2000 or len(result["target"]) > 200 or len(result["negative"]) > 1000:
            raise ValueError
        return result
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
        raise RuntimeError("Prompt service unavailable or invalid response") from exc


def submit(b, parts, assist):
    fields = {p["name"]: p["data"] for p in parts}

    def field(name, limit=200):
        value = fields.get(name, b"").decode().strip()
        if len(value) > limit:
            raise ValueError("Too long: " + name)
        return value

    mode, prompt, target = field("mode"), field("prompt", 2000), field("target")
    if mode not in MODES or not prompt:
        raise ValueError("Select a mode and provide a prompt")
    photo = fields.get("image")
    if assist:
        return enhance(mode, prompt, target, photo)
    if not b.CFG["moss_base"]:
        raise RuntimeError("Configure MOSS_COMFY_BASE first")
    negative = field("negative", 1000)
    seed = int(field("seed") or secrets.randbits(32))
    strength = float(field("strength") or "1")
    n = int(field("n") or "1")
    if not 0 <= seed <= b.SEED_MAX or not 0 <= strength <= 1.5 or not 1 <= n <= 4:
        raise ValueError("Invalid seed, strength or count")
    b._ctx.profile = {}
    b._ctx.seg_timings = {}
    if mode == "create":
        size = field("size")
        if size not in SIZES:
            raise ValueError("Invalid size")
        w, h = b.parse_size(size)
        images = [b.moss_t2i(prompt, negative, w, h, b.variant_seed(seed, i), adapter=strength)
                  for i in range(n)]
    else:
        mask = fields.get("mask")
        if not photo or not (mask or target):
            raise ValueError("Select an image and specify the source region")
        original_size = image(photo).size
        if mask and image(mask).size != original_size:
            raise ValueError("Mask dimensions must match the photo")
        cfg = choices(b)
        profile = field("profile") if mode == "fluxfill" else "quality"
        if profile not in cfg["profiles"]:
            raise ValueError("Invalid profile")
        base = "quality" if profile == "ultra" else profile
        options = {"adapter": strength}
        if mode == "fluxfill":
            model, lora = field("model"), field("lora")
            if (model and model not in cfg["models"]) or (lora and lora not in cfg["loras"]):
                raise ValueError("Model or LoRA not enabled")
            options = {"model": model or None, "adapter": (lora, strength)}
        studio = {"backend": mode, "profile": profile, "options": options, "steps": cfg["profiles"][profile],
                  "pixels": 2000000 if profile == "ultra" else b.CFG["budgets"][base]}
        images = b.localized_edits(photo, prompt, negative, seed, n, uuid.uuid4().hex, target,
                                   mask, base, studio=studio)
    return {"images": [base64.b64encode(im).decode() for im in images],
            "seeds": [b.variant_seed(seed, i) for i in range(n)]}


def handle(handler, b, path, raw):
    key = os.getenv("STUDIO_KEY", "")
    if len(key) < 24:
        return handler._fail(404, "Studio disabled")
    if raw is None and path == "/studio":
        handler.send_response(302)
        handler.send_header("Location", "/studio/")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return
    if raw is None and not path.startswith("/studio/api/"):
        return static(handler, path[len("/studio/"):] or "index.html")
    if not hmac.compare_digest(handler.headers.get("Authorization", "").encode(), ("Bearer " + key).encode()):
        return handler._fail(401, "Invalid studio key")
    try:
        if raw is None and path == "/studio/api/config":
            return handler._json(200, choices(b))
        if raw is None and path == "/studio/api/queue":
            q = handler._ops_view("/v1/queue")
            cur = q.get("current") or {}
            return handler._json(200, {"running": len(q["running"]), "pending": len(q["pending"]),
                                       "step": cur.get("sampling"), "steps": cur.get("sampling_total")})
        if raw is not None and path in ("/studio/api/render", "/studio/api/assist"):
            parts = b.parse_multipart(handler.headers.get("Content-Type", ""), raw)
            return handler._json(200, submit(b, parts, path.endswith("/assist")))
        handler._fail(404, "Unknown endpoint")
    except b.InvokeError as err:
        handler._upstream_error(err)
    except ValueError as err:
        handler._fail(400, str(err))
    except RuntimeError as err:
        handler._fail(502, str(err))
    except Exception:
        b.log.exception("Studio request failed")
        handler._fail(500, "Studio request failed")
