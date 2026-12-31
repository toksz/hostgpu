#!/usr/bin/env python3
"""FLUX Fill benchmark runner (direct ComfyUI API, fixed inference resolution, resumable).

- explicit model file per run (patched into the submitted workflow, snapshot saved)
- fixed inference resolution: crop is used exactly as-is (752x1088), no pixel-budget downscale
- sha256 of original input, binary mask and prompt written to benchmark_meta.json
- resume: an existing result PNG (<key>.png) is skipped
- outputs: results.jsonl, results.csv, summary.json, workflow_<key>.json,
  contact_sheet.png, detail_sheet.png

Example:
  python3 benchmark.py --comfy http://127.0.0.1:18189 --workflow comfy_flux_fill.json \
    --original original.png --mask segmentation_mask.png --crop 320,895,1072,1983 \
    --prompt "photorealistic medium-wash indigo blue skinny denim jeans ..." \
    --models Q4_K_S=flux1-fill-dev-Q4_K_S.gguf Q8_0=flux1-fill-dev-Q8_0.gguf \
    --steps 12 24 --seeds 2121232908 2121232909 --outdir /root/bench_q4q8
"""
import argparse
import csv
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def post_json(url: str, payload: dict, timeout: int = 120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def upload_png(comfy: str, png: bytes, name: str) -> str:
    b = "----bench" + uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
            f"Content-Type: image/png\r\n\r\n").encode() + png + \
           (f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{b}--\r\n").encode()
    req = urllib.request.Request(comfy + "/upload/image", data=body,
                                 headers={"Content-Type": "multipart/form-data; boundary=" + b}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["name"]


def run_one(comfy: str, wf_base: dict, model_file: str, steps: int, seed: int, image_name: str,
            prompt: str, timeout: float = 3600.0):
    wf = json.loads(json.dumps(wf_base))
    for node in wf.values():
        ct = node.get("class_type"); ins = node.get("inputs", {})
        if ct == "UnetLoaderGGUF":
            ins["unet_name"] = model_file
        elif ct == "LoadImage":
            ins["image"] = image_name
        elif ct == "CLIPTextEncode" and ins.get("text"):
            ins["text"] = prompt
        elif ct == "KSampler":
            ins["steps"] = int(steps); ins["seed"] = int(seed)
    # sanity: the prompt must really be in the submitted workflow
    actual = [n["inputs"]["text"] for n in wf.values()
              if n.get("class_type") == "CLIPTextEncode" and n["inputs"].get("text")]
    if actual != [prompt]:
        raise RuntimeError("prompt patch failed in workflow")
    cid = uuid.uuid4().hex
    t_submit_epoch = time.time()
    t0 = time.time()
    q = post_json(comfy + "/prompt", {"prompt": wf, "client_id": cid})
    pid = q["prompt_id"]
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{comfy}/history/{pid}", timeout=30) as r:
                hist = json.loads(r.read())
        except Exception:
            hist = None
        if isinstance(hist, dict) and pid in hist:
            e = hist[pid]; st = e.get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError("comfy error: " + json.dumps(st)[:300])
            for out in (e.get("outputs") or {}).values():
                for img in out.get("images", []):
                    qs = urllib.parse.urlencode({"filename": img.get("filename", ""),
                                                 "subfolder": img.get("subfolder", ""),
                                                 "type": img.get("type", "output")})
                    with urllib.request.urlopen(f"{comfy}/view?{qs}", timeout=120) as r:
                        data = r.read()
                    # timing split from ComfyUI history message timestamps (ms epoch)
                    exec_s = None; queue_wait_s = None
                    msgs = st.get("messages") or []
                    t_start = next((d.get("timestamp") for ev, d in msgs if ev == "execution_start"), None)
                    t_end = next((d.get("timestamp") for ev, d in msgs if ev == "execution_success"), None)
                    if t_start and t_end:
                        exec_s = round((t_end - t_start) / 1000.0, 1)
                        queue_wait_s = round(max(0.0, t_start / 1000.0 - t_submit_epoch), 1)
                    return data, wf, round(time.time() - t0, 1), exec_s, queue_wait_s, pid
        time.sleep(2.5)
    raise TimeoutError("benchmark job timed out")


def write_tables(out: Path):
    rows = []
    if (out / "results.jsonl").exists():
        rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if l.strip()]
    if not rows:
        return
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summ = {"runs": len(rows), "by_config": {r["key"]: r["wall_s"] for r in rows}}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))


def contact_sheet(out: Path):
    tiles = [(p, p.stem) for p in sorted(out.glob("*.png"))
             if p.name not in ("cropped_input.png", "mask_binary.png")
             and not p.name.startswith(("contact", "detail_"))]
    if not tiles:
        return
    W, H = Image.open(tiles[0][0]).size
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    pad, lab = 12, 26
    sheet = Image.new("RGB", (cols * (W + pad) - pad, rows * (H + pad + lab)), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for i, (p, name) in enumerate(tiles):
        im = Image.open(p).convert("RGB")
        x = (i % cols) * (W + pad); y = (i // cols) * (H + pad + lab)
        sheet.paste(im, (x, y + lab)); dr.text((x + 4, y + 6), name, fill=(255, 255, 255))
    sheet.save(out / "contact_sheet.png")
    det = []
    for p, _ in tiles:
        im = Image.open(p).convert("RGB")
        det.append(im.crop((int(W * 0.35), int(H * 0.30), int(W * 0.85), int(H * 0.75)))
                   .resize((int(W), int(H * 0.9))))
    dw, dh = det[0].size
    ds = Image.new("RGB", (cols * (dw + pad) - pad, rows * (dh + pad + lab)), (20, 20, 20))
    dd = ImageDraw.Draw(ds)
    for i, (p, name) in enumerate(tiles):
        x = (i % cols) * (dw + pad); y = (i // cols) * (dh + pad + lab)
        ds.paste(det[i], (x, y + lab)); dd.text((x + 4, y + 6), name, fill=(255, 255, 255))
    ds.save(out / "detail_sheet.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", default="http://127.0.0.1:18189")
    ap.add_argument("--workflow", required=True)
    ap.add_argument("--original", required=True)
    ap.add_argument("--mask", required=True, help="full-size binary SAM mask PNG (white = garment)")
    ap.add_argument("--crop", required=True, help="x1,y1,x2,y2 (fixed inference resolution)")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="label=file.gguf ...")
    ap.add_argument("--steps", nargs="+", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()

    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    comfy = a.comfy.rstrip("/")
    wf_base = json.loads(Path(a.workflow).read_text())
    box = tuple(int(v) for v in a.crop.split(","))
    orig = Image.open(a.original).convert("RGB")
    mask_full = Image.open(a.mask).convert("L")
    crop = orig.crop(box)
    mc0 = mask_full.crop(box).point(lambda v: 255 if v >= 128 else 0)
    _mb = io.BytesIO(); mc0.save(_mb, format="PNG")
    _cb = io.BytesIO(); crop.save(_cb, format="PNG")
    meta = {"fixed_inference_resolution": list(crop.size), "crop": list(box),
            "input_sha256": sha256_bytes(Path(a.original).read_bytes()),
            "mask_sha256": sha256_bytes(Path(a.mask).read_bytes()),
            "mask_binary_crop_sha256": sha256_bytes(_mb.getvalue()),
            "cropped_input_sha256": sha256_bytes(_cb.getvalue()),
            "prompt_sha256": sha256_bytes(a.prompt.encode()), "prompt": a.prompt,
            "models": a.models, "steps": a.steps, "seeds": a.seeds}
    (out / "benchmark_meta.json").write_text(json.dumps(meta, indent=1))
    mc = mask_full.crop(box).point(lambda v: 255 if v >= 128 else 0)
    rgba = crop.copy(); rgba.putalpha(ImageOps.invert(mc))
    buf = io.BytesIO(); rgba.save(buf, format="PNG")
    rgba_bytes = buf.getvalue()
    crop.save(out / "cropped_input.png"); mc.save(out / "mask_binary.png")
    if not (out / "results.jsonl").exists():
        (out / "results.jsonl").write_text("")
    done_keys = {}
    if (out / "results.jsonl").exists():
        for line in (out / "results.jsonl").read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line); done_keys[r["key"]] = r
                except Exception:
                    pass
    # interleaved order (steps -> seeds -> models) so Q4/Q8 see similar haishare load
    for steps in a.steps:
        for seed in a.seeds:
            for spec in a.models:
                label, model_file = spec.split("=", 1)
                key = f"{label}_s{steps}_seed{seed}"
                name = upload_png(comfy, rgba_bytes, f"bench_{uuid.uuid4().hex}.png")
                try:
                    data, wf, dur, exec_s, queue_wait_s, pid = run_one(comfy, wf_base, model_file, steps, seed, name, a.prompt)
                except Exception as err:
                    print(f"FAIL {key}: {err}", flush=True)
                    continue
                wf_sha = sha256_bytes(json.dumps(wf, sort_keys=True).encode())
                prev = done_keys.get(key)
                if (out / f"{key}.png").exists() and prev and prev.get("workflow_sha256") == wf_sha \
                        and prev.get("prompt_sha256") == meta["prompt_sha256"]:
                    print(f"SKIP (resume, validated) {key}", flush=True)
                    continue
                (out / f"{key}.png").write_bytes(data)
                (out / f"workflow_{key}.json").write_text(json.dumps(wf, indent=1))
                rec = {"key": key, "model_label": label, "model_file": model_file, "steps": steps, "seed": seed,
                       "inference_resolution": list(crop.size), "wall_s": dur,
                       "exec_s": exec_s, "queue_wait_s": queue_wait_s,
                       "prompt_sha256": meta["prompt_sha256"], "prompt_in_workflow": True,
                       "png_sha256": sha256_bytes(data), "workflow_sha256": wf_sha}
                with (out / "results.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"OK {key} {dur}s", flush=True)
                write_tables(out)
    write_tables(out)
    contact_sheet(out)
    print("BENCHMARK DONE", flush=True)


if __name__ == "__main__":
    main()
