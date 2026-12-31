#!/usr/bin/env python3
"""FLUX Fill benchmark runner v3 (direct ComfyUI API, resumable, profiled, telemetry).

P0 resume: deterministic configuration fingerprint validated BEFORE any upload or GPU call.
P1 profiling: independent WebSocket listener (same client_id as /prompt) + history fallback.
P1 telemetry: optional read-only GPU telemetry stream over ONE persistent SSH connection.
P2 reporting: results.jsonl / results.csv / summary.json with explicit nulls when unmeasurable.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

NULL_TELEMETRY = {"mem_used_mb": None, "mem_free_mb": None, "gpu_util": None, "mem_util": None,
                  "temp_c": None, "power_w": None, "sm_clock_mhz": None, "mem_clock_mhz": None}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def post_json(url, payload, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def normalized_workflow(wf: dict) -> dict:
    """Workflow without transient identifiers (upload filename, uuids)."""
    wf = json.loads(json.dumps(wf))
    for n in wf.values():
        if n.get("class_type") == "LoadImage":
            n["inputs"]["image"] = "__INPUT__"
    return wf


def configuration_fingerprint(model_file, seed, steps, prompt_sha, mask_sha, crop_sha, inference_res, wf_norm) -> str:
    canon = json.dumps({"model_file": model_file, "seed": seed, "steps": steps, "prompt_sha256": prompt_sha,
                        "mask_binary_crop_sha256": mask_sha, "cropped_input_sha256": crop_sha,
                        "inference_resolution": list(inference_res), "workflow": wf_norm},
                       sort_keys=True)
    return hashlib.sha256(canon.encode()).hexdigest()


def can_resume(out: Path, key: str, prev: dict | None, fingerprint: str) -> bool:
    """True only if PNG exists, decodes, matches recorded checksum AND fingerprint matches."""
    if not prev or prev.get("configuration_fingerprint") != fingerprint:
        return False
    p = out / f"{key}.png"
    if not p.is_file():
        return False
    data = p.read_bytes()
    if prev.get("png_sha256") and sha256_bytes(data) != prev["png_sha256"]:
        return False
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except Exception:
        return False
    return True


def upload_png(comfy, png, name):
    b = "----bench" + uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
            f"Content-Type: image/png\r\n\r\n").encode() + png + \
           (f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{b}--\r\n").encode()
    req = urllib.request.Request(comfy + "/upload/image", data=body,
                                 headers={"Content-Type": "multipart/form-data; boundary=" + b}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["name"]


class Telemetry(threading.Thread):
    """Read-only GPU telemetry every ~0.8s over one persistent SSH connection (optional)."""

    def __init__(self, ssh_target=None, ssh_port=None, password=None, interval=0.8):
        super().__init__(daemon=True)
        self.ssh_target = ssh_target or os.environ.get("BENCH_SSH_TARGET")
        self.ssh_port = str(ssh_port or os.environ.get("BENCH_SSH_PORT", "22"))
        self.password = password or os.environ.get("BENCH_SSH_PASS")
        self.key = os.environ.get("BENCH_SSH_KEY")
        self.known_hosts = os.environ.get("BENCH_SSH_KNOWN_HOSTS", "/root/.ssh/known_hosts_gpu3")
        self.interval = interval
        self.samples = []
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.proc = None

    def run(self):
        if not self.ssh_target or not (self.key or self.password):
            return
        remote = ("while true; do nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,"
                  "utilization.memory,temperature.gpu,power.draw,clocks.sm,clocks.mem "
                  f"--format=csv,noheader,nounits; sleep {self.interval}; done")
        ssh_base = ["ssh", "-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + self.known_hosts,
                    "-o", "ConnectTimeout=10", "-p", self.ssh_port]
        env = dict(os.environ)
        if self.key:
            cmd = ssh_base + ["-i", self.key, "-o", "BatchMode=yes", self.ssh_target, remote]
        else:
            env["SSHPASS"] = self.password
            cmd = ["sshpass", "-e"] + ssh_base + [self.ssh_target, remote]
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, env=env, bufsize=1)
            for line in self.proc.stdout:
                if self.stop_ev.is_set():
                    break
                parts = [p.strip() for p in line.strip().split(",")]
                if len(parts) != 8:
                    continue

                def num(x):
                    try:
                        return float(x)
                    except Exception:
                        return None
                rec = dict(zip(["mem_used_mb", "mem_free_mb", "gpu_util", "mem_util", "temp_c", "power_w",
                                "sm_clock_mhz", "mem_clock_mhz"], [num(x) for x in parts]))
                rec["t"] = time.monotonic()
                with self.lock:
                    self.samples.append(rec)
                    if len(self.samples) > 7200:
                        self.samples = self.samples[-7200:]
        except Exception:
            pass
        finally:
            try:
                if self.proc:
                    self.proc.terminate()
            except Exception:
                pass

    def window(self, t0, t1):
        with self.lock:
            ss = [s for s in self.samples if t0 <= s["t"] <= t1]
        if not ss:
            return {"available": False}

        def vals(k):
            return [s[k] for s in ss if isinstance(s.get(k), (int, float))]
        vu, vm = vals("mem_used_mb"), vals("gpu_util")
        return {"available": True, "samples": len(ss),
                "baseline_vram_mb": vu[0] if vu else None,
                "peak_observed_vram_mb": max(vu) if vu else None,
                "min_vram_mb": min(vu) if vu else None,
                "median_vram_mb": round(statistics.median(vu), 1) if vu else None,
                "gpu_utilization_median": round(statistics.median(vm), 1) if vm else None,
                "gpu_utilization_max": max(vm) if vm else None,
                "temp_c_max": max(vals("temp_c")) if vals("temp_c") else None,
                "power_w_median": round(statistics.median(vals("power_w")), 1) if vals("power_w") else None,
                "sm_clock_mhz_median": round(statistics.median(vals("sm_clock_mhz")), 1) if vals("sm_clock_mhz") else None,
                "mem_clock_mhz_median": round(statistics.median(vals("mem_clock_mhz")), 1) if vals("mem_clock_mhz") else None}

    def stop(self):
        self.stop_ev.set()
        try:
            if self.proc:
                self.proc.terminate()
        except Exception:
            pass


def run_one(comfy, wf_base, model_file, steps, seed, image_name, prompt, timeout=3600.0):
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
    actual = [n["inputs"]["text"] for n in wf.values()
              if n.get("class_type") == "CLIPTextEncode" and n["inputs"].get("text")]
    if actual != [prompt]:
        raise RuntimeError("prompt patch failed in workflow")
    types = {str(k): (v or {}).get("class_type") for k, v in wf.items()}
    ks_ids = {k for k, v in types.items() if v == "KSampler"}
    cid = uuid.uuid4().hex
    prof = {"ws": False, "nodes": {}, "steps": [], "cached": [], "cur": None, "cur_t": None, "ks_start": None,
            "ks_end": None, "exec_start": None, "exec_end": None}
    ws = None
    stop = threading.Event()
    try:
        from websockets.sync.client import connect as ws_connect
        ws = ws_connect(comfy.replace("https://", "wss://").replace("http://", "ws://") + "/ws?clientId=" + cid,
                        open_timeout=5, max_size=None, ping_interval=20, close_timeout=2)
    except Exception:
        ws = None
    pid_holder = {"pid": None}

    def ws_loop():
        try:
            while not stop.is_set():
                try:
                    raw = ws.recv(timeout=1.0)
                except TimeoutError:
                    continue
                except Exception:
                    return
                if isinstance(raw, bytes):
                    continue
                try:
                    m = json.loads(raw)
                except ValueError:
                    continue
                d = m.get("data") or {}
                if not pid_holder["pid"] or str(d.get("prompt_id")) != str(pid_holder["pid"]):
                    continue
                mt = m.get("type"); now = time.monotonic()
                prof["ws"] = True
                if mt == "execution_start":
                    prof["exec_start"] = now
                elif mt == "execution_cached":
                    prof["cached"] = list(d.get("nodes") or [])
                elif mt == "executing":
                    nid = d.get("node")
                    if nid is not None:
                        if prof["cur"] is not None and prof["cur_t"] is not None:
                            prof["nodes"][prof["cur"]] = prof["nodes"].get(prof["cur"], 0.0) + (now - prof["cur_t"]) * 1000
                            if prof["cur"] in ks_ids and prof["ks_end"] is None:
                                prof["ks_end"] = now
                        prof["cur"] = str(nid); prof["cur_t"] = now
                        if str(nid) in ks_ids:
                            prof["ks_start"] = now
                elif mt == "progress":
                    if str(d.get("node")) in ks_ids:
                        prof["steps"].append({"v": d.get("value"), "max": d.get("max"), "t": now})
                elif mt == "executed":
                    nid = str(d.get("node"))
                    if prof["cur"] == nid and prof["cur_t"] is not None:
                        prof["nodes"][nid] = prof["nodes"].get(nid, 0.0) + (now - prof["cur_t"]) * 1000
                        if nid in ks_ids:
                            prof["ks_end"] = now
                        prof["cur"] = None
                elif mt in ("execution_success", "execution_error", "execution_interrupted"):
                    if prof["cur_t"] is not None:
                        prof["nodes"][prof["cur"]] = prof["nodes"].get(prof["cur"], 0.0) + (now - prof["cur_t"]) * 1000
                    if prof["ks_end"] is None and prof["ks_start"] is not None:
                        prof["ks_end"] = now
                    prof["exec_end"] = now
                    return
        except Exception:
            return
    th = None
    t_submit_epoch = time.time(); t0 = time.monotonic()
    q = post_json(comfy + "/prompt", {"prompt": wf, "client_id": cid})
    pid = q["prompt_id"]; pid_holder["pid"] = pid
    if ws is not None:
        th = threading.Thread(target=ws_loop, daemon=True); th.start()
    while time.monotonic() - t0 < timeout:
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
                    t_dl = time.monotonic()
                    with urllib.request.urlopen(f"{comfy}/view?{qs}", timeout=120) as r:
                        data = r.read()
                    dl_ms = round((time.monotonic() - t_dl) * 1000, 1)
                    t_end = time.monotonic()
                    msgs = st.get("messages") or []
                    ts = next((d.get("timestamp") for ev, d in msgs if ev == "execution_start"), None)
                    te = next((d.get("timestamp") for ev, d in msgs if ev == "execution_success"), None)
                    exec_s = round((te - ts) / 1000.0, 1) if ts and te else None
                    steps_ms = [round((b["t"] - a["t"]) * 1000, 1) for a, b in zip(prof["steps"], prof["steps"][1:])]
                    bytype = {}
                    for nid_, ms_ in prof["nodes"].items():
                        tp = types.get(nid_) or nid_
                        bytype[tp] = round(bytype.get(tp, 0.0) + ms_, 1)

                    def st_(xs):
                        if not xs:
                            return None
                        s = sorted(xs)
                        return {"median_s": round(statistics.median(s) / 1000.0, 3),
                                "p95_s": round(s[min(len(s) - 1, int(round((len(s) - 1) * 0.95)))] / 1000.0, 3),
                                "n": len(s)}
                    stepstat = st_(steps_ms)
                    met = {
                        "prompt_id": pid,
                        "exec_s": exec_s,
                        "exec_local_s": (round(prof["exec_end"] - prof["exec_start"], 1)
                                         if prof["exec_start"] and prof["exec_end"] else None),
                        "queue_wait_s": round(max(0.0, ts / 1000.0 - t_submit_epoch), 1) if ts else None,
                        "ws_events": bool(prof["ws"]),
                        "cached_nodes": prof["cached"],
                        "ksampler_cached": any(k in ks_ids for k in prof["cached"]),
                        "node_ms": bytype,
                        "sampling_s": (round((prof["ks_end"] - prof["ks_start"]), 2) if prof["ks_start"] and prof["ks_end"] else None),
                        "first_progress_latency_s": (round(prof["steps"][0]["t"] - prof["ks_start"], 2)
                                                     if prof["steps"] and prof["ks_start"] else None),
                        "median_step_s": stepstat["median_s"] if stepstat else None,
                        "p95_step_s": stepstat["p95_s"] if stepstat else None,
                        "duration_s": round(time.monotonic() - t0, 1),
                        "download_ms": dl_ms,
                        "loader_node_s": round(bytype.get("UnetLoaderGGUF", 0.0) / 1000.0, 2) if bytype else None,
                        "text_encoding_s": round(bytype.get("CLIPTextEncode", 0.0) / 1000.0, 2) if bytype else None,
                        "vae_decode_s": round(bytype.get("VAEDecode", 0.0) / 1000.0, 2) if bytype else None,
                    }
                    return data, wf, met
        time.sleep(2.5)
    raise TimeoutError("benchmark job timed out")


def write_tables(out: Path):
    rows = []
    if (out / "results.jsonl").exists():
        rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if l.strip()]
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})
    (out / "summary.json").write_text(json.dumps({"runs": len(rows), "by_config": {
        r["key"]: {k: r.get(k) for k in ("execution_s", "queue_wait_s", "sampling_s", "median_step_s", "wall_s",
                                         "peak_observed_vram_mb", "configuration_fingerprint")} for r in rows}}, indent=1))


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
    det = [Image.open(p).convert("RGB").crop((int(W * 0.35), int(H * 0.30), int(W * 0.85), int(H * 0.75)))
           .resize((W, int(H * 0.9))) for p, _ in tiles]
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
    ap.add_argument("--mask", required=True)
    ap.add_argument("--crop", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--steps", nargs="+", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--no-telemetry", action="store_true")
    a = ap.parse_args()

    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    comfy = a.comfy.rstrip("/")
    wf_base = json.loads(Path(a.workflow).read_text())
    box = tuple(int(v) for v in a.crop.split(","))
    orig = Image.open(a.original).convert("RGB")
    mask_full = Image.open(a.mask).convert("L")
    crop = orig.crop(box)
    mc = mask_full.crop(box).point(lambda v: 255 if v >= 128 else 0)
    _mb = io.BytesIO(); mc.save(_mb, format="PNG")
    _cb = io.BytesIO(); crop.save(_cb, format="PNG")
    prompt_sha = sha256_bytes(a.prompt.encode())
    mask_sha = sha256_bytes(_mb.getvalue()); crop_sha = sha256_bytes(_cb.getvalue())
    wf_norm = normalized_workflow(wf_base)
    meta = {"fixed_inference_resolution": list(crop.size), "crop": list(box),
            "input_sha256": sha256_bytes(Path(a.original).read_bytes()),
            "mask_sha256": sha256_bytes(Path(a.mask).read_bytes()),
            "mask_binary_crop_sha256": mask_sha, "cropped_input_sha256": crop_sha,
            "prompt_sha256": prompt_sha, "prompt": a.prompt, "models": a.models,
            "steps": a.steps, "seeds": a.seeds}
    (out / "benchmark_meta.json").write_text(json.dumps(meta, indent=1))
    (out / "cropped_input.png").write_bytes(_cb.getvalue()); (out / "mask_binary.png").write_bytes(_mb.getvalue())
    rgba = crop.copy(); rgba.putalpha(ImageOps.invert(mc))
    buf = io.BytesIO(); rgba.save(buf, format="PNG"); rgba_bytes = buf.getvalue()
    done = {}
    if (out / "results.jsonl").exists():
        for line in (out / "results.jsonl").read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line); done[r["key"]] = r
                except Exception:
                    pass
    tel = None
    if not a.no_telemetry and os.environ.get("BENCH_SSH_TARGET") and os.environ.get("BENCH_SSH_PASS"):
        tel = Telemetry(); tel.start()
    for seed in a.seeds:
        for steps in a.steps:
            for spec in a.models:
                label, model_file = spec.split("=", 1)
                key = f"{label}_s{steps}_seed{seed}"
                fp = configuration_fingerprint(model_file, seed, steps, prompt_sha, mask_sha, crop_sha, crop.size, wf_norm)
                if can_resume(out, key, done.get(key), fp):
                    print(f"SKIP (resume validated, no upload, no GPU) {key}", flush=True)
                    continue
                t_sub0 = time.monotonic()
                pre = tel.window(t_sub0 - 3.0, t_sub0) if tel else {"available": False}
                name = upload_png(comfy, rgba_bytes, f"bench_{uuid.uuid4().hex}.png")
                t_job0 = time.monotonic()
                try:
                    data, wf, met = run_one(comfy, wf_base, model_file, steps, seed, name, a.prompt)
                except Exception as err:
                    print(f"FAIL {key}: {err}", flush=True)
                    continue
                t_job1 = time.monotonic()
                (out / f"{key}.png").write_bytes(data)
                (out / f"workflow_{key}.json").write_text(json.dumps(wf, indent=1))
                tele = tel.window(t_job0, t_job1) if tel else {"available": False}
                rec = {"key": key, "model_label": label, "model_file": model_file, "steps": steps, "seed": seed,
                       "inference_resolution": list(crop.size),
                       "configuration_fingerprint": fp,
                       "prompt_sha256": prompt_sha, "prompt_in_workflow": True,
                       "png_sha256": sha256_bytes(data),
                       "workflow_sha256": sha256_bytes(json.dumps(normalized_workflow(wf), sort_keys=True).encode()),
                       "wall_s": round(t_job1 - t_job0, 1),
                       "execution_s": met.get("exec_s"),
                       "queue_wait_s": met.get("queue_wait_s"),
                       "ws_events": met.get("ws_events"),
                       "ksampler_cached": met.get("ksampler_cached"),
                       "excluded_from_timing": bool(met.get("ksampler_cached")),
                       "exec_local_s": met.get("exec_local_s"),
                       "cached_nodes": met.get("cached_nodes"),
                       "node_ms": met.get("node_ms"),
                       "sampling_s": met.get("sampling_s"),
                       "first_progress_latency_s": met.get("first_progress_latency_s"),
                       "median_step_s": met.get("median_step_s"),
                       "p95_step_s": met.get("p95_step_s"),
                       "loader_node_s": met.get("loader_node_s"),
                       "text_encoding_s": met.get("text_encoding_s"),
                       "vae_decode_s": met.get("vae_decode_s"),
                       "download_ms": met.get("download_ms"),
                       "prompt_id": met.get("prompt_id"),
                       "telemetry_available": tele.get("available"),
                       "baseline_vram_mb": pre.get("median_vram_mb") if pre.get("available") else None,
                       "baseline_samples": pre.get("samples") if pre.get("available") else None,
                       "peak_observed_vram_mb": tele.get("peak_observed_vram_mb"),
                       "vram_delta_mb": (round(tele["peak_observed_vram_mb"] - pre["median_vram_mb"], 1)
                                         if tele.get("peak_observed_vram_mb") is not None and pre.get("median_vram_mb") is not None else None),
                       "gpu_utilization_median": tele.get("gpu_utilization_median"),
                       "temp_c_max": tele.get("temp_c_max"), "power_w_median": tele.get("power_w_median"),
                       "sm_clock_mhz_median": tele.get("sm_clock_mhz_median"),
                       "mem_clock_mhz_median": tele.get("mem_clock_mhz_median")}
                with (out / "results.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"OK {key} wall={rec['wall_s']} exec={rec['execution_s']} q={rec['queue_wait_s']} ws={rec['ws_events']}", flush=True)
                write_tables(out)
    if tel:
        tel.stop()
    write_tables(out)
    contact_sheet(out)
    print("BENCHMARK DONE", flush=True)


if __name__ == "__main__":
    main()
