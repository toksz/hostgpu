#!/usr/bin/env python3
"""OpenAI-compatible image bridge for a local InvokeAI instance.

Exposes POST /v1/images/generations (and GET /v1/models, GET /health) to the
Open WebUI container on the local Docker bridge and forwards each request to
InvokeAI's native queue API (POST /api/v1/queue/default/enqueue_batch).

The default text-to-image workflow is stored on disk (BRIDGE_WORKFLOW_FILE,
InvokeAI workflow format). For every request the bridge compiles it to an
executable graph, patches prompt, size and seed, fills in the model identifier
from the instance's model list when the stored workflow leaves it open, then
polls the queue item and returns the image as b64_json or as a URL served by
this bridge.

Only the Python standard library is used. Nothing here logs the InvokeAI token
or the bridge API key.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import random
import re
import sys
import threading
import time
import http.client
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

log = logging.getLogger("image-bridge")
_ctx = threading.local()


def _pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    k = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[k]


def _stats_list(xs):
    """median/mean/min/max/p95/stdev for a list of ms values (None when empty)."""
    if not xs:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None, "p95": None, "stdev": None}
    import statistics
    return {"n": len(xs), "median": round(statistics.median(xs), 1), "mean": round(statistics.fmean(xs), 1),
            "min": round(min(xs), 1), "max": round(max(xs), 1), "p95": round(_pct(xs, 0.95), 1),
            "stdev": round(statistics.pstdev(xs), 1) if len(xs) > 1 else 0.0}


def _quant_of(name: str):
    import re as _re
    m = _re.search(r"(Q\d+_K_[SML]|Q\d+_\d|Q\d+_K|IQ\d+_[A-Z]+|F16|FP8|BF16)", (name or ""), _re.I)
    return m.group(1).upper() if m else None


def fill_model_name(profile: str) -> str:
    override = CFG.get("fill_models", {}).get(profile)
    if override:
        return override
    try:
        wf = json.loads(CFG["fill_workflow"].read_text("utf-8"))
        for node in wf.values():
            if node.get("class_type") == "UnetLoaderGGUF":
                return node["inputs"].get("unet_name")
    except Exception:
        log.exception("could not read fill workflow for model name")
    return None


def cleanup_caches(now: float | None = None) -> dict:
    """Bridge-side cache retention. Never touches files referenced by active jobs."""
    import shutil
    now = time.time() if now is None else now
    state = CFG["metrics_file"].parent
    out = {"masks_removed": 0, "debug_removed": 0, "job_states_removed": 0}
    # active prompt ids (never touch)
    active = set()
    jobs_dir = state / "jobs"
    if jobs_dir.is_dir():
        for f in jobs_dir.glob("*.json"):
            try:
                d = json.loads(f.read_text())
                if d.get("state") in ("QUEUED", "RUNNING", "INITIALIZING", "SAMPLING", "DECODING"):
                    active.add(f.stem)
                if now - f.stat().st_mtime > CFG["metrics_retention_days"] * 86400 and d.get("state") in ("COMPLETED", "FAILED"):
                    f.unlink()
                    out["job_states_removed"] += 1
            except Exception:
                log.exception("cleanup job state %s", f.name)
    # masks
    mdir = state / "masks"
    if mdir.is_dir():
        cutoff = now - CFG["mask_cache_ttl_hours"] * 3600
        files = []
        for f in mdir.glob("*.png"):
            try:
                st = f.stat()
                if st.st_mtime < cutoff:
                    f.unlink(); out["masks_removed"] += 1
                else:
                    files.append((st.st_mtime, st.st_size, f))
            except OSError:
                log.exception("cleanup mask %s", f.name)
        total = sum(x[1] for x in files); limit = CFG["mask_cache_max_mb"] * 1024 * 1024
        for _, sz, f in sorted(files):
            if total <= limit:
                break
            try:
                f.unlink(); total -= sz; out["masks_removed"] += 1
            except OSError:
                log.exception("cleanup mask unlink %s", f.name)
    # debug dirs
    ddir = state / "debug"
    if ddir.is_dir():
        cutoff = now - CFG["debug_retention_hours"] * 3600
        for d in ddir.iterdir():
            if not d.is_dir():
                continue
            try:
                if d.stat().st_mtime < cutoff:
                    shutil.rmtree(d, ignore_errors=True); out["debug_removed"] += 1
            except OSError:
                log.exception("cleanup debug %s", d.name)
    return out


def _workflow_meta(wf: dict) -> dict:
    """Metadata of the ACTUAL submitted workflow (model file, sampler params, guidance)."""
    meta = {"model": None, "sampler": None, "scheduler": None, "cfg": None, "steps": None, "seed": None,
            "guidance": None}
    for node in wf.values():
        ct = node.get("class_type")
        ins = node.get("inputs", {})
        if ct == "UnetLoaderGGUF":
            meta["model"] = ins.get("unet_name") or meta["model"]
        elif ct == "KSampler":
            meta["sampler"] = ins.get("sampler_name")
            meta["scheduler"] = ins.get("scheduler")
            meta["cfg"] = ins.get("cfg")
            meta["steps"] = ins.get("steps")
            meta["seed"] = ins.get("seed")
        elif ct == "FluxGuidance":
            meta["guidance"] = ins.get("guidance")
    return meta


def _sampling_summary(progress_events: list, ksampler_ids: set, ks_start: float | None) -> dict:
    """Filter progress to the active KSampler node, drop duplicate/out-of-order events, compute intervals.

    progress_events: list of {"node": str, "value": int, "max": int, "t": float}
    Returns report dict; never fabricates missing steps.
    """
    ev = [e for e in progress_events if str(e.get("node")) in ksampler_ids]
    kept, dups, out_of_order = [], 0, 0
    last_t, last_v = None, None
    for e in ev:
        if last_t is not None and e["t"] < last_t:
            out_of_order += 1
            continue
        if last_v is not None and e["value"] == last_v:
            dups += 1
            continue
        kept.append(e)
        last_t, last_v = e["t"], e["value"]
    if not kept:
        return {"progress_events": len(ev), "progress_duplicates": dups, "progress_out_of_order": out_of_order,
                "first_progress_latency_ms": None, "sampling_steps_ms": None, "sampling_steps_values": None,
                "sampling_step_stats": _stats_list([])}
    steps_ms = [round((b["t"] - a["t"]) * 1000.0, 1) for a, b in zip(kept, kept[1:])]
    first_lat = round((kept[0]["t"] - ks_start) * 1000.0, 1) if ks_start is not None else None
    return {"progress_events": len(ev), "progress_duplicates": dups, "progress_out_of_order": out_of_order,
            "first_progress_latency_ms": first_lat,
            "sampling_steps_ms": steps_ms or None,
            "sampling_steps_values": [e["value"] for e in kept],
            "sampling_step_stats": _stats_list(steps_ms)}


def _eta_stats(jobs: list) -> dict:
    """Chronological last 20 successful fill jobs; durations = exec_s only (queue wait excluded)."""
    hist = [j for j in jobs if j.get("ok") and j.get("kind") == "fill" and isinstance(j.get("exec_s"), (int, float))]
    hist.sort(key=lambda j: j.get("ts", 0))
    hist = hist[-20:]
    durs = sorted(float(j["exec_s"]) for j in hist)
    if not durs:
        return {"eta_median_s": None, "eta_range_s": None, "samples": 0, "confidence": None}
    import statistics
    med = round(statistics.median(durs), 1)
    if len(durs) >= 5:
        lo, hi = round(_pct(durs, 0.1), 1), round(_pct(durs, 0.9), 1)
        conf = "p10-p90"
    else:
        lo, hi = round(med * 0.75, 1), round(med * 1.25, 1)
        conf = "median+/-25%"
    return {"eta_median_s": med, "eta_range_s": [lo, hi], "samples": len(durs), "confidence": conf}


def cleanup_loop(stop_ev: threading.Event, interval: float = 600.0) -> None:
    while not stop_ev.is_set():
        try:
            r = cleanup_caches()
            if any(r.values()):
                log.info("cache cleanup: %s", r)
        except Exception:
            log.exception("cleanup loop")
        stop_ev.wait(interval)

MAX_BODY = 32 << 20  # image uploads (edits) can be a few MB; JSON calls stay tiny
MAX_N = 4
MIN_SIDE, MAX_SIDE = 256, 2048
SEED_MAX = 2**32 - 1


# --------------------------------------------------------------------------
# configuration


def _build_config() -> dict:
    state_dir = Path(os.environ.get("BRIDGE_STATE_DIR", "/srv/openai-image-bridge/state"))
    return {
        "invoke_base": os.environ.get("INVOKEAI_BASE_URL", "").strip().rstrip("/"),
        "invoke_token": os.environ.get("INVOKEAI_TOKEN", "").strip(),
        "api_key": os.environ.get("BRIDGE_API_KEY", "").strip(),
        "bind": os.environ.get("BRIDGE_BIND", "127.0.0.1").strip(),
        "port": int(os.environ.get("BRIDGE_PORT", "3085")),
        "public_url": os.environ.get("BRIDGE_PUBLIC_URL", "").strip().rstrip("/"),
        "state_dir": state_dir,
        "images_dir": state_dir / "images",
        "workflow_file": Path(
            os.environ.get("BRIDGE_WORKFLOW_FILE", "/srv/openai-image-bridge/workflow.json")
        ),
        "workflow_name": os.environ.get("BRIDGE_WORKFLOW_NAME", "").strip(),
        "model_id": os.environ.get("BRIDGE_MODEL", "invokeai").strip() or "invokeai",
        "timeout": float(os.environ.get("BRIDGE_TIMEOUT_S", "600")),
        "negative_prompt": os.environ.get("BRIDGE_NEGATIVE_PROMPT", "").strip(),
        "edit_strength": float(os.environ.get("BRIDGE_EDIT_STRENGTH", "0.55")),
        "comfy_base": os.environ.get("COMFY_BASE", "").strip().rstrip("/"),
        "comfy_workflow": Path(os.environ.get("COMFY_WORKFLOW_FILE", "/srv/openai-image-bridge/comfy_kontext_edit.json")),
        "comfy_steps": int(os.environ.get("COMFY_STEPS", "20")),
        "comfy_t2i": os.environ.get("COMFY_T2I", "").strip().lower() in ("1", "true", "yes", "on"),
        "comfy_t2i_workflow": Path(os.environ.get("COMFY_T2I_WORKFLOW", "/srv/openai-image-bridge/comfy_flux_t2i.json")),
        "comfy_t2i_steps": int(os.environ.get("COMFY_T2I_STEPS", "20")),
        "comfy_t2i_guidance": float(os.environ.get("COMFY_T2I_GUIDANCE", "3.5")),
        "moss_base": os.environ.get("MOSS_COMFY_BASE", "").strip().rstrip("/"),
        "moss_workflow": Path(os.environ.get("MOSS_WORKFLOW", "/srv/openai-image-bridge/comfy_moss_t2i.json")),
        "moss_steps": int(os.environ.get("MOSS_STEPS", "25")),
        "moss_cfg": float(os.environ.get("MOSS_CFG", "2.5")),
        "moss_lora_strength": float(os.environ.get("MOSS_LORA_STRENGTH", "1.0")),
        "moss_negative": os.environ.get("MOSS_NEGATIVE", "worst quality, bad anatomy, watermark, jpeg artifact"),
        "moss_model": os.environ.get("MOSS_MODEL", "moss").strip() or "moss",
        "moss_timeout": float(os.environ.get("MOSS_TIMEOUT_S", "1800")),
        "moss_edit": os.environ.get("MOSS_EDIT", "1").strip().lower() in ("1", "true", "yes", "on"),
        "moss_edit_workflow": Path(os.environ.get("MOSS_EDIT_WORKFLOW", "/srv/openai-image-bridge/comfy_moss_edit.json")),
        "moss_edit_steps": int(os.environ.get("MOSS_EDIT_STEPS", "30")),
        "moss_edit_cfg": float(os.environ.get("MOSS_EDIT_CFG", "4.0")),
        "moss_edit_lora": os.environ.get("MOSS_EDIT_LORA", "moss_image_edit_lora_rank_64_bf16.safetensors"),
        "moss_edit_lora_strength": float(os.environ.get("MOSS_EDIT_LORA_STRENGTH", "1.0")),
        "moss_edit_timeout": float(os.environ.get("MOSS_EDIT_TIMEOUT_S", "1800")),
        "moss_edit_negative": os.environ.get("MOSS_EDIT_NEGATIVE", "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"),
        "moss_comfy_bases": [b.strip().rstrip("/") for b in os.environ.get("MOSS_COMFY_BASES", "").split(",") if b.strip()],
        "stall_warn_s": float(os.environ.get("COMFY_STALL_WARN_S", "180")),
        "metrics_file": Path(os.environ.get("BRIDGE_METRICS_FILE", "/srv/openai-image-bridge/state/job_metrics.json")),
        "mask_service_url": os.environ.get("MOSS_MASK_URL", "http://127.0.0.1:18191/"),
        "auto_mask": os.environ.get("MOSS_AUTO_MASK", "1").strip().lower() in ("1", "true", "yes", "on"),
        "debug_artifacts": os.getenv("DEBUG_ARTIFACTS", "off").strip().lower(),
        "allow_full": os.getenv("ALLOW_FULL_FALLBACK", "0") == "1",
        "fill_loras": {k: (os.getenv("FILL_LORA_" + k.upper(), ""),
                           float(os.getenv("FILL_LORA_STRENGTH_" + k.upper(), "0.5")))
                       for k in ("fast", "balanced", "quality")},
        "fill_models": {k: os.getenv("FILL_MODEL_" + k.upper(), "") for k in ("fast", "balanced", "quality")},
        "budgets": {k: int(os.getenv("FILL_PIXELS_" + k.upper(), v)) for k, v in
                    (("fast", "650000"), ("balanced", "1000000"), ("quality", "1500000"))},
        "edit_backend": os.environ.get("EDIT_BACKEND", "fluxfill").strip().lower(),
        "fill_workflow": Path(os.environ.get("FILL_WORKFLOW", "/srv/openai-image-bridge/comfy_flux_fill.json")),
        "fill_steps": int(os.environ.get("FILL_STEPS", "24")),
        "fill_guidance": float(os.environ.get("FILL_GUIDANCE", "30")),
        "fill_timeout": float(os.environ.get("FILL_TIMEOUT_S", "1800")),
        "presets": {"fast": int(os.environ.get("PRESET_FAST_STEPS", "12")),
                    "balanced": int(os.environ.get("PRESET_BALANCED_STEPS", "16")),
                    "quality": int(os.environ.get("PRESET_QUALITY_STEPS", "24"))},
        "mask_cache_ttl_hours": float(os.environ.get("MASK_CACHE_TTL_HOURS", "48")),
        "mask_cache_max_mb": float(os.environ.get("MASK_CACHE_MAX_MB", "512")),
        "debug_retention_hours": float(os.environ.get("DEBUG_RETENTION_HOURS", "24")),
        "metrics_retention_days": float(os.environ.get("METRICS_RETENTION_DAYS", "14")),
    }


CFG: dict = {}


# --------------------------------------------------------------------------
# InvokeAI client


class InvokeError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def invoke(method: str, path: str, body=None, timeout: float | None = None, raw: bool = False):
    """One request against the InvokeAI HTTP API. Never logs headers."""
    base = CFG["invoke_base"]
    if not base:
        raise InvokeError(503, "INVOKEAI_BASE_URL is not configured")
    headers = {"Accept": "application/json", "User-Agent": "openai-image-bridge"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    token = CFG["invoke_token"]
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout or 60) as resp:
            payload = resp.read()
            if raw:
                return payload
            return json.loads(payload) if payload else None
    except urllib.error.HTTPError as err:
        detail = ""
        try:
            detail = err.read()[:600].decode("utf-8", "replace")
        except Exception:
            pass
        raise InvokeError(err.code, detail or f"InvokeAI answered HTTP {err.code}") from None
    except urllib.error.URLError as err:
        raise InvokeError(502, f"InvokeAI unreachable: {err.reason}") from None
    except TimeoutError:
        raise InvokeError(504, "InvokeAI request timed out") from None


# --------------------------------------------------------------------------
# models


_models_lock = threading.Lock()
_models_cache = {"at": 0.0, "items": []}


def _normalize_model_list(data) -> list[dict] | None:
    items = data
    if isinstance(items, dict):
        for key in ("models", "items"):
            if isinstance(items.get(key), list):
                items = items[key]
                break
    if isinstance(items, list) and all(isinstance(x, dict) for x in items):
        return items
    return None


def list_models() -> list[dict]:
    with _models_lock:
        if _models_cache["items"] and time.time() - _models_cache["at"] < 300:
            return _models_cache["items"]
        last: Exception | None = None
        for path in ("/api/v2/models/?per_page=200", "/api/v1/models/", "/api/v2/models/"):
            try:
                data = invoke("GET", path, timeout=30)
            except InvokeError as err:
                last = err
                if err.status in (404, 405):
                    continue
                raise
            items = _normalize_model_list(data)
            if items is not None:
                _models_cache["items"] = items
                _models_cache["at"] = time.time()
                return items
        if last:
            raise last
        raise InvokeError(502, "InvokeAI returned no model list")


def _model_identifier(entry: dict) -> dict:
    ident = {
        "key": entry.get("key", ""),
        "hash": entry.get("hash", ""),
        "name": entry.get("name") or entry.get("key", ""),
        "base": entry.get("base", ""),
        "type": entry.get("type", "main"),
    }
    if entry.get("submodel_type"):
        ident["submodel_type"] = entry["submodel_type"]
    return ident


def fill_models(nodes: dict[str, dict]) -> None:
    """Set model identifiers the stored workflow leaves open (UI workflows do)."""
    main_nodes = [
        n for n in nodes.values() if n["type"].endswith("model_loader") and n["type"] != "vae_loader" and "model" not in n
    ]
    vae_nodes = [n for n in nodes.values() if n["type"] == "vae_loader" and "vae_model" not in n]
    if not main_nodes and not vae_nodes:
        return
    models = list_models()
    chosen_base = ""
    for node in main_nodes:
        guess = node["type"].replace("_model_loader", "")
        base = {"sd15": "sd-1", "sd1": "sd-1", "sd3": "sd-3", "flux2": "flux-2"}.get(guess, guess)
        candidates = [
            m for m in models if m.get("type") == "main" and (not base or m.get("base") == base)
        ] or [m for m in models if m.get("type") == "main"]
        if not candidates:
            raise InvokeError(503, "InvokeAI has no main model available to fill the workflow")
        node["model"] = _model_identifier(candidates[0])
        chosen_base = node["model"].get("base", "")
    for node in vae_nodes:
        candidates = [
            m for m in models if m.get("type") == "vae" and (not chosen_base or m.get("base") == chosen_base)
        ] or [m for m in models if m.get("type") == "vae"]
        if candidates:
            node["vae_model"] = _model_identifier(candidates[0])


# --------------------------------------------------------------------------
# stored workflow


_wf_lock = threading.Lock()
_wf_cache: dict | None = None


def _fetch_library_workflow() -> dict | None:
    listing = invoke("GET", "/api/v1/workflows/?per_page=200", timeout=30)
    items = listing.get("items") if isinstance(listing, dict) else listing
    if not isinstance(items, list):
        return None
    wanted = CFG["workflow_name"].lower()

    def score(item: dict) -> tuple:
        name = str(item.get("name", "")).lower()
        return (
            bool(wanted) and name == wanted,
            "sdxl" in name,
            "text to image" in name or "txt2img" in name,
            not name.startswith("zzz"),
        )

    matches = [i for i in items if wanted and wanted in str(i.get("name", "")).lower()]
    if not matches:
        matches = [i for i in items if "text to image" in str(i.get("name", "")).lower() or "txt2img" in str(i.get("name", "")).lower()]
    if not matches:
        return None
    best = sorted(matches, key=score, reverse=True)[0]
    dto = invoke("GET", "/api/v1/workflows/i/" + urllib.parse.quote(str(best.get("workflow_id")), safe=""), timeout=30)
    if isinstance(dto, dict) and isinstance(dto.get("workflow"), dict):
        return dto["workflow"]
    return dto if isinstance(dto, dict) else None


def load_workflow() -> dict:
    global _wf_cache
    with _wf_lock:
        if _wf_cache is not None:
            return _wf_cache
        path = CFG["workflow_file"]
        if path.exists():
            wf = json.loads(path.read_text("utf-8"))
        else:
            wf = _fetch_library_workflow()
            if wf is None:
                raise InvokeError(
                    503,
                    f"no default workflow stored at {path} and none found in the InvokeAI workflow library",
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(wf, ensure_ascii=False, indent=2), "utf-8")
        if not isinstance(wf.get("nodes"), list):
            raise InvokeError(503, "stored workflow is not an InvokeAI workflow (no nodes)")
        _wf_cache = wf
        return wf


# --------------------------------------------------------------------------
# workflow -> executable graph


def compile_graph(
    workflow: dict,
    *,
    prompt: str,
    negative: str,
    width: int,
    height: int,
    seed: int,
    init_image: str | None = None,
    strength: float | None = None,
    mask_image: str | None = None,
) -> dict:
    nodes: dict[str, dict] = {}
    labels: dict[str, dict] = {}
    for raw in workflow.get("nodes") or []:
        data = raw.get("data") or {}
        if raw.get("type") != "invocation" or not data.get("type"):
            continue
        node = {
            "id": raw["id"],
            "type": data["type"],
            "is_intermediate": bool(data.get("isIntermediate", False)),
            "use_cache": bool(data.get("useCache", True)),
        }
        inputs = data.get("inputs") or {}
        for name, spec in inputs.items():
            if isinstance(spec, dict) and "value" in spec and spec["value"] is not None:
                node[name] = spec["value"]
        nodes[raw["id"]] = node
        labels[raw["id"]] = {k: str((v or {}).get("label", "")) for k, v in inputs.items() if isinstance(v, dict)}

    edges: list[dict] = []
    incoming: dict[tuple[str, str], str] = {}
    for edge in workflow.get("edges") or []:
        if edge.get("type") != "default":
            continue
        source, target = edge.get("source"), edge.get("target")
        sh, th = edge.get("sourceHandle"), edge.get("targetHandle")
        if not (source and target and sh and th) or source not in nodes or target not in nodes:
            continue
        edges.append(
            {"source": {"node_id": source, "field": sh}, "destination": {"node_id": target, "field": th}}
        )
        incoming[(target, th)] = source

    def set_input(node_id: str, field: str, value) -> None:
        source = incoming.get((node_id, field))
        if source and source in nodes and "value" in nodes[source]:
            nodes[source]["value"] = value
        elif source and source in nodes and nodes[source]["type"] in ("string", "rand_int", "integer", "float"):
            nodes[source]["value"] = value
        elif field in nodes[node_id]:
            nodes[node_id][field] = value
        else:
            nodes[node_id][field] = value

    compel = [nid for nid, node in nodes.items() if "compel_prompt" in node["type"]]
    prompt_done = False
    for nid in compel:
        label = labels.get(nid, {}).get("prompt", "").lower()
        is_negative = "negative" in label
        if is_negative:
            set_input(nid, "prompt", negative)
        else:
            set_input(nid, "prompt", prompt)
            prompt_done = True
        for field in ("original_width", "target_width"):
            if field in nodes[nid]:
                nodes[nid][field] = width
        for field in ("original_height", "target_height"):
            if field in nodes[nid]:
                nodes[nid][field] = height
    if not prompt_done:
        for nid, node in nodes.items():
            if "prompt" in node and node["type"] not in ("string", "string_join"):
                set_input(nid, "prompt", prompt)
                prompt_done = True
                break
    if not prompt_done:
        raise InvokeError(503, "stored workflow has no prompt input")

    for node in nodes.values():
        if "noise" in node["type"] or ("width" in node and "height" in node and "seed" in node):
            node["width"] = width
            node["height"] = height
        if node["type"] == "rand_int":
            node["value"] = seed
        elif "noise" in node["type"] and "seed" in node and ("noise", "seed") not in incoming:
            node["seed"] = seed

    if init_image:
        vae_id = next((nid for nid, n in nodes.items() if n["type"] == "vae_loader"), None)
        denoise_id = next((nid for nid, n in nodes.items() if n["type"] == "denoise_latents"), None)
        if not vae_id or not denoise_id:
            raise InvokeError(503, "stored workflow has no vae_loader/denoise_latents node for edits")
        nodes["bridge-i2l"] = {
            "id": "bridge-i2l",
            "type": "i2l",
            "is_intermediate": True,
            "use_cache": False,
            "image": {"image_name": init_image},
            "tiled": False,
            "fp32": False,
        }
        edges.append(
            {"source": {"node_id": vae_id, "field": "vae"}, "destination": {"node_id": "bridge-i2l", "field": "vae"}}
        )
        edges.append(
            {
                "source": {"node_id": "bridge-i2l", "field": "latents"},
                "destination": {"node_id": denoise_id, "field": "latents"},
            }
        )
        if mask_image:
            # Inpaint inside the mask: the mask node blends the untouched pixels
            # back in, so the denoise runs at full strength by default.
            nodes["bridge-mask"] = {
                "id": "bridge-mask",
                "type": "create_denoise_mask",
                "is_intermediate": True,
                "use_cache": False,
                "image": {"image_name": init_image},
                "mask": {"image_name": mask_image},
                "tiled": False,
                "fp32": False,
            }
            edges.append(
                {"source": {"node_id": vae_id, "field": "vae"}, "destination": {"node_id": "bridge-mask", "field": "vae"}}
            )
            edges.append(
                {
                    "source": {"node_id": "bridge-mask", "field": "denoise_mask"},
                    "destination": {"node_id": denoise_id, "field": "denoise_mask"},
                }
            )
        default_strength = 1.0 if mask_image else CFG.get("edit_strength", 0.55)
        use_strength = default_strength if strength is None else strength
        nodes[denoise_id]["denoising_start"] = round(min(max(1.0 - use_strength, 0.0), 1.0), 3)
        nodes[denoise_id]["denoising_end"] = 1

    fill_models(nodes)
    return {"id": f"openai-bridge-{uuid.uuid4()}", "nodes": nodes, "edges": edges}


# --------------------------------------------------------------------------
# multipart (images.edits upload, image upload to InvokeAI)


def parse_multipart(content_type: str, body: bytes) -> list[dict]:
    """Minimal multipart/form-data parser (stdlib email module)."""
    from email.parser import BytesParser
    from email.policy import HTTP

    message = BytesParser(policy=HTTP).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
    )
    if not message.is_multipart():
        raise ValueError("request is not multipart/form-data")
    parts: list[dict] = []
    for part in message.iter_parts():
        disposition = part.get("Content-Disposition", "")
        name = None
        for piece in disposition.split(";")[1:]:
            key, _, value = piece.strip().partition("=")
            if key == "name":
                name = value.strip('"')
        if not name:
            continue
        parts.append(
            {
                "name": name,
                "filename": part.get_filename(),
                "content_type": part.get_content_type(),
                "data": part.get_payload(decode=True) or b"",
            }
        )
    return parts


def multipart_field(parts: list[dict], *names: str) -> dict | None:
    for part in parts:
        if part["name"] in names:
            return part
    return None


def encode_multipart(
    field: str, filename: str, content_type: str, data: bytes, extra: dict[str, str] | None = None
) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + data + b"\r\n"
    for name, value in (extra or {}).items():
        body += (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n"
        ).encode("utf-8")
    body += f"--{boundary}--\r\n".encode("utf-8")
    return body, f"multipart/form-data; boundary={boundary}"


def invoke_upload(
    image: bytes,
    filename: str,
    content_type: str = "image/png",
    resize_to: tuple[int, int] | None = None,
    category: str = "user",
) -> str:
    """Uploads an image to the InvokeAI gallery and returns its image_name."""
    base = CFG["invoke_base"]
    if not base:
        raise InvokeError(503, "INVOKEAI_BASE_URL is not configured")
    extra = None
    if resize_to:
        extra = {"resize_to": json.dumps({"width": resize_to[0], "height": resize_to[1]})}
    body, header = encode_multipart("file", filename, content_type, image, extra)
    headers = {
        "Content-Type": header,
        "Accept": "application/json",
        "User-Agent": "openai-image-bridge",
    }
    token = CFG["invoke_token"]
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(
        base + f"/api/v1/images/upload?image_category={category}&is_intermediate=true",
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            dto = json.loads(resp.read())
    except urllib.error.HTTPError as err:
        detail = ""
        try:
            detail = err.read()[:400].decode("utf-8", "replace")
        except Exception:
            pass
        raise InvokeError(err.code, detail or f"InvokeAI upload answered HTTP {err.code}") from None
    except urllib.error.URLError as err:
        raise InvokeError(502, f"InvokeAI unreachable: {err.reason}") from None
    name = dto.get("image_name") if isinstance(dto, dict) else None
    if not name:
        raise InvokeError(502, "InvokeAI upload returned no image_name")
    return name


def image_dimensions(image: bytes) -> tuple[int, int] | None:
    """Width/height from a PNG or JPEG header, so edits keep the input size."""
    if image[:8] == b"\x89PNG\r\n\x1a\n" and len(image) >= 24:
        return int.from_bytes(image[16:20], "big"), int.from_bytes(image[20:24], "big")
    if image[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(image):
            if image[i] != 0xFF:
                i += 1
                continue
            marker = image[i + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                height = int.from_bytes(image[i + 5 : i + 7], "big")
                width = int.from_bytes(image[i + 7 : i + 9], "big")
                return width, height
            length = int.from_bytes(image[i + 2 : i + 4], "big")
            i += 2 + max(length, 2)
    if image[:4] == b"RIFF" and image[8:12] == b"WEBP" and len(image) >= 30:
        chunk = image[12:16]
        if chunk == b"VP8X":
            width = 1 + int.from_bytes(image[24:27], "little")
            height = 1 + int.from_bytes(image[27:30], "little")
            return width, height
    return None


def convert_mask(mask: bytes, width: int, height: int) -> bytes:
    """OpenAI mask (transparent where to edit) -> InvokeAI mask (white where to edit)."""
    try:
        from PIL import Image, ImageOps
        import io as _io

        with Image.open(_io.BytesIO(mask)) as im:
            im.load()
            # InvokeAI keeps what the mask marks white and redraws what it marks
            # black. OpenAI's mask (and Open WebUI's composite) is transparent
            # where the image must change, so the alpha channel is the keep mask.
            if "A" in im.getbands():
                editable = im.getchannel("A").convert("L")
            elif im.mode == "LA":
                editable = im.getchannel("L")
            else:
                editable = ImageOps.invert(im.convert("L"))
            if editable.size != (width, height):
                editable = editable.resize((width, height))
            feather = float(os.environ.get("BRIDGE_MASK_FEATHER", "6") or "0")
            if feather > 0:
                from PIL import ImageFilter

                editable = editable.filter(ImageFilter.GaussianBlur(feather))
            out = _io.BytesIO()
            editable.save(out, format="PNG")
            return out.getvalue()
    except Exception as err:
        raise ValueError(f"mask is not a valid image: {err}")


# --------------------------------------------------------------------------
# ComfyUI (FLUX Kontext) for instruction-based image edits


def comfy_request(method: str, path: str, body=None, raw=False, timeout: float = 60, base: str | None = None):
    base = (base or CFG["comfy_base"]).rstrip("/")
    headers = {"Accept": "application/json", "User-Agent": "openai-image-bridge"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
            return payload if raw else (json.loads(payload) if payload else None)
    except urllib.error.HTTPError as err:
        detail = ""
        try:
            detail = err.read()[:800].decode("utf-8", "replace")
        except Exception:
            pass
        raise InvokeError(err.code if err.code >= 500 else 502, detail or f"ComfyUI answered HTTP {err.code}") from None
    except urllib.error.URLError as err:
        raise InvokeError(502, f"ComfyUI unreachable: {err.reason}") from None
    except TimeoutError:
        raise InvokeError(504, "ComfyUI request timed out") from None
    except (OSError, http.client.HTTPException) as err:
        raise InvokeError(502, f"ComfyUI connection error: {err}") from None


def comfy_upload(image: bytes, filename: str, content_type: str, base=None) -> str:
    suffix = Path(filename).suffix.lower()
    filename = uuid.uuid4().hex + (suffix if suffix in (".png", ".jpg", ".jpeg", ".webp") else ".png")
    body, header = encode_multipart("image", filename, content_type, image, {"overwrite": "false"})
    req = urllib.request.Request(
        (base or CFG["comfy_base"]) + "/upload/image", data=body, headers={"Content-Type": header}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            dto = json.loads(resp.read())
    except urllib.error.HTTPError as err:
        raise InvokeError(502, f"ComfyUI upload answered HTTP {err.code}") from None
    except urllib.error.URLError as err:
        raise InvokeError(502, f"ComfyUI unreachable: {err.reason}") from None
    name = dto.get("name") if isinstance(dto, dict) else None
    if not name:
        raise InvokeError(502, "ComfyUI upload returned no file name")
    return name


def comfy_free() -> None:
    try:
        comfy_request("POST", "/free", {"unload_models": True, "free_memory": True}, timeout=15)
    except InvokeError:
        pass


_metrics_lock = threading.Lock()


def _metrics_read() -> dict:
    try:
        return json.loads(CFG["metrics_file"].read_text("utf-8"))
    except Exception:
        return {"jobs": []}


def record_job(kind: str, base: str, wait_s: float | None, run_s: float | None, ok: bool, gap_s: float | None = None, extra: dict | None = None) -> None:
    try:
        with _metrics_lock:
            data = _metrics_read()
            jobs = data.get("jobs", [])
            entry = {
                "ts": round(time.time(), 1),
                "kind": kind,
                "base": base,
                "wait_s": None if wait_s is None else round(wait_s, 1),
                "run_s": None if run_s is None else round(run_s, 1),
                "gap_s": None if gap_s is None else round(gap_s, 1),
                "ok": bool(ok),
            }
            if extra:
                entry.update(extra)
            jobs.append(entry)
            data["jobs"] = jobs[-200:]
            CFG["metrics_file"].parent.mkdir(parents=True, exist_ok=True)
            tmp = CFG["metrics_file"].with_suffix(".tmp")
            tmp.write_text(json.dumps(data), "utf-8")
            tmp.replace(CFG["metrics_file"])
    except Exception:
        log.exception("metrics write failed")


def metrics_summary() -> dict:
    jobs = _metrics_read().get("jobs", [])[-30:]
    waits = [j["wait_s"] for j in jobs if j.get("wait_s") is not None]
    runs = [j["run_s"] for j in jobs if j.get("run_s") is not None]
    ok = [j for j in jobs if j.get("ok")]
    return {
        "samples": len(jobs),
        "ok_rate": round(len(ok) / len(jobs), 2) if jobs else None,
        "avg_slot_wait_s": round(sum(waits) / len(waits), 1) if waits else None,
        "max_slot_wait_s": round(max(waits), 1) if waits else None,
        "avg_run_s": round(sum(runs) / len(runs), 1) if runs else None,
    }


def _queue_depth(base: str) -> int:
    try:
        q = comfy_request("GET", "/api/queue", timeout=3, base=base)
        return len(q.get("queue_running", [])) + len(q.get("queue_pending", []))
    except Exception:
        return 99


def select_moss_base(kind: str) -> str:
    """Pick the MOSS ComfyUI base with the lowest estimated completion time.

    Score = queue depth * rolling run time + rolling slot wait. With a single
    configured base this costs nothing (no probing).
    """
    bases = CFG.get("moss_comfy_bases") or ([CFG["moss_base"]] if CFG.get("moss_base") else [])
    if not bases:
        raise InvokeError(503, "no MOSS ComfyUI base configured")
    if len(bases) == 1:
        return bases[0]
    jobs = _metrics_read().get("jobs", [])
    best = None
    for b in bases:
        mine = [j for j in jobs if j.get("base") == b][-20:]
        waits = [j["wait_s"] for j in mine if j.get("wait_s") is not None]
        runs = [j["run_s"] for j in mine if j.get("run_s") is not None]
        avg_wait = sum(waits) / len(waits) if waits else 60.0
        avg_run = sum(runs) / len(runs) if runs else 60.0
        score = _queue_depth(b) * avg_run + avg_wait
        if best is None or score < best[0]:
            best = (score, b)
    log.info("moss instance pick kind=%s base=%s", kind, best[1])
    return best[1]


_STATE_ORDER = {"QUEUED": 0, "RUNNING": 1, "INITIALIZING": 1, "GPU_WAIT": 1,
                "SAMPLING": 2, "DECODING": 3, "COMPLETED": 4, "FAILED": 4}


_TERMINAL_STATES = ("COMPLETED", "FAILED")
_job_locks: dict[str, threading.Lock] = {}
_job_locks_guard = threading.Lock()


def _job_lock(pid: str) -> threading.Lock:
    with _job_locks_guard:
        lk = _job_locks.get(str(pid))
        if lk is None:
            lk = threading.Lock()
            _job_locks[str(pid)] = lk
        return lk


def _state_path(pid: str) -> Path:
    # persisted state files use the FULL prompt ID (no truncation)
    return CFG["metrics_file"].parent / "jobs" / (str(pid) + ".json")


def _job_state_update(pid: str, kind: str, **fields) -> None:
    """Merge-update persisted job state.

    - terminal states (COMPLETED/FAILED) are immutable
    - SAMPLING/DECODING are never downgraded to RUNNING/QUEUED
    - GPU_WAIT is a separate flag (phase stays e.g. RUNNING)
    - concurrent WS/REST updates are serialised per job
    - exceptions are logged, never swallowed
    """
    try:
        with _job_lock(pid):
            path = _state_path(pid)
            cur = {}
            try:
                cur = json.loads(path.read_text("utf-8"))
            except FileNotFoundError:
                cur = {}
            except Exception as err:
                log.warning("state read failed for %s: %s", str(pid)[:8], err)
            prev_state = cur.get("state")
            if prev_state in _TERMINAL_STATES:
                return
            new_state = fields.get("state")
            if new_state in _STATE_ORDER and prev_state in _STATE_ORDER:
                if new_state != prev_state and _STATE_ORDER[new_state] < _STATE_ORDER[prev_state] \
                        and prev_state in ("SAMPLING", "DECODING"):
                    fields.pop("state", None)
            if fields.get("gpu_wait") is None:
                fields.pop("gpu_wait", None)
            merged = dict(cur)
            merged.update({k: v for k, v in fields.items() if v is not None})
            merged.update({"pid": pid, "kind": kind, "ts": round(time.time(), 1)})
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(merged), "utf-8")
            tmp.replace(path)
    except Exception:
        log.exception("job_state_update failed for %s", str(pid)[:8])


def _job_state_write(pid: str, kind: str, state: dict) -> None:
    _job_state_update(pid, kind, **state)


def comfy_run(wf: dict, base: str | None = None, timeout: float | None = None, kind: str = "image") -> bytes:
    """Submit once and wait for the result.

    Monitoring: WebSocket (same client_id as the POST, connected BEFORE /prompt) is the
    primary source for RUNNING/SAMPLING/DECODING/node/step; /api/queue + /api/history are
    the REST fallback and terminal authority. Persisted state is merge-updated and never
    downgraded (SAMPLING/DECODING/terminal stay).
    """
    base = (base or CFG["comfy_base"]).rstrip("/")
    cid = getattr(_ctx, "client_id", None) or uuid.uuid4().hex
    types = {str(k): (v or {}).get("class_type") for k, v in wf.items()}
    t_submit = time.time()
    t_submit_m = None            # set right before POST /prompt (queue-clock start)
    ws_connect_ms = 0.0
    prof = {"ws_events": False, "exec_start_m": None, "node_ms": {}, "progress": [], "cached_nodes": [],
            "cur_node": None, "cur_start": None, "exec_end_m": None, "ks_start": None, "ks_end": None,
            "ksampler_ids": {nid for nid, ct in types.items() if ct == "KSampler"}}
    _t_ws0 = time.monotonic()
    deadline = t_submit + (timeout or CFG["timeout"])
    stop = threading.Event()
    ws = None
    try:
        from websockets.sync.client import connect as ws_connect
        ws = ws_connect(base.replace("https://", "wss://").replace("http://", "ws://") + "/ws?clientId=" + cid,
                        open_timeout=5, max_size=None, ping_interval=20, close_timeout=2)
        ws_connect_ms = (time.monotonic() - _t_ws0) * 1000.0
    except Exception as err:
        log.info("ws connect failed (%s); using REST fallback", err)
        ws = None

    finished = threading.Event()
    pid_holder = {"pid": None}

    def ws_loop() -> None:
        try:
            while not stop.is_set():
                try:
                    raw = ws.recv(timeout=1.0)
                except TimeoutError:
                    continue
                except Exception as err:
                    log.info("ws monitor %s ended: %s", str(pid_holder.get("pid"))[:8], err)
                    break
                if isinstance(raw, bytes):
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                d = msg.get("data") or {}
                pid = pid_holder["pid"]
                if not pid or str(d.get("prompt_id", "")) != str(pid):
                    continue
                mt = msg.get("type")
                prof["ws_events"] = True
                if mt == "execution_start":
                    prof["exec_start_m"] = time.monotonic()
                elif mt == "execution_cached":
                    prof["cached_nodes"] = list(d.get("nodes") or [])
                if mt in ("execution_start", "execution_cached"):
                    _job_state_update(pid, kind, state="INITIALIZING", gpu_wait=False)
                elif mt == "executing":
                    nid = d.get("node")
                    if nid is not None:
                        now_m = time.monotonic()
                        if prof["cur_node"] is not None and prof["cur_start"] is not None:
                            prof["node_ms"][prof["cur_node"]] = prof["node_ms"].get(prof["cur_node"], 0.0) + (now_m - prof["cur_start"]) * 1000.0
                        prof["cur_node"] = str(nid)
                        prof["cur_start"] = now_m
                        nt = types.get(str(nid))
                        if nt == "KSampler":
                            prof["ks_start"] = now_m
                        upd = {"node": str(nid), "node_type": nt, "gpu_wait": False}
                        upd["state"] = "DECODING" if nt == "VAEDecode" else "INITIALIZING"
                        _job_state_update(pid, kind, **upd)
                elif mt == "progress":
                    prof["progress"].append({"node": str(d.get("node")), "value": d.get("value"),
                                             "max": d.get("max"), "t": time.monotonic()})
                    _job_state_update(pid, kind, state="SAMPLING", gpu_wait=False,
                                      node=str(d.get("node")) if d.get("node") is not None else None,
                                      step=d.get("value"), max_step=d.get("max"))
                elif mt == "executed":
                    nid = str(d.get("node")) if d.get("node") is not None else None
                    if nid is not None and prof["cur_node"] == nid and prof["cur_start"] is not None:
                        prof["node_ms"][nid] = prof["node_ms"].get(nid, 0.0) + (time.monotonic() - prof["cur_start"]) * 1000.0
                        if types.get(nid) == "KSampler":
                            prof["ks_end"] = time.monotonic()
                        prof["cur_node"] = None; prof["cur_start"] = None
                    _job_state_update(pid, kind, node=nid, node_type=types.get(nid or ""))
                elif mt in ("execution_success", "execution_error", "execution_interrupted"):
                    if prof["cur_node"] is not None and prof["cur_start"] is not None:
                        prof["node_ms"][prof["cur_node"]] = prof["node_ms"].get(prof["cur_node"], 0.0) + (time.monotonic() - prof["cur_start"]) * 1000.0
                        if types.get(prof["cur_node"]) == "KSampler":
                            prof["ks_end"] = time.monotonic()
                    prof["exec_end_m"] = time.monotonic()
                    finished.set()
                    _job_state_update(pid, kind, state="COMPLETED" if mt == "execution_success" else "FAILED")
                    return
        except Exception:
            log.exception("ws monitor loop failed")
            return

    th = None
    try:
        t_submit_m = time.monotonic()
        t_post0 = time.monotonic()
        queued = comfy_request("POST", "/prompt", {"prompt": wf, "client_id": cid}, timeout=60, base=base)
        submit_ms = (time.monotonic() - t_post0) * 1000.0
        pid = queued.get("prompt_id") if isinstance(queued, dict) else None
        if not pid:
            raise InvokeError(502, "ComfyUI did not queue the workflow")
        pid_holder["pid"] = pid
        _job_state_update(pid, kind, state="QUEUED", submitted=round(t_submit, 1), node=None, node_type=None,
                          step=None, max_step=None, pid_full=pid)
        if ws is not None:
            th = threading.Thread(target=ws_loop, daemon=True)
            th.start()
        while True:
            try:
                hist = comfy_request("GET", f"/history/{pid}", timeout=30, base=base)
            except InvokeError:
                hist = None
            if isinstance(hist, dict) and pid in hist:
                entry = hist[pid]
                status = entry.get("status", {})
                t_done = time.time()
                if status.get("status_str") == "error":
                    _job_state_update(pid, kind, state="FAILED", done=round(t_done, 1))
                    record_job(kind, base, None, t_done - t_submit, False)
                    raise InvokeError(502, "ComfyUI execution failed: " + json.dumps(status)[:500])
                for out in (entry.get("outputs") or {}).values():
                    for img in out.get("images", []):
                        query = urllib.parse.urlencode(
                            {"filename": img.get("filename", ""), "subfolder": img.get("subfolder", ""),
                             "type": img.get("type", "output")})
                        t_dl = time.monotonic()
                        data = comfy_request("GET", "/view?" + query, raw=True, timeout=120, base=base)
                        dl_ms = round((time.monotonic() - t_dl) * 1000.0, 1)
                        # ---- profiler summary (WS/event based, None where unavailable)
                        try:
                            bytype = {}
                            for nid_, ms_ in prof["node_ms"].items():
                                ntp = types.get(nid_) or nid_
                                bytype[ntp] = round(bytype.get(ntp, 0.0) + ms_, 1)
                            es = prof["exec_start_m"]
                            ee = prof["exec_end_m"] or time.monotonic()
                            samp = _sampling_summary(prof["progress"], prof["ksampler_ids"], prof["ks_start"])
                            wfmeta = _workflow_meta(wf)
                            _ctx.profile = {
                                "ws_events": bool(prof["ws_events"]),
                                "ws_connect_ms": round(ws_connect_ms, 1),
                                "submit_ms": round(submit_ms, 1),
                                "queue_wait_ms": round((es - t_submit_m) * 1000.0, 1) if (es and t_submit_m) else None,
                                "exec_total_ms": round((ee - es) * 1000.0, 1) if es else None,
                                "node_ms": bytype,
                                "cached_nodes": prof["cached_nodes"],
                                "sampling_ms": bytype.get("KSampler"),
                                "ksampler_started": prof["ks_start"] is not None,
                                "first_progress_latency_ms": samp["first_progress_latency_ms"],
                                "sampling_steps_ms": samp["sampling_steps_ms"],
                                "sampling_steps_values": samp["sampling_steps_values"],
                                "sampling_step_stats": samp["sampling_step_stats"],
                                "progress_events": samp["progress_events"],
                                "progress_duplicates": samp["progress_duplicates"],
                                "progress_out_of_order": samp["progress_out_of_order"],
                                "text_encoding_ms": bytype.get("CLIPTextEncode"),
                                "loader_node_ms": round(sum(v for k_, v in bytype.items() if "Loader" in str(k_)) or 0.0, 1),
                                "vae_decoding_ms": bytype.get("VAEDecode"),
                                "download_ms": dl_ms,
                                "workflow": wfmeta,
                            }
                        except Exception:
                            log.exception("profiler finalize")
                            _ctx.profile = {"ws_events": False}
                        _ctx.profile = _ctx.profile or {}
                        _job_state_update(pid, kind, state="COMPLETED", done=round(t_done, 1))
                        _pf = getattr(_ctx, "profile", None) or {}
                        _ex = {"exec_s": round((_pf.get("exec_total_ms") or 0) / 1000.0, 1) if _pf.get("exec_total_ms") else None,
                               "model": (_pf.get("workflow") or {}).get("model"),
                               "steps": (_pf.get("workflow") or {}).get("steps")}
                        record_job(kind, base, None, round(t_done - t_submit, 1), True, extra=_ex)
                        log.info("job %s done: %s in %ss", str(pid)[:8], kind, round(t_done - t_submit, 1))
                        return data
            if time.time() > deadline:
                _job_state_update(pid, kind, state="FAILED")
                record_job(kind, base, None, None, False)
                raise InvokeError(504, "timed out waiting for ComfyUI")
            if th is not None and th.is_alive() and not finished.is_set():
                finished.wait(5)
                continue
            if finished.is_set():
                # ComfyUI can emit completion just before the history entry is visible.
                time.sleep(0.1)
                continue
            # REST fallback for queue state (explicit pending/running; never downgrades)
            try:
                q = comfy_request("GET", "/api/queue", timeout=10, base=base)
                if any(str(x[1]) == pid for x in q.get("queue_pending", [])):
                    _job_state_update(pid, kind, state="QUEUED")
                elif any(str(x[1]) == pid for x in q.get("queue_running", [])):
                    cur_state = None
                    try:
                        cur_state = json.loads(_state_path(pid).read_text("utf-8")).get("state")
                    except Exception:
                        pass
                    _job_state_update(pid, kind, state="RUNNING",
                                      gpu_wait=cur_state in (None, "QUEUED", "RUNNING"))
            except InvokeError:
                pass
            finished.wait(1.0)
    finally:
        stop.set()
        try:
            if ws is not None:
                ws.close()
        except Exception:
            pass
        if th is not None:
            th.join(timeout=2)


def comfy_edit(prompt: str, image_name: str, seed: int) -> bytes:
    wf = json.loads(CFG["comfy_workflow"].read_text("utf-8"))
    for node in wf.values():
        ct = node.get("class_type")
        if ct == "LoadImage":
            node["inputs"]["image"] = image_name
        elif ct == "CLIPTextEncode" and node["inputs"].get("text"):
            node["inputs"]["text"] = prompt
        elif ct == "KSampler":
            node["inputs"]["seed"] = int(seed)
            node["inputs"]["steps"] = CFG["comfy_steps"]
    return comfy_run(wf, kind="edit")


def comfy_t2i(prompt: str, width: int, height: int, seed: int) -> bytes:
    wf = json.loads(CFG["comfy_t2i_workflow"].read_text("utf-8"))
    for node in wf.values():
        ct = node.get("class_type")
        if ct == "CLIPTextEncode" and node["inputs"].get("text"):
            node["inputs"]["text"] = prompt
        elif ct == "EmptySD3LatentImage":
            node["inputs"]["width"] = width
            node["inputs"]["height"] = height
        elif ct == "FluxGuidance":
            node["inputs"]["guidance"] = CFG["comfy_t2i_guidance"]
        elif ct == "KSampler":
            node["inputs"]["seed"] = int(seed)
            node["inputs"]["steps"] = CFG["comfy_t2i_steps"]
    return comfy_run(wf, kind="t2i")


def moss_edit(prompt: str, negative: str, image_name: str, seed: int, base=None, *, adapter=None) -> bytes:
    wf = json.loads(CFG["moss_edit_workflow"].read_text("utf-8"))
    for node in wf.values():
        ct = node.get("class_type")
        if ct == "LoadImage":
            node["inputs"]["image"] = image_name
        elif ct == "LoraLoaderModelOnly":
            node["inputs"]["lora_name"] = CFG["moss_edit_lora"]
            node["inputs"]["strength_model"] = CFG["moss_edit_lora_strength"] if adapter is None else adapter
        elif ct == "TextEncodeMOSSImageEdit":
            node["inputs"]["prompt"] = prompt if node["inputs"].get("prompt") else negative
        elif ct == "KSampler":
            node["inputs"]["seed"] = int(seed)
            node["inputs"]["steps"] = CFG["moss_edit_steps"]
            node["inputs"]["cfg"] = CFG["moss_edit_cfg"]
    base = base or select_moss_base("edit")
    return comfy_run(wf, base=base, timeout=CFG["moss_edit_timeout"], kind="edit")


def derive_mask_texts(prompt: str) -> list[str]:
    """Extract the object phrase(s) to segment from the ORIGINAL image.

    Key phrases: "instead of X" (new X instead of old X), "change/replace X to/with Y",
    "replace only the visible X", "change the X into Y".
    """
    import re as _re
    out: list[str] = []
    pats = (
        r"instead of (?:the |a |an |her |his )?(.{3,60}?)(?:[,.;]|$)",
        r"(?:replace|change|swap|convert|turn)\s+(?:only\s+)?(?:the |a |an |her |his )?(?:visible\s+)?(?:[a-z-]+\s+){0,2}?(.{3,60}?)\s+(?:to|into|with|for)\b",
        r"(?:replace|change|swap|convert|turn)\s+(?:only\s+)?(?:the |a |an |her |his )?(?:visible\s+)?(.{3,60}?)(?:[,.]|$)",
    )
    for pat in pats:
        for m in _re.finditer(pat, prompt, flags=_re.IGNORECASE):
            cand = m.group(1).strip(" .")
            if cand and cand.lower() not in [c.lower() for c in out]:
                out.append(cand)
        if out:
            break
    cleaned = []
    for c in out:
        c = _clean_mask_phrase(c)
        if c and c.lower() not in [x.lower() for x in cleaned]:
            cleaned.append(c)
    return cleaned[:2]


def _clean_mask_phrase(s: str) -> str:
    import re as _re
    s = _re.sub(r"\([^)]*\)", "", s or "")
    parts = _re.split(r"\b(?:the\s+(?:wo)?man|a\s+woman|the\s+person|she|he|who|that|which|is|are|was|were|being|worn|wearing)\b",
                     s, maxsplit=1, flags=_re.IGNORECASE)
    return parts[0].strip(" .,;:")


def sam_mask(image_bytes: bytes, box) -> bytes | None:
    url = CFG.get("mask_service_url", "").strip()
    if not url:
        return None
    base = url.rstrip("/")
    try:
        import hashlib
        key = hashlib.sha1(b"v3|sam-vit-base|" + image_bytes + b"|" + ",".join(str(int(v)) for v in box).encode()).hexdigest()[:20]
        cache = CFG["metrics_file"].parent / "masks" / ("sam_" + key + ".png")
        if cache.is_file():
            return cache.read_bytes()
    except Exception:
        cache = None
    try:
        body = json.dumps({"image_b64": base64.b64encode(image_bytes).decode(), "box": [int(v) for v in box]}).encode()
        req = urllib.request.Request(base + "/sam", data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=300) as r:
            dto = json.loads(r.read())
        png = base64.b64decode(dto["mask_b64"])
        try:
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(".tmp")
                tmp.write_bytes(png)
                tmp.replace(cache)
        except Exception:
            pass
        return png
    except Exception as err:
        log.warning("sam mask service failed: %s", err)
        return None


def _bbox16(mask_pil, img_w: int, img_h: int, threshold: int = 128, margin_frac: float = 0.10, min_margin: int = 16):
    bb = mask_pil.point(lambda v: 255 if v >= threshold else 0).getbbox()
    if not bb:
        return None
    x1, y1, x2, y2 = bb
    mx = max(min_margin, int((x2 - x1) * margin_frac))
    my = max(min_margin, int((y2 - y1) * margin_frac))
    x1 = max(0, x1 - mx); y1 = max(0, y1 - my); x2 = min(img_w, x2 + mx); y2 = min(img_h, y2 + my)
    # Retain edge pixels even when the image is not divisible by 16.
    def bounds(lo, hi, limit):
        size = min(limit, ((hi - lo + 15) // 16) * 16)
        start = min(lo, limit - size)
        return start, start + size
    x1, x2 = bounds(x1, x2, img_w)
    y1, y2 = bounds(y1, y2, img_h)
    return x1, y1, x2, y2


def flux_fill_edit(prompt: str, image_name: str, seed: int, steps: int | None = None, profile="quality", *, model=None, adapter=None) -> bytes:
    """Genuine masked inpainting with FLUX.1-Fill-dev (mask = alpha channel of the uploaded PNG)."""
    wf = json.loads(CFG["fill_workflow"].read_text("utf-8"))
    for node in wf.values():
        ct = node.get("class_type")
        if ct == "LoadImage":
            node["inputs"]["image"] = image_name
        elif ct == "CLIPTextEncode" and node["inputs"].get("text"):
            node["inputs"]["text"] = prompt
        elif ct == "UnetLoaderGGUF" and (model or CFG["fill_models"][profile]):
            node["inputs"]["unet_name"] = model or CFG["fill_models"][profile]
        elif ct == "FluxGuidance":
            node["inputs"]["guidance"] = CFG["fill_guidance"]
        elif ct == "KSampler":
            node["inputs"]["seed"] = int(seed)
            node["inputs"]["steps"] = int(steps or CFG["fill_steps"])
    lora, strength = adapter if adapter is not None else CFG["fill_loras"][profile]
    if lora and strength:
        sampler = next(node for node in wf.values() if node["class_type"] == "KSampler")
        wf["fill_adapter"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": sampler["inputs"]["model"], "lora_name": lora, "strength_model": strength}}
        sampler["inputs"]["model"] = ["fill_adapter", 0]
    return comfy_run(wf, base=CFG["moss_base"], timeout=CFG["fill_timeout"], kind="fill")


def inward_alpha(mask_crop_bin, erode: int = 5, blur: float = 2.0):
    """Feathered alpha clamped to the binary mask (never extends outside the garment)."""
    import numpy as np
    from PIL import Image, ImageFilter
    a = mask_crop_bin.filter(ImageFilter.MinFilter(erode)).filter(ImageFilter.GaussianBlur(blur))
    aa = np.asarray(a, dtype=np.float32) / 255.0
    mb = (np.asarray(mask_crop_bin) > 128).astype(np.float32)
    aa = np.minimum(aa, mb)
    return Image.fromarray((aa * 255).astype(np.uint8))


_EDIT_VERBS = ("replace", "change", "swap", "convert", "turn", "remove", "delete", "add ", "edit this",
               "keep everything", "keep the rest", "keep the same", "make the")


def to_fill_prompt(prompt: str) -> str:
    """Convert an editing instruction into a positive visual description for FLUX Fill.

    FLUX Fill responds to a description of the desired content, not to imperative edit
    instructions. Geometry is preserved by the mask, so instructions like "keep everything
    identical" are dropped. Already-descriptive prompts pass through unchanged.
    """
    import re as _re
    raw = (prompt or "").strip()
    low = raw.lower()
    if not any(v in low for v in _EDIT_VERBS):
        return raw
    # cut clauses that talk about preserving the rest
    body = _re.split(r"[;]|\bkeep (?:everything|the rest|the same|all)\b", raw, maxsplit=1, flags=_re.IGNORECASE)[0]
    m = _re.search(r"\b(?:replace|change|swap|convert|turn|make)\b[^.;]*?\b(?:with|into|to)\s+(.+)$",
                   body, flags=_re.IGNORECASE)
    if not m:
        return raw
    desc = m.group(1).strip(" .,;")
    # parentheses -> comma list:  "jeans (medium wash, fitted)" -> "jeans, medium wash, fitted"
    desc = _re.sub(r"\s*\(([^)]*)\)", lambda mm: ", " + mm.group(1), desc)
    desc = _re.sub(r"\s+", " ", desc).strip(" ,.;")
    if not desc:
        return raw
    if not _re.match(r"^(?:a |an |the )?(?:photo|photograph|photorealistic|realistic|close-up)", desc, flags=_re.IGNORECASE):
        desc = "photorealistic " + desc
    return desc


def variant_seed(seed, index):
    return random.randint(0, SEED_MAX) if seed is None else (seed + index) & SEED_MAX


def segment_mask(original, texts):
    import hashlib
    url = CFG["mask_service_url"].rstrip("/")
    if not url:
        raise InvokeError(503, "Mask service is not configured")
    key = hashlib.sha256(b"segment-v1" + json.dumps(texts).encode() + original).hexdigest()
    path = CFG["metrics_file"].parent / "masks" / (key + ".png")
    if path.exists():
        _ctx.seg_timings = {"mask_cache": "hit"}
        return path.read_bytes()
    body = json.dumps({"image_b64": base64.b64encode(original).decode(), "texts": texts}).encode()
    req = urllib.request.Request(url + "/segment", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=420) as response:
            result = json.load(response)
        _ctx.seg_timings = {"mask_cache": "miss", **(result.get("timings") or {})}
        if not result.get("refined"):
            # Older mask servers treat unknown routes as CLIPSeg.
            from PIL import Image
            import io
            rough = Image.open(io.BytesIO(base64.b64decode(result["mask_b64"]))).convert("L")
            box = rough.point(lambda v: 255 if v >= 90 else 0).getbbox()
            if not box:
                return None
            mask = sam_mask(original, box)
            if not mask:
                raise InvokeError(503, "SAM refinement failed")
        else:
            mask = base64.b64decode(result["mask_b64"], validate=True)
    except (OSError, ValueError, KeyError) as err:
        raise InvokeError(503, "Segmentation service failed") from err
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix("." + uuid.uuid4().hex)
        tmp.write_bytes(mask)
        tmp.replace(path)
    except OSError:
        log.warning("Could not cache segmentation")
    return mask


def fill_size(size, budget):
    w, h = size
    scale = min(1.0, (max(256, budget) / (w * h)) ** 0.5)
    x, y = (max(16, int(side * scale) // 16 * 16) for side in size)
    if x * y > budget:
        if x >= y:
            x = max(16, budget // (16 * y) * 16)
        else:
            y = max(16, budget // (16 * x) * 16)
    return x, y


def localized_edits(image_bytes, prompt, negative, seed, n, tag, seg_prompt, manual, profile, *, studio=None):
    import io
    from PIL import Image, ImageChops, ImageFilter, ImageOps

    start = time.monotonic()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    debug = CFG["debug_artifacts"] in ("1", "true", "all", "always")
    folder = CFG["metrics_file"].parent / "debug" / tag
    if debug:
        folder.mkdir(parents=True, exist_ok=True)
        im.save(folder / "original.png")

    def png(image):
        buf = io.BytesIO()
        image.save(buf, format="PNG", compress_level=2)
        return buf.getvalue()

    mask = None
    if manual:
        try:
            supplied = ImageOps.exif_transpose(Image.open(io.BytesIO(manual)))
            if supplied.size != im.size or ("A" not in supplied.getbands() and "transparency" not in supplied.info):
                raise InvokeError(400, "Provide an alpha mask matching the oriented image size")
            mask = ImageOps.invert(supplied.convert("RGBA").getchannel("A"))
        except (ValueError, OSError) as err:
            raise InvokeError(400, "Invalid mask") from err
    elif CFG["auto_mask"]:
        texts = [seg_prompt.strip()] if seg_prompt.strip() else derive_mask_texts(prompt)
        if texts:
            data = segment_mask(png(im), texts)
            if data:
                mask = Image.open(io.BytesIO(data)).convert("L")
                if mask.size != im.size:
                    raise InvokeError(502, "Segmentation dimensions do not match")
                if re.search(r"\b(baggy|loose|oversized|oversize|wide|relaxed|flared|pleated|slouchy)\b", prompt, re.I):
                    mask = mask.filter(ImageFilter.MaxFilter(21))
    if mask is not None:
        mask = mask.point(lambda v: 255 if v >= 128 else 0)
    box = _bbox16(mask, *im.size) if mask is not None else None
    if not box and (manual or studio or not CFG["allow_full"]):
        raise InvokeError(422, "No editable region. Supply a transparent mask or segmentation_prompt.")
    segmented = time.monotonic()
    backend = studio["backend"] if studio else CFG["edit_backend"]
    fill = bool(box and backend == "fluxfill")
    options = studio["options"] if studio else {}
    steps = studio["steps"] if studio else CFG["presets"][profile]
    base = CFG["moss_base"] if fill else select_moss_base("edit")
    crop = im.crop(box) if box else im
    upload = crop
    if box:
        region = mask.crop(box)
        alpha = region if manual else inward_alpha(region)
        if not alpha.getbbox():
            alpha = region
        if debug:
            mask.save(folder / "segmentation_mask.png")
            crop.save(folder / "cropped_input.png")
        if fill:
            size = fill_size(crop.size, studio["pixels"] if studio else CFG["budgets"][profile])
            upload = crop.resize(size, Image.Resampling.LANCZOS)
            scaled = region.resize(size, Image.Resampling.NEAREST)
            if not scaled.getbbox():
                raise InvokeError(422, "Mask too small for selected resolution")
            upload.putalpha(ImageOps.invert(scaled))
    name = comfy_upload(png(upload), "input.png", "image/png", base=base)
    ready = time.monotonic()
    images = []
    for i in range(n):
        actual_seed = variant_seed(seed, i)
        before = time.monotonic()
        if fill:
            raw = flux_fill_edit(prompt if studio else to_fill_prompt(prompt), name, actual_seed, steps, profile, **options)
        else:
            raw = moss_edit(prompt, negative, name, actual_seed, base=base, **options)
        received = time.monotonic()
        gen = Image.open(io.BytesIO(raw)).convert("RGB")
        if gen.size != crop.size:
            gen = gen.resize(crop.size, Image.Resampling.LANCZOS)
        final = gen
        if box:
            comp = Image.composite(gen, crop, alpha)
            diff = ImageChops.difference(comp, crop)
            if Image.composite(diff, Image.new("RGB", crop.size), ImageOps.invert(region)).getbbox():
                raise InvokeError(500, "Outside-mask verification failed")
            final = im.copy()
            final.paste(comp, box)
        result = png(final)
        images.append(result)
        if debug:
            (folder / f"{i}_raw.png").write_bytes(raw)
            (folder / f"{i}_final.png").write_bytes(result)
            ImageChops.difference(im, final).save(folder / f"{i}_difference.png")
        end = time.monotonic()
        pr = getattr(_ctx, "profile", None) or {}
        sg = getattr(_ctx, "seg_timings", None) or {}
        mname = (options.get("model") or fill_model_name(profile) if fill else "MOSS-Image-SFT-int8")
        def _ms(v):
            return round(v * 1000.0, 1) if isinstance(v, (int, float)) else None
        log.info("edit_metrics %s", json.dumps({
            "tag": tag, "variant": i, "seed": actual_seed, "profile": studio["profile"] if studio else profile,
            "backend": "fluxfill" if fill else "moss", "upload_size": upload.size,
            "orig_resolution": list(im.size), "crop_resolution": list(crop.size),
            "inference_resolution": list(upload.size),
            "steps": steps if fill else CFG["moss_edit_steps"],
            "model": mname, "quantization": _quant_of(mname),
            "sampler": (pr.get("workflow") or {}).get("sampler"),
            "scheduler": (pr.get("workflow") or {}).get("scheduler"),
            "cfg": (pr.get("workflow") or {}).get("cfg"),
            "guidance": (pr.get("workflow") or {}).get("guidance"),
            "adapter": options.get("adapter", CFG["fill_loras"][profile]) if fill else [CFG["moss_edit_lora"], options.get("adapter", CFG["moss_edit_lora_strength"])],
            "outside_changed": 0 if box else None,
            "mask_source": "manual" if manual else ("auto" if mask is not None else None),
            "mask_cache": sg.get("mask_cache"),
            "emb_cache": sg.get("emb_cache"),
            "clipseg_ms": _ms(sg.get("clipseg_s")),
            "sam_embedding_ms": _ms(sg.get("sam_embed_s")),
            "sam_decode_ms": _ms(sg.get("sam_decode_s")),
            "ws_events": pr.get("ws_events"),
            "ws_connect_ms": pr.get("ws_connect_ms"),
            "submit_ms": pr.get("submit_ms"),
            "queue_wait_ms": pr.get("queue_wait_ms"),
            "exec_total_ms": pr.get("exec_total_ms"),
            "node_ms": pr.get("node_ms"),
            "sampling_ms": pr.get("sampling_ms"),
            "ksampler_started": pr.get("ksampler_started"),
            "first_progress_latency_ms": pr.get("first_progress_latency_ms"),
            "sampling_steps": pr.get("sampling_steps_ms"),
            "sampling_steps_values": pr.get("sampling_steps_values"),
            "sampling_step_stats": pr.get("sampling_step_stats"),
            "progress_events": pr.get("progress_events"),
            "progress_duplicates": pr.get("progress_duplicates"),
            "progress_out_of_order": pr.get("progress_out_of_order"),
            "text_encoding_ms": pr.get("text_encoding_ms"),
            "loader_node_ms": pr.get("loader_node_ms"),
            "vae_decoding_ms": pr.get("vae_decoding_ms"),
            "download_ms": pr.get("download_ms"),
            "cached_nodes": pr.get("cached_nodes"),
            "mask_and_decode_ms": round((segmented-start)*1000) if not i else 0,
            "prepare_upload_ms": round((ready-segmented)*1000) if not i else 0,
            "comfy_ms": round((received-before)*1000),
            "composite_output_ms": round((end-received)*1000),
            "total_ms": round((end-start)*1000),
            "elapsed_ms": round((end-start)*1000),
        }))
    return images


def moss_t2i(prompt: str, negative: str, width: int, height: int, seed: int, *, adapter=None) -> bytes:
    wf = json.loads(CFG["moss_workflow"].read_text("utf-8"))
    for node in wf.values():
        ct = node.get("class_type")
        if ct == "CLIPTextEncode":
            if node["inputs"].get("text"):
                node["inputs"]["text"] = prompt
            else:
                node["inputs"]["text"] = negative
        elif ct == "EmptyFlux2LatentImage":
            node["inputs"]["width"] = width
            node["inputs"]["height"] = height
        elif ct == "LoraLoaderModelOnly":
            node["inputs"]["strength_model"] = CFG["moss_lora_strength"] if adapter is None else adapter
        elif ct == "KSampler":
            node["inputs"]["seed"] = int(seed)
            node["inputs"]["steps"] = CFG["moss_steps"]
            node["inputs"]["cfg"] = CFG["moss_cfg"]
    base = select_moss_base("t2i")
    return comfy_run(wf, base=base, timeout=CFG["moss_timeout"], kind="t2i")


# --------------------------------------------------------------------------
# queue handling


def _find_image_name(value) -> str | None:
    if isinstance(value, dict):
        if isinstance(value.get("image_name"), str):
            return value["image_name"]
        for v in value.values():
            found = _find_image_name(v)
            if found:
                return found
    elif isinstance(value, list):
        for v in value:
            found = _find_image_name(v)
            if found:
                return found
    return None


def _item_id(result) -> int | str | None:
    if isinstance(result, dict):
        ids = result.get("item_ids")
        if isinstance(ids, list) and ids:
            return ids[0]
        enqueued = result.get("enqueued")
        if isinstance(enqueued, list) and enqueued:
            first = enqueued[0]
            if isinstance(first, dict):
                return first.get("item_id") or (first.get("session") or {}).get("queue_item_id")
            return first
        if "item_id" in result:
            return result["item_id"]
    return None


def generate_one(
    prompt: str,
    negative: str,
    width: int,
    height: int,
    seed: int,
    init_image: str | None = None,
    strength: float | None = None,
    mask_image: str | None = None,
) -> tuple[bytes, str]:
    graph = compile_graph(
        load_workflow(),
        prompt=prompt,
        negative=negative,
        width=width,
        height=height,
        seed=seed,
        init_image=init_image,
        strength=strength,
        mask_image=mask_image,
    )
    result = invoke(
        "POST",
        "/api/v1/queue/default/enqueue_batch",
        {"batch": {"graph": graph, "runs": 1, "origin": "openai-image-bridge"}},
        timeout=60,
    )
    item_id = _item_id(result)
    if item_id is None:
        raise InvokeError(502, "InvokeAI did not return a queue item id")
    deadline = time.time() + CFG["timeout"]
    quoted = urllib.parse.quote(str(item_id), safe="")
    while True:
        item = invoke("GET", f"/api/v1/queue/default/i/{quoted}", timeout=30)
        status = str(item.get("status", "")).lower()
        if status == "completed":
            break
        if status in ("failed", "error", "canceled", "cancelled"):
            message = item.get("error_message") or item.get("error") or f"queue item {status}"
            raise InvokeError(502, f"InvokeAI generation failed: {message}")
        if time.time() > deadline:
            raise InvokeError(504, "timed out waiting for InvokeAI to finish the image")
        time.sleep(0.5)
    session = item.get("session") if isinstance(item.get("session"), dict) else {}
    name = _find_image_name(session.get("results")) or _find_image_name(item.get("results"))
    if not name:
        raise InvokeError(502, "InvokeAI finished without an image result")
    data = invoke("GET", "/api/v1/images/i/" + urllib.parse.quote(name, safe="") + "/full", timeout=120, raw=True)
    return data, name


# --------------------------------------------------------------------------
# OpenAI HTTP surface


def parse_size(size: str | None) -> tuple[int, int]:
    if not size or size == "auto":
        return 1024, 1024
    match = re.fullmatch(r"(\d{2,4})\s*[xX]\s*(\d{2,4})", size.strip())
    if not match:
        raise ValueError("size must look like 1024x1024")
    width, height = int(match.group(1)), int(match.group(2))
    for value in (width, height):
        if value < MIN_SIDE or value > MAX_SIDE:
            raise ValueError(f"size sides must be between {MIN_SIDE} and {MAX_SIDE}")
    width -= width % 8
    height -= height % 8
    return width, height


class Handler(BaseHTTPRequestHandler):
    server_version = "openai-image-bridge/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: N802
        log.info("%s %s", self.address_string(), fmt % args)

    # ---- helpers

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _fail(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
        self._json(status, {"error": {"message": message, "type": kind, "code": None}})

    def _authorized(self) -> bool:
        key = CFG["api_key"]
        if not key:
            return True
        header = self.headers.get("Authorization", "")
        return header == "Bearer " + key

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            raise ValueError("bad Content-Length")
        if length <= 0:
            return b""
        if length > MAX_BODY:
            self.close_connection = True
            raise ValueError("request body too large")
        return self.rfile.read(length)

    def _json_body(self, raw: bytes) -> dict:
        if not raw:
            raise ValueError("request body is empty")
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            raise ValueError("request body is not JSON")
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        return data

    # ---- GET

    def _studio(self, path, raw=None):
        if not os.getenv("STUDIO_KEY"):
            return self._fail(404, "Studio disabled")
        if __package__:
            from . import studio_api
        else:
            import studio_api
        studio_api.handle(self, sys.modules[__name__], path, raw)

    def do_GET(self):  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        if path == "/studio" or path.startswith("/studio/"):
            return self._studio(path)
        if path == "/health":
            self._json(200, {"ok": True, "service": "openai-image-bridge", "jobs": metrics_summary()})
            return
        if path.startswith("/images/"):
            name = path.split("/", 2)[2]
            if not re.fullmatch(r"[a-f0-9-]{36}\.(png|webp|jpg|jpeg)", name):
                self._fail(404, "image not found", "invalid_request_error")
                return
            file = CFG["images_dir"] / name
            if not file.is_file():
                self._fail(404, "image not found", "invalid_request_error")
                return
            payload = file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png" if name.endswith(".png") else "image/webp")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            self.wfile.write(payload)
            return
        if path in ("/v1/queue", "/v1/jobs", "/v1/metrics") or path.startswith("/v1/jobs/"):
            if not self._authorized():
                self._fail(401, "invalid API key", "authentication_error")
                return
            self._json(200, self._ops_view(path))
            return
        if path in ("/v1/models", "/v1/models/"):
            if not self._authorized():
                self._fail(401, "invalid API key", "authentication_error")
                return
            self._json(
                200,
                {
                    "object": "list",
                    "data": (([{"id": CFG["model_id"], "object": "model", "created": 0, "owned_by": "invokeai"}]
                              + ([{"id": CFG["moss_model"], "object": "model", "created": 0, "owned_by": "moss"}] if CFG.get("moss_base") else []))),
                },
            )
            return
        self._fail(404, "not found")

    def _ops_view(self, path: str):
        """Authenticated queue/job/metrics view. Never exposes prompts, images or metadata of others."""
        state = CFG["metrics_file"].parent
        jobs_dir = state / "jobs"
        def read_state(prefix):
            for f in sorted(jobs_dir.glob(prefix + "*.json")) if jobs_dir.is_dir() else []:
                try:
                    d = json.loads(f.read_text())
                    return {k: d.get(k) for k in ("pid", "kind", "state", "submitted", "done", "node", "node_type",
                                                  "step", "max_step", "gpu_wait")}
                except Exception:
                    log.exception("ops_view state read")
            return None
        jobs = []
        if jobs_dir.is_dir():
            for f in sorted(jobs_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:40]:
                try:
                    d = json.loads(f.read_text())
                    jobs.append({k: d.get(k) for k in ("pid", "kind", "state", "submitted", "done", "step", "max_step")})
                except Exception:
                    log.exception("ops_view list")
        if path == "/v1/jobs":
            return {"jobs": jobs}
        if path.startswith("/v1/jobs/"):
            jid = path.rsplit("/", 1)[-1].strip()
            if not re.fullmatch(r"[a-f0-9-]{4,64}", jid):
                return {"error": "invalid job id"}
            st = read_state(jid)
            return st or {"error": "job not found"}
        if path == "/v1/queue":
            running, pending = [], []
            try:
                q = comfy_request("GET", "/api/queue", timeout=5, base=CFG["moss_base"])
                running = [str(x[1]) for x in q.get("queue_running", [])]
                pending = [str(x[1]) for x in q.get("queue_pending", [])]
            except Exception:
                log.info("queue view unavailable")
            # rolling ETA: chronological last 20 successful fill jobs, exec_s only (no queue wait)
            eta = _eta_stats(_metrics_read().get("jobs", []))
            med = eta["eta_median_s"]
            pos = {p: {"position": idx + 1, "ahead": idx + len(running)} for idx, p in enumerate(pending)}
            cur = None
            if running:
                cs = read_state(running[0][:8])
                cur = {"prompt_id": running[0], "sampling": cs.get("step") if cs else None,
                       "sampling_total": cs.get("max_step") if cs else None}
            return {"running": running, "pending": pending, "positions": pos, "current": cur,
                    "eta_median_s": med, "eta_range_s": eta["eta_range_s"], "eta_samples": eta["samples"],
                    "eta_confidence": eta["confidence"]}
        if path == "/v1/metrics":
            return {"summary": metrics_summary(), "recent": _metrics_read().get("jobs", [])[-30:],
                    "jobs": jobs[:20]}
        return {"error": "unknown"}

    # ---- POST

    def do_POST(self):  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        raw_cid = (self.headers.get("X-Comfy-Client-Id") or "").strip()
        _ctx.client_id = raw_cid if re.fullmatch(r"[A-Za-z0-9_-]{4,64}", raw_cid) else None
        # Always consume the body: leaving it unread desynchronises keep-alive
        # connections and the next request line is parsed as garbage.
        try:
            raw = self._read_body()
        except ValueError as err:
            self._fail(400, str(err))
            return
        if path.startswith("/studio/"):
            return self._studio(path, raw)
        if path in ("/v1/images/edits", "/v1/images/edits/"):
            if not self._authorized():
                self._fail(401, "invalid API key", "authentication_error")
                return
            self._handle_edits(raw)
            return
        if path not in ("/v1/images/generations", "/v1/images/generations/"):
            if path in ("/v1/chat/completions", "/v1/responses", "/v1/completions", "/v1/embeddings"):
                self._fail(
                    404,
                    "openai-image-bridge only serves /v1/images/generations and /v1/images/edits; this URL must not be used as a chat connection",
                )
            else:
                self._fail(404, "not found")
            return
        if not self._authorized():
            self._fail(401, "invalid API key", "authentication_error")
            return
        try:
            body = self._json_body(raw)
            prompt = body.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt is required")
            prompt = prompt.strip()[:2000]
            negative = body.get("negative_prompt")
            if negative is None:
                negative = CFG["negative_prompt"]
            if not isinstance(negative, str):
                raise ValueError("negative_prompt must be a string")
            n = body.get("n", 1)
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_N:
                raise ValueError(f"n must be an integer between 1 and {MAX_N}")
            width, height = parse_size(body.get("size"))
            response_format = body.get("response_format", "b64_json")
            if response_format not in ("b64_json", "url"):
                raise ValueError("response_format must be b64_json or url")
            seed = body.get("seed")
            if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > SEED_MAX):
                raise ValueError("seed must be a non-negative integer")
        except ValueError as err:
            self._fail(400, str(err))
            return
        images = []
        try:
            requested_model = body.get("model") if isinstance(body.get("model"), str) else ""
            use_moss = bool(CFG.get("moss_base")) and (
                requested_model.strip().lower() == CFG["moss_model"].lower()
                or (not CFG.get("comfy_t2i") and not CFG.get("invoke_base"))
            )
            if use_moss:
                moss_neg = negative or CFG["moss_negative"]
                for i in range(n):
                    images.append(
                        moss_t2i(prompt, moss_neg, width, height, variant_seed(seed, i))
                    )
            elif CFG.get("comfy_t2i"):
                for i in range(n):
                    images.append(
                        comfy_t2i(prompt, width, height, variant_seed(seed, i))
                    )
            else:
                if CFG.get("comfy_base"):
                    comfy_free()
                for i in range(n):
                    image, _name = generate_one(
                        prompt,
                        negative,
                        width,
                        height,
                        variant_seed(seed, i),
                    )
                    images.append(image)
        except InvokeError as err:
            self._upstream_error(err)
            return
        except Exception as err:  # pragma: no cover - defensive
            log.exception("generation failed")
            self._fail(500, f"internal error: {err}", "server_error")
            return
        self._json(
            200,
            {
                "created": int(time.time()),
                "data": [self._image_item(image, response_format) for image in images],
                "model": CFG["model_id"],
            },
        )

    # ---- shared response helpers

    def _image_item(self, image: bytes, response_format: str) -> dict:
        if response_format == "b64_json":
            return {"b64_json": base64.b64encode(image).decode("ascii")}
        image_id = f"{uuid.uuid4()}.png"
        CFG["images_dir"].mkdir(parents=True, exist_ok=True)
        (CFG["images_dir"] / image_id).write_bytes(image)
        base = CFG["public_url"] or f"http://{CFG['bind']}:{CFG['port']}"
        return {"url": f"{base}/images/{image_id}"}

    def _upstream_error(self, err: "InvokeError") -> None:
        status = err.status if 400 <= err.status < 600 else 502
        if status in (401, 403):
            status = 502
        self._fail(status, err.message, "upstream_error")

    def _handle_edits(self, raw: bytes) -> None:
        _ctx.profile = {}
        _ctx.seg_timings = {}
        content_type = self.headers.get("Content-Type", "")
        if not content_type.lower().startswith("multipart/form-data"):
            self._fail(400, "images/edits expects multipart/form-data with an image and a prompt")
            return
        try:
            parts = parse_multipart(content_type, raw)
        except ValueError as err:
            self._fail(400, str(err))
            return

        def field(name: str, default: str = "") -> str:
            part = multipart_field(parts, name)
            if not part or part["data"] is None:
                return default
            return part["data"].decode("utf-8", "replace").strip()

        image_part = multipart_field(parts, "image", "image[]")
        prompt_part = multipart_field(parts, "prompt")
        mask_part = multipart_field(parts, "mask")
        seg_prompt = ""
        _model_field = ""
        _mpart = multipart_field(parts, "model")
        if _mpart and _mpart["data"]:
            _model_field = _mpart["data"].decode("utf-8", "replace").strip().lower()
        _presets = CFG.get("presets", {"fast": 12, "balanced": 16, "quality": 24})
        _profile = "fast" if "fast" in _model_field else ("balanced" if "balanced" in _model_field else "quality")
        _steps_override = _presets.get(_profile)
        for _seg_name in ("segmentation_prompt", "mask_prompt"):
            _sp = multipart_field(parts, _seg_name)
            if _sp and _sp["data"]:
                seg_prompt = _sp["data"].decode("utf-8", "replace").strip()[:200]
                break
        try:
            if not image_part or not image_part["data"]:
                raise ValueError("image is required")
            if not prompt_part or not prompt_part["data"].strip():
                raise ValueError("prompt is required")
            mask_bytes = None
            if mask_part and mask_part["data"]:
                mask_bytes = mask_part["data"]
            prompt = prompt_part["data"].decode("utf-8", "replace").strip()[:2000]
            try:
                n = int(field("n") or "1")
            except ValueError:
                raise ValueError("n must be an integer") from None
            if not 1 <= n <= MAX_N:
                raise ValueError(f"n must be an integer between 1 and {MAX_N}")
            response_format = field("response_format") or "b64_json"
            if response_format not in ("b64_json", "url"):
                raise ValueError("response_format must be b64_json or url")
            image_bytes = image_part["data"]
            size_text = field("size")
            dims = image_dimensions(image_bytes)
            resize_to = None
            if dims and min(dims) >= MIN_SIDE:
                # The encode node (i2l) reads the uploaded pixels, so the noise
                # box must have exactly the same latent size or InvokeAI
                # rejects the run. Keep the source aspect, fit it into the
                # requested box (or 1024 when no size arrives) and let the
                # upload resize the image to that same target.
                src_w, src_h = dims
                if size_text and size_text != "auto":
                    box_w, box_h = parse_size(size_text)
                else:
                    box_w = box_h = 1024
                scale = min(box_w / src_w, box_h / src_h, 1.0)
                width = max(MIN_SIDE, (int(src_w * scale) // 8) * 8)
                height = max(MIN_SIDE, (int(src_h * scale) // 8) * 8)
                if (width, height) != (src_w, src_h):
                    resize_to = (width, height)
            elif size_text and size_text != "auto":
                width, height = parse_size(size_text)
            else:
                width, height = 1024, 1024
            seed_text = field("seed")
            try:
                seed = int(seed_text) if seed_text else None
            except ValueError:
                raise ValueError("seed must be a non-negative integer") from None
            if seed is not None and not 0 <= seed <= SEED_MAX:
                raise ValueError("seed must be a non-negative integer")
            strength_text = field("strength")
            strength: float | None
            try:
                strength = float(strength_text) if strength_text else None
            except ValueError:
                raise ValueError("strength must be a number between 0 and 1") from None
            if strength is not None and not 0.0 < strength <= 1.0:
                raise ValueError("strength must be between 0 and 1")
            negative = field("negative_prompt", CFG["negative_prompt"]) or ""
        except ValueError as err:
            self._fail(400, str(err))
            return

        if CFG.get("comfy_base"):
            try:
                use_moss_edit = bool(CFG.get("moss_edit") and CFG.get("moss_base"))
                images = []
                tag = time.strftime("%H%M%S") + "-" + uuid.uuid4().hex
                if use_moss_edit:
                    log.info("edit preset=%s steps=%s model_field=%r", _profile, _steps_override, _model_field)
                    try:
                        images = localized_edits(
                            image_bytes, prompt, negative or CFG["moss_edit_negative"],
                            seed, n, tag, seg_prompt, mask_bytes, _profile)
                    except Exception:
                        if CFG["debug_artifacts"] == "errors":
                            folder = CFG["metrics_file"].parent / "debug" / tag
                            try:
                                folder.mkdir(parents=True, exist_ok=True)
                                (folder / "original.bin").write_bytes(image_bytes)
                                if mask_bytes:
                                    (folder / "mask.bin").write_bytes(mask_bytes)
                            except OSError:
                                log.warning("Cannot write debug input for %s", tag)
                        raise
                else:
                    cname = comfy_upload(image_bytes, image_part.get("filename") or "input.png",
                                         image_part.get("content_type") or "image/png")
                    for i in range(n):
                        images.append(comfy_edit(prompt, cname, variant_seed(seed, i)))
                if not use_moss_edit:
                    comfy_free()  # Kontext needs ~19 GB; give the VRAM back
            except InvokeError as err:
                self._upstream_error(err)
                return
            except Exception as err:  # pragma: no cover - defensive
                log.exception("comfy edit failed")
                self._fail(500, f"internal error: {err}", "server_error")
                return
            self._json(
                200,
                {
                    "created": int(time.time()),
                    "data": [self._image_item(image, response_format) for image in images],
                    "model": CFG["model_id"],
                },
            )
            return

        mask_png = None
        if mask_bytes:
            try:
                mask_png = convert_mask(mask_bytes, width, height)
            except ValueError as err:
                self._fail(400, str(err))
                return
        ctype = (image_part.get("content_type") or "image/png").lower()
        if not ctype.startswith("image/"):
            ctype = "image/png"
        filename = image_part.get("filename") or "input.png"
        images = []
        try:
            image_name = invoke_upload(image_bytes, filename, ctype, resize_to)
            mask_name = None
            if mask_png is not None:
                mask_name = invoke_upload(mask_png, "mask.png", "image/png", None, "mask")
            for i in range(n):
                image, _name = generate_one(
                    prompt,
                    negative,
                    width,
                    height,
                    variant_seed(seed, i),
                    init_image=image_name,
                    strength=strength,
                    mask_image=mask_name,
                )
                images.append(image)
        except InvokeError as err:
            self._upstream_error(err)
            return
        except Exception as err:  # pragma: no cover - defensive
            log.exception("edit failed")
            self._fail(500, f"internal error: {err}", "server_error")
            return
        self._json(
            200,
            {
                "created": int(time.time()),
                "data": [self._image_item(image, response_format) for image in images],
                "model": CFG["model_id"],
            },
        )


def main() -> int:
    global CFG
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    CFG = _build_config()
    CFG["images_dir"].mkdir(parents=True, exist_ok=True)
    if not CFG["api_key"]:
        log.warning("BRIDGE_API_KEY is empty: any local caller may use this bridge")
    if CFG["invoke_base"]:
        try:
            version = invoke("GET", "/api/v1/app/version", timeout=10)
            log.info("InvokeAI reachable: %s", version)
        except InvokeError as err:
            log.warning("InvokeAI not reachable at startup (%s): %s", err.status, err.message[:200])
    else:
        log.info("InvokeAI disabled (INVOKEAI_BASE_URL empty); generations use ComfyUI")
    stop_ev = threading.Event()
    threading.Thread(target=cleanup_loop, args=(stop_ev,), daemon=True).start()
    server = ThreadingHTTPServer((CFG["bind"], CFG["port"]), Handler)
    log.info("listening on %s:%s", CFG["bind"], CFG["port"])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
