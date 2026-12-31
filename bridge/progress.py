#!/usr/bin/env python3
"""Console progress for a ComfyUI job without touching the GPU.

Reads the per-job state the bridge writes from its WebSocket monitor
(/srv/openai-image-bridge/state/jobs/<pid8>.json) plus /api/queue and the
ComfyUI /internal/logs (for a log-confirmed GPU_WAIT). States:
QUEUED, INITIALIZING, GPU_WAIT, SAMPLING, DECODING, COMPLETED, FAILED.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, "/srv/openai-image-bridge")
from comfy_monitor import gpu_wait_confirmed  # noqa: E402

BASE = "http://127.0.0.1:18189"
STATE_DIR = "/srv/openai-image-bridge/state/jobs"


def state_file(pid8: str):
    try:
        with open(f"{STATE_DIR}/{pid8}.json") as fh:
            return json.load(fh)
    except Exception:
        pass
    if os.path.isdir(STATE_DIR):
        for name in os.listdir(STATE_DIR):
            if name.startswith(pid8) and name.endswith(".json"):
                try:
                    with open(os.path.join(STATE_DIR, name)) as fh:
                        return json.load(fh)
                except Exception:
                    return None
    return None


def queue_pos(pid: str):
    try:
        q = json.loads(urllib.request.urlopen(BASE + "/api/queue", timeout=5).read())
    except Exception:
        return (None, None)
    for x in q.get("queue_running", []):
        if str(x[1]).startswith(pid):
            return ("running", 0)
    for i, x in enumerate(q.get("queue_pending", [])):
        if str(x[1]).startswith(pid):
            return ("pending", i + 1)
    return (None, None)


def history_state(pid: str):
    try:
        h = json.loads(urllib.request.urlopen(f"{BASE}/api/history/{pid}", timeout=6).read())
    except Exception:
        return None
    entry = h.get(pid)
    if not entry and h:
        entry = next(iter(h.values()))
    if not entry:
        return None
    st = (entry.get("status") or {}).get("status_str")
    return "COMPLETED" if st == "success" else "FAILED"


def snapshot(pid: str):
    st = state_file(pid[:8]) or {}
    state = st.get("state")
    qs, pos = queue_pos(pid)
    if st.get("step") is None and qs == "running":
        # fallback for jobs started before the bridge wrote state files: parse the log tail
        try:
            from comfy_monitor import fetch_logs
            logs = fetch_logs(BASE)
            cut = logs.rfind("got prompt")
            if cut != -1:
                logs = logs[cut:]
            matches = re.findall(r"(\d+)/(\d+) \[", logs)
            if matches:
                st = dict(st)
                st["step"], st["max_step"] = int(matches[-1][0]), int(matches[-1][1])
                if state in (None, "QUEUED", "INITIALIZING", "GPU_WAIT"):
                    state = "SAMPLING"
        except Exception:
            pass
    if state not in ("COMPLETED", "FAILED"):
        if qs == "pending":
            state = "QUEUED"
        elif qs is None:
            hist = history_state(pid)
            if hist:
                state = hist
        if state in (None, "QUEUED") and qs == "running":
            state = "INITIALIZING"
        if state in ("QUEUED", "INITIALIZING") and gpu_wait_confirmed(BASE):
            state = "GPU_WAIT"
        elif state == "GPU_WAIT" and not gpu_wait_confirmed(BASE):
            state = "INITIALIZING"
    return {
        "state": state or "UNKNOWN",
        "node": st.get("node"),
        "node_type": st.get("node_type"),
        "step": st.get("step"),
        "max_step": st.get("max_step"),
        "queue": qs,
        "pos": pos,
    }


def resolve(pid: str) -> str:
    if len(pid) >= 30:
        return pid
    try:
        q = json.loads(urllib.request.urlopen(BASE + "/api/queue", timeout=5).read())
        for x in q.get("queue_running", []) + q.get("queue_pending", []):
            if str(x[1]).startswith(pid):
                return str(x[1])
    except Exception:
        pass
    if os.path.isdir(STATE_DIR):
        for name in os.listdir(STATE_DIR):
            if name.startswith(pid) and name.endswith(".json"):
                return name[:-5]
    return pid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pid")
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--timeout", type=float, default=2400.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    pid = resolve(a.pid)
    start = time.time()
    while time.time() - start < a.timeout:
        snap = snapshot(pid)
        step = f"{snap['step']}/{snap['max_step']}" if snap["step"] is not None else "-"
        extra = " [gpu_wait confirmed]" if snap["state"] == "GPU_WAIT" else ""
        print(
            f"{time.strftime('%H:%M:%S')} job {pid[:8]} | {snap['state']}{extra} | "
            f"node {snap['node']}({snap['node_type'] or '-'}) | step {step} | {int(time.time()-start)}s",
            flush=True,
        )
        if a.once or snap["state"] in ("COMPLETED", "FAILED"):
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
