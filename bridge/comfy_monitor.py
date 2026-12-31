#!/usr/bin/env python3
"""Event-driven ComfyUI job monitor with a proper state machine.

States: QUEUED, INITIALIZING, GPU_WAIT (only when the HaiShare log confirms it),
SAMPLING, DECODING, COMPLETED, FAILED, MONITOR_DISCONNECTED.

The WebSocket is connected by the caller BEFORE submitting (see run_before.py) so
no early events (execution_start, executing of loader nodes) are lost. State is
kept across reconnects.
"""
import json
import os
import re
import time
import urllib.request

from websockets.sync.client import connect as ws_sync_connect

TERMINAL_EVENTS = ("execution_success", "execution_error", "execution_interrupted")


LOG_URL = os.environ.get("COMFY_LOG_URL", "http://127.0.0.1:18190/log")


def fetch_logs(base_http: str, limit_chars: int = 12000) -> str:
    """ComfyUI stdout tail (haishare slot warnings are plain stdout, not logging)."""
    try:
        raw = urllib.request.urlopen(LOG_URL, timeout=8).read().decode("utf-8", "replace")
    except Exception:
        raw = ""
    if not raw:
        try:
            raw = urllib.request.urlopen(base_http + "/internal/logs", timeout=8).read().decode("utf-8", "replace")
        except Exception:
            return ""
    text = re.sub(r"\x1b\[[0-9;]*m", "", raw).replace("\r", "\n")
    return text[-limit_chars:]


def gpu_wait_confirmed(base_http: str) -> bool:
    """True only if the latest relevant log lines show a HaiShare slot wait."""
    text = fetch_logs(base_http)
    lines = [l for l in text.split("\n") if l.strip()]
    tail = lines[-12:]
    for l in reversed(tail):
        if "haishare: waiting for a GPU slot" in l:
            return True
        if ("got prompt" in l or "Processing interrupted" in l or "Prompt executed" in l
                or re.search(r"\d+/\d+ \[", l) or "Model Initializing complete" in l):
            return False
    return False


def queue_state(base_http: str, pid: str) -> str | None:
    try:
        q = json.loads(urllib.request.urlopen(base_http + "/api/queue", timeout=6).read())
    except Exception:
        return None
    if any(str(x[1]) == pid for x in q.get("queue_running", [])):
        return "running"
    if any(str(x[1]) == pid for x in q.get("queue_pending", [])):
        return "pending"
    return None


class JobMonitor:
    def __init__(self, base_http: str, pid: str, wf_types: dict[str, str] | None = None):
        self.base_http = base_http.rstrip("/")
        self.base_ws = self.base_http.replace("https://", "wss://").replace("http://", "ws://")
        self.pid = pid
        self.wf_types = wf_types or {}
        self.state = "QUEUED"
        self.node = None
        self.node_type = None
        self.step = None
        self.max_step = None
        self.phase = None
        self.terminal: str | None = None
        self.events = 0
        self.last_event = None
        self.gpu_wait = False
        self.disconnected = False

    # -- event parsing -----------------------------------------------------
    def on_event(self, msg: dict) -> None:
        mtype = msg.get("type")
        d = msg.get("data") or {}
        p = str(d.get("prompt_id", ""))
        if p and p[:8] != self.pid[:8]:
            return
        self.events += 1
        self.last_event = time.time()
        if mtype == "execution_start":
            self.state = "INITIALIZING"
            self.phase = None
        elif mtype == "execution_cached":
            self.state = "INITIALIZING"
        elif mtype == "executing":
            nid = d.get("node")
            if nid is None:
                return
            nid = str(nid)
            self.node = nid
            self.node_type = self.wf_types.get(nid) or d.get("node_type")
            if self.node_type == "VAEDecode":
                self.state = "DECODING"
            elif self.node_type == "KSampler":
                if self.state not in ("SAMPLING", "DECODING"):
                    self.state = "INITIALIZING"
            elif self.state != "DECODING":
                if self.state not in ("SAMPLING",):
                    self.state = "INITIALIZING"
        elif mtype == "progress":
            self.state = "SAMPLING"
            self.node = str(d.get("node")) if d.get("node") is not None else self.node
            self.step = d.get("value")
            self.max_step = d.get("max")
        elif mtype == "executed":
            nid = str(d.get("node")) if d.get("node") is not None else self.node
            self.node = nid
            ntype = self.wf_types.get(nid or "")
            if ntype == "KSampler" and self.step is not None:
                self.step = self.max_step
            if ntype == "VAEDecode":
                self.state = "DECODING"
        elif mtype in TERMINAL_EVENTS:
            self.terminal = mtype
            if mtype == "execution_success":
                self.state = "COMPLETED"
            else:
                self.state = "FAILED"
                if mtype == "execution_interrupted":
                    self.phase = "interrupted"

    # -- periodic refresh --------------------------------------------------
    def refresh(self) -> None:
        if self.terminal is not None:
            return
        qs = queue_state(self.base_http, self.pid)
        if qs == "pending":
            self.state = "QUEUED"
            self.gpu_wait = False
        elif qs == "running":
            if self.state == "QUEUED":
                self.state = "INITIALIZING"
            if self.state in ("QUEUED", "INITIALIZING"):
                self.gpu_wait = gpu_wait_confirmed(self.base_http)
                if self.gpu_wait:
                    self.state = "GPU_WAIT"
            elif self.state == "GPU_WAIT" and not gpu_wait_confirmed(self.base_http):
                self.state = "INITIALIZING"
        elif qs is None and self.terminal is None:
            # gone from the queue without a terminal event we saw: check history
            try:
                h = json.loads(urllib.request.urlopen(f"{self.base_http}/api/history/{self.pid}", timeout=8).read())
                entry = h.get(self.pid)
                if entry:
                    st = (entry.get("status") or {}).get("status_str")
                    self.state = "COMPLETED" if st == "success" else "FAILED"
                    self.terminal = st or "history"
            except Exception:
                pass

    def line(self, elapsed: float) -> str:
        step = f"{self.step}/{self.max_step}" if self.step is not None else "-"
        state = "MONITOR_DISCONNECTED" if self.disconnected and self.terminal is None else self.state
        extra = " [gpu_wait confirmed]" if self.state == "GPU_WAIT" else ""
        return (
            f"{time.strftime('%H:%M:%S')} job {self.pid[:8]} | {state}{extra} | "
            f"node {self.node}({self.node_type or '-'}) | step {step} | {int(elapsed)}s"
        )


def stream(monitor: JobMonitor, interval: float, on_line, max_seconds: float):
    """Connect once, reconnect on drop while preserving state. Yields nothing."""
    start = time.time()
    deadline = start + max_seconds
    last_print = 0.0
    url = monitor.base_ws + "/ws?clientId=mon-" + str(int(start * 1000))
    while time.time() < deadline:
        try:
            with ws_sync_connect(url, open_timeout=5, max_size=None, ping_interval=20, close_timeout=2) as ws:
                monitor.disconnected = False
                while time.time() < deadline and monitor.terminal is None:
                    try:
                        raw = ws.recv(timeout=1.0)
                    except TimeoutError:
                        raw = None
                    if raw and not isinstance(raw, bytes):
                        try:
                            monitor.on_event(json.loads(raw))
                        except ValueError:
                            pass
                    now = time.time()
                    if now - last_print >= interval - 0.05:
                        last_print = now
                        monitor.refresh()
                        on_line(monitor.line(now - start))
                    if monitor.terminal is not None:
                        break
        except Exception:
            monitor.disconnected = True
            now = time.time()
            if now - last_print >= interval - 0.05:
                last_print = now
                monitor.refresh()
                on_line(monitor.line(now - start))
            time.sleep(1.5)
    monitor.refresh()
    on_line(monitor.line(time.time() - start))
