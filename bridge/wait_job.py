#!/usr/bin/env python3
"""Wait for one ComfyUI prompt_id and save its image locally.

Uses the local tunnel only: WebSocket for completion signal, HTTP /api/history + /api/view for the result.
"""
import asyncio
import json
import sys
import time
import urllib.parse
import urllib.request
import uuid

import websockets

HTTP = "http://127.0.0.1:18189"
WS = "ws://127.0.0.1:18189"


async def wait(pid: str, out_path: str, timeout: float) -> int:
    deadline = time.time() + timeout
    done = False
    url = WS + "/ws?clientId=wait-" + uuid.uuid4().hex[:8]
    try:
        async with websockets.connect(url, max_size=None, ping_interval=20) as ws:
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                except asyncio.TimeoutError:
                    continue
                if isinstance(raw, bytes):
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                t = msg.get("type")
                d = msg.get("data") or {}
                if str(d.get("prompt_id", ""))[:8] != pid[:8]:
                    continue
                if t in ("execution_success", "execution_error", "execution_interrupted"):
                    print(time.strftime("%H:%M:%S"), t, pid[:8], flush=True)
                    done = True
                    break
    except Exception as err:  # websocket hiccup: fall back to history polling
        print("ws error", err, flush=True)
    # read result (also handles the case where it finished before we connected)
    for _ in range(300):
        h = json.loads(urllib.request.urlopen(f"{HTTP}/api/history/{pid}", timeout=20).read())
        entry = h.get(pid)
        if entry:
            st = entry.get("status", {})
            print("status", st.get("status_str"), "completed", st.get("completed"), flush=True)
            for o in entry.get("outputs", {}).values():
                for img in o.get("images", []):
                    q = urllib.parse.urlencode({
                        "filename": img.get("filename", ""),
                        "subfolder": img.get("subfolder", ""),
                        "type": img.get("type", "output"),
                    })
                    data = urllib.request.urlopen(f"{HTTP}/api/view?{q}", timeout=60).read()
                    with open(out_path, "wb") as fh:
                        fh.write(data)
                    print("saved", out_path, len(data), flush=True)
                    return 0
            print("no output images; status:", json.dumps(st)[:400], flush=True)
            return 1
        await asyncio.sleep(3)
    print("timeout", flush=True)
    return 2


if __name__ == "__main__":
    pid, out_path = sys.argv[1], sys.argv[2]
    timeout = float(sys.argv[3]) if len(sys.argv) > 3 else 1800
    sys.exit(asyncio.run(wait(pid, out_path, timeout)))
