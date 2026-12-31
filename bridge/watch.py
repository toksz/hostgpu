#!/usr/bin/env python3
"""Stream ComfyUI progress over the local WebSocket (no SSH polling).

Usage: watch.py [--base ws://127.0.0.1:18189] [--seconds N] [--pid PROMPT_ID]
Prints one line per event: prompt_id, node/type, progress steps.
"""
import argparse
import asyncio
import json
import time
import uuid

import websockets


async def watch(base: str, seconds: float, pid_filter: str | None) -> None:
    url = base.rstrip("/") + "/ws?clientId=monitor-" + uuid.uuid4().hex[:8]
    end = time.time() + seconds
    async with websockets.connect(url, max_size=None, ping_interval=20) as ws:
        while time.time() < end:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=min(5.0, max(0.5, end - time.time())))
            except asyncio.TimeoutError:
                continue
            if isinstance(raw, bytes):
                continue
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            mtype = msg.get("type")
            data = msg.get("data") or {}
            pid = str(data.get("prompt_id", ""))[:8]
            if pid_filter and pid and pid != pid_filter[:8]:
                continue
            if mtype == "status":
                q = data.get("status", {}).get("exec_info", {})
                if q:
                    print(f"{time.strftime('%H:%M:%S')} queue remaining={q.get('queue_remaining')}", flush=True)
            elif mtype == "execution_start":
                print(f"{time.strftime('%H:%M:%S')} start {pid}", flush=True)
            elif mtype == "executing":
                print(f"{time.strftime('%H:%M:%S')} node {data.get('node')} {pid}", flush=True)
            elif mtype == "progress":
                print(f"{time.strftime('%H:%M:%S')} step {data.get('value')}/{data.get('max')} node {data.get('node')} {pid}", flush=True)
            elif mtype in ("execution_success", "execution_error", "execution_interrupted"):
                print(f"{time.strftime('%H:%M:%S')} {mtype} {pid}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="ws://127.0.0.1:18189")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--pid", default=None)
    args = ap.parse_args()
    asyncio.run(watch(args.base, args.seconds, args.pid))


if __name__ == "__main__":
    main()
