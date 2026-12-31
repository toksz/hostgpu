# VPS side setup (bridge + Open WebUI)

Prerequisites on the VPS: Docker Open WebUI on `127.0.0.1:3080` behind nginx, Python 3.12 with Pillow + numpy + websockets.

1. **Tunnels to the GPU node** — `/etc/systemd/system/moss-comfy-tunnel.service` (template in `bridge/systemd/`), password file `/root/.config/invoke-gpu/gpu3.env` (`SSHPASS=...`, chmod 600), then `systemctl enable --now moss-comfy-tunnel`.
   Ports: `18189` → ComfyUI 8188, `18190` → logtail 8899, `18191` → mask_srv 8898. Always SSH to the **GPU node**, never the other way around.
2. **Bridge** — copy `bridge/bridge.py`, `bridge/comfy_monitor.py`, `bridge/watch.py`, `bridge/wait_job.py`, `bridge/progress.py`, `bridge/workflows/*.json` to `/srv/openai-image-bridge/`; `bridge.env.example` → `/srv/openai-image-bridge/bridge.env` (chmod 640 `root:imgbridge`, set a real `BRIDGE_API_KEY`). Run as systemd unit (user `imgbridge`, `ExecStart=/usr/bin/python3 /srv/openai-image-bridge/bridge.py`) listening on `172.16.0.1:3085` (docker bridge gateway only).
3. **Open WebUI** — Admin → Images: engine `openai`, Base URL `http://172.16.0.1:3085/v1`, API key = `BRIDGE_API_KEY`. Model name picks the preset: `quality` (24 steps, default), `balanced` (16), `fast` (12) — anything else without those words falls back to quality. `image_generation.enable=true`; edits use the same connection; `images.connections[0].config.model_ids` should include `quality`, `balanced`, `fast`, `moss`.
4. **Health** — `curl -H "Authorization: Bearer $KEY" http://172.16.0.1:3085/health` → `jobs` stats.
5. **Debug artifacts** follow DEBUG_ARTIFACTS. Use off for no bridge debug copies or errors for failed input diagnostics.
6. **Monitoring (optional)** — `python3 progress.py <prompt-id> --interval 10` or `wait_job.py <full-prompt-id> out.png`.
7. **Optional browser studio** follows the [Studio installation guide](STUDIO.md). Install studio_api.py and the studio/ folder alongside bridge.py, then configure the separate key.
