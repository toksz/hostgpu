# HostGPU Studio

Studio runs in the VPS bridge at **/studio/**. It needs no JavaScript build,
external CDN or additional GPU listener. Open WebUI keeps its existing /v1
connection. Enabling Studio is a separate, explicit step. The included catalog
and prompts were written for this project.

## Existing VPS installation

Use an up-to-date checkout on the VPS. The existing bridge must use its
EnvironmentFile at /srv/openai-image-bridge/bridge.env and the imgbridge group.
The script backs up the old files under /root, installs the code, adds missing
Studio variables and generates a new 256-bit key if STUDIO_KEY is empty.
It never restarts a service. Run it from a separate checkout.

```bash
git pull --ff-only
sudo bash deploy/install-studio.sh
sudoedit /srv/openai-image-bridge/bridge.env
```

For GPU3 with both Fill checkpoints registered, set these values. Only enable
names that actually appear in the ComfyUI loader. Keep your existing keys.
Leave STUDIO_FILL_LORAS empty until a tested Fill-compatible adapter is installed.

```dotenv
STUDIO_FILL_MODELS=flux1-fill-dev-Q4_K_S.gguf,flux1-fill-dev-Q8_0.gguf
STUDIO_FILL_LORAS=
DEBUG_ARTIFACTS=errors
```

Wait for an empty queue, then restart the bridge. This example assumes the unit
is named openai-image-bridge.service. Use the actual unit name if different.

```bash
sudo systemctl restart openai-image-bridge.service
curl -fsS http://172.16.0.1:3085/studio/ >/dev/null
```

For a local-only first test, forward the bridge port from your workstation
with SSH. Replace the host with your SSH alias.

```bash
ssh -N -L 127.0.0.1:13085:172.16.0.1:3085 hostgpu-vps
```

Open [Studio on localhost](http://127.0.0.1:13085/studio/). Choose **Verbinden**
and enter STUDIO_KEY from the protected env file. Do not share BRIDGE_API_KEY.
For private HTTPS access, include [studio-nginx.conf](../deploy/studio-nginx.conf)
in the existing TLS server block, adapt the upstream address if needed, run
`sudo nginx -t` and reload nginx. Avoid forwarding other bridge routes.
Use a trusted private network or an additional access gateway. Never put keys
in a URL. A single shared Studio key allows GPU use. It provides no individual
accounts, quotas or billing. Rotate the key and restart to invalidate access.

The static app is available to anyone who can reach the enabled web route.
API calls require the separate key of at least 24 characters. The browser only
holds it in memory. A reload also clears the 12-image gallery. Download images
you want to keep. ComfyUI may retain uploads, outputs and embedded workflow
metadata. Bridge masks, diagnostic artifacts and server logs have separate
retention policies. Use only material you have permission to edit.

## Workflow

1. **Bearbeiten** accepts a single still JPEG, WebP or PNG up to 20 MP, minimum
   64 px per side. The entire HTTP body must fit in 32 MiB. Choose an English
   source region such as `black trousers` for automatic segmentation, or paint
   the area to replace. The brush exports transparent editable pixels.
   Explicit manual masks bypass segmentation. Empty areas fail closed.
2. **FLUX Fill** takes the final visual description directly. Example:
   `Indigo straight-leg denim with double topstitching and realistic folds`.
   The profile determines steps and crop budget. Ultra is Studio-only at 40
   steps and 2 MP with Quality's default checkpoint. Explicit model and
   adapter selections affect only that request. No Fill LoRA is active until
   one is selected. Negative conditioning stays empty.
3. **MOSS Edit** uses a masked crop and an instruction, e.g.
   `Change the jacket to emerald velvet and retain the original folds.`
   **Erstellen** runs MOSS text-to-image at the selected format. The strength
   slider controls the respective workflow's existing MOSS adapter. Zero can
   disable the effect of the edit adapter. Both modes accept negative prompts.
4. Compose English keywords in catalog order. The four looks replace selected
   tags while retaining free text. The randomizer picks style, light, lens,
   palette and detail. DE, EN and PL change labels only. The optional assistant
   rewrites the draft in English. Review its output before generating.
5. The queue indicator reports the shared worker's running and pending counts
   and current sampling step, which can belong to another request. A single
   submit generates 1–4 variants sequentially. Seeds increment modulo 2^32.
   Select a thumbnail to restore the prompt, source and settings. The comparison
   slider reveals the original on the right. Closing the tab does not cancel
   a submitted GPU job.

## Optional local Qwen3-VL assistant

Without an assistant all direct editing, prompt selection and generation
features remain available. You can point STUDIO_LLM_URL at an existing trusted
OpenAI-compatible /v1/chat/completions endpoint supporting JSON responses.
Only enable STUDIO_VISION for multimodal models. Refinement explicitly sends
the draft and, when enabled, a resized JPEG up to 768 px to that endpoint.
No background uploads to the assistant occur.

For the supplied CPU service, install a recent [llama-server](https://github.com/ggml-org/llama.cpp)
with multimodal support and runtime libraries at /usr/local/bin/llama-server.
The optional installer downloads the [community Q4_K_M weights and F32 projector](https://huggingface.co/noctrex/Huihui-Qwen3-VL-4B-Instruct-abliterated-GGUF)
from one resolved revision, checks LFS hashes, and starts a loopback-only
systemd service. Review the model card and license first. Budget about 4.2 GB
of downloads plus runtime memory. Existing files with different hashes cause
the installer to stop. The assistant does not run on the image worker.

```bash
sudo bash deploy/install-llm.sh
curl -fsS http://127.0.0.1:8081/health
```

Set these in the bridge env, then restart the bridge after draining jobs.

```dotenv
STUDIO_LLM_URL=http://127.0.0.1:8081/v1/chat/completions
STUDIO_LLM_MODEL=studio
STUDIO_VISION=1
```

The assistant has a 120-second timeout. Its system and mode instructions live
in [bridge/studio/prompts](../bridge/studio/prompts). Failure leaves the
original draft intact. The browser never receives STUDIO_LLM_KEY.

## Tests and rollback

```bash
python3 -m unittest discover -s tests
node --check bridge/studio/studio.js
node tests/studio-ui.cjs
```

Use Python 3.12 with the bridge dependencies and Node 20+ for the UI tests.
The tests simulate model calls and use a minimal DOM. On a real installation,
verify a painted edit, an automatic edit and a text generation before enabling
additional checkpoints. To disable Studio, clear STUDIO_KEY and restart the
bridge after jobs finish. To revert the entire patch, copy the installer backup
contents back to /srv/openai-image-bridge/ with cp -a and restart the bridge.
Remove the optional nginx location and stop the optional assistant with
`sudo systemctl disable --now studio-llm` if no longer used.
