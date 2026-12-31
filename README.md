# hostgpu — FLUX Fill / MOSS image-editing GPU node

**[HostGPU Studio](docs/STUDIO.md)** adds an optional private /studio/ workspace
to the VPS bridge. Compose prompts in DE/EN/PL, paint masks or select an object,
compare variants, switch configured checkpoints and LoRAs per request and optionally
refine prompts with a local vision model. Existing Open WebUI clients keep the
same API. Studio remains disabled until a separate STUDIO_KEY is set.


Bootstrap for a fresh Ubuntu 24.04 GPU instance (RTX 5090 32 GB tested) that reproduces the
current image generation stack exactly:

- **ComfyUI** pinned commit `507b5830…` + **ComfyUI-GGUF** node
- **FLUX.1-Fill-dev GGUF Q4_K_S** — genuine masked inpainting, default **Quality** preset
  (24 steps, guidance 30, euler/normal, cfg 1.0) — approved configuration
- **MOSS-Image** (int8) + edit LoRA + NSFW LoRA — text→image and native edit fallback
- **FLUX.1-Kontext-dev GGUF Q4_K_M** — structure-conditioned edit fallback
- **mask_srv** — CLIPSeg (phrase → box) + SAM ViT-B (box → precise garment mask), CPU,
  embedding cache + `reshaped_input_sizes`, endpoints `/` (CLIPSeg) and `/sam`
- **logtail** — tail server for ComfyUI stdout (HaiShare slot messages)
- Workflows (API format) for the bridge: FLUX Fill, MOSS t2i/edit, FLUX t2i, Kontext edit
- Bridge + Open WebUI configuration notes (`docs/VPS.md`)

## Quick start (fresh GPU node)

```bash
curl -fsSL https://github.com/toksz/hostgpu/raw/refs/heads/main/bootstrap.sh | bash
```

or manually:

```bash
git clone https://github.com/toksz/hostgpu.git ~/hostgpu
bash ~/hostgpu/setup.sh
```

`setup.sh` is idempotent: installs packages, creates `~/comfyui` + `.venv-moss` (torch cu128),
clones ComfyUI-GGUF, downloads ~35 GB of models with `curl -C -`, installs helper scripts and
starts ComfyUI (8188), mask_srv (8898) and logtail (8899). Models already present are skipped.

Then wire the VPS side (SSH tunnels, bridge, Open WebUI images settings) — see
[`docs/VPS.md`](docs/VPS.md). Tunnel targets on the GPU node:

| local (VPS) | GPU node | purpose |
|---|---|---|
| 18189 | 8188 | ComfyUI API |
| 18190 | 8899 | logtail (`COMFY_LOG_URL`) |
| 18191 | 8898 | mask_srv (`MOSS_MASK_URL`) |

## Files

```
setup.sh                      one-shot GPU node bootstrap
bootstrap.sh                  curl | bash entry (clones repo, runs setup.sh)
gpu/start_comfy.sh            ComfyUI launcher (HaiShare dwell env vars included)
gpu/mask_srv.py               CLIPSeg + SAM mask service (CPU, port 8898)
gpu/logtail.py                stdout tail server (port 8899)
gpu/install-moss.sh           original MOSS/ComfyUI installer (reference)
gpu/dl_kontext.sh             Kontext/CLIP/VAE download helper (reference)
bridge/bridge.py              OpenAI-compatible image bridge (t2i + edits, presets, masks)
bridge/workflows/*.json       ComfyUI API graphs (FLUX Fill, MOSS, FLUX t2i, Kontext)
bridge/bridge.env.example     bridge configuration (presets, timeouts, mask service)
bridge/systemd/…              SSH tunnel unit template
docs/VPS.md                   VPS + Open WebUI setup
```

## Profiles (Open WebUI image model name)

| name contains | steps | guidance | model |
|---|---|---|---|
| `fast` | 12 | 30 | FLUX Fill Q4_K_S, crop 16-px grid, mask composite |
| `balanced` | 16 | 30 | same |
| `quality` (default) | 24 | 30 | same — approved configuration |

## Masked edits and deployment

Update the GPU mask service and VPS bridge after draining running jobs. Copy the
new files as described in [VPS setup](docs/VPS.md) and restart the respective
processes. Running setup alone does not restart an existing listener.
Keep your existing secrets. Review the additions in bridge/bridge.env.example.

- Supply a same-size alpha mask (transparent = edit), or a segmentation_prompt.
  Both use the selected edit backend. Only automatic masks get silhouette expansion
  and inward feathering. Empty masks return 422 without requesting generation.
  ALLOW_FULL_FALLBACK=1 opts into full-image MOSS when no automatic region
  is available. Service failures still return an error.
- The GPU host combines CLIPSeg and SAM at /segment. CPU is the default.
  Set MASK_DEVICE=cuda or auto on the mask process to test GPU inference.
  Auto checks CUDA availability only. It does not check shared slot occupancy.
- Fill crops have pixel budgets of 650000 / 1000000 / 1500000 for fast /
  balanced / quality. The final image keeps its original size. The bridge
  checks outside-mask pixels before PNG encoding. Variants reuse the upload
  and use successive seeds modulo 2^32. Generation is sequential.
- DEBUG_ARTIFACTS=always (or all) saves private images under state/debug. The errors mode saves failed inputs only. Default is off.
  Monitor disk usage and rotate ComfyUI inputs and outputs, cached masks and
  debug directories separately. Never purge inputs used by active jobs.
- Optional model downloads on the GPU host (roughly 23 GB extra):
  `FILL_EXTRA_QUANTS="Q6_K Q8_0" bash setup.sh`. Downloads resume in .part
  files and are renamed when complete. MODEL_SHA256_FILE optionally specifies
  a sha256sum manifest covering every requested model by basename. Without it,
  existing nonempty files are trusted.
- Set FILL_MODEL_QUALITY=flux1-fill-dev-Q8_0.gguf on the bridge to test Q8.
  The same suffixes FAST, BALANCED and QUALITY work for FILL_MODEL, FILL_PIXELS,
  FILL_LORA and FILL_LORA_STRENGTH. Only select installed compatible adapters.
  No Fill adapter is enabled by default. Keep the existing Q4 workflow as a baseline.

## Verification

Run `python -m unittest discover -s tests -v` from the repository root with
Pillow, NumPy and websockets installed. Model calls are simulated.

For live measurements, export BRIDGE_API_KEY and run on the trusted VPS with
an input photo. This submits 12 real jobs by default, including one warmup per
profile. The output directory contains private PNGs and results.jsonl.
Compare runs with identical prompts, seeds and resolution budgets when changing weights.
Bridge log entries named edit_metrics separate preprocessing, upload, ComfyUI
(including queue and result download) and output processing.

```bash
python bridge/benchmark.py photo.png --url http://172.16.0.1:3085/v1 \
  --segment "trousers" --prompt "photorealistic blue denim jeans"
```

## Notes / gotchas encoded here

- `LoadImage` returns `MASK = 1 - alpha` → upload alpha = **inverted** SAM mask.
- SAM: cache image embeddings only (+ `original_sizes`, `reshaped_input_sizes`); compute
  `input_boxes` per call; use `post_process_masks(..., reshaped_input_sizes)`.
- FLUX Fill takes **positive descriptions**, not editing instructions (`to_fill_prompt`).
- Segmentation phrase is a separate field (`segmentation_prompt`), never taken from a pure
  description prompt (otherwise no mask → HTTP 422 by default).
- Never restart the bridge while a generation is in flight.
- HaiShare shared GPUs: `HAISHARE_IDLE_RELEASE_DWELL_MS` / `HAISHARE_LOAD_HOLD_MS` (see
  `start_comfy.sh`) prolong the GPU window across idle gaps; forced preemption still happens.
