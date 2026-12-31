# hostgpu — FLUX Fill / MOSS image-editing GPU node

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
curl -fsSL https://raw.githubusercontent.com/toksz/hostgpu/main/bootstrap.sh | bash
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

Pipeline for every edit: independent SAM segmentation phrase → CLIPSeg + SAM mask (cached) →
16-aligned crop with 10 % margin (adaptive +10 px for baggy/loose wording) → RGBA upload with
inverted alpha (ComfyUI `LoadImage mask = 1-alpha`) → InpaintModelConditioning →
FLUX Fill → decode → inward-feathered alpha clamped to the binary mask → paste back →
`outside_changed = 0.000000` check → debug artifacts in `state/debug/<tag>/`.

## Notes / gotchas encoded here

- `LoadImage` returns `MASK = 1 - alpha` → upload alpha = **inverted** SAM mask.
- SAM: cache image embeddings only (+ `original_sizes`, `reshaped_input_sizes`); compute
  `input_boxes` per call; use `post_process_masks(..., reshaped_input_sizes)`.
- FLUX Fill takes **positive descriptions**, not editing instructions (`to_fill_prompt`).
- Segmentation phrase is a separate field (`segmentation_prompt`), never taken from a pure
  description prompt (otherwise no mask → full-image fallback).
- Never restart the bridge while a generation is in flight.
- HaiShare shared GPUs: `HAISHARE_IDLE_RELEASE_DWELL_MS` / `HAISHARE_LOAD_HOLD_MS` (see
  `start_comfy.sh`) prolong the GPU window across idle gaps; forced preemption still happens.
