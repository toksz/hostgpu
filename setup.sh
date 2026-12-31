#!/usr/bin/env bash
# GPU node bootstrap for the FLUX Fill / MOSS ComfyUI image pipeline.
# Tested on Ubuntu 24.04 + NVIDIA RTX 5090 (32 GB), driver 580, CUDA 12.8 wheels.
set -Eeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMFY="${COMFYUI_DIR:-$HOME/comfyui}"
COMFY_COMMIT="507b58302b1a4c466d64be50aca5173c88c30da6"   # verified ComfyUI 0.50 state
GGUF_NODE_COMMIT="6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
PY="$COMFY/.venv-moss/bin/python"

echo "== [1/6] System packages"
sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git curl python3 python3-venv python3-pip

echo "== [2/6] ComfyUI @ $COMFY_COMMIT"
if [ ! -f "$COMFY/main.py" ]; then
  git clone https://github.com/Comfy-Org/ComfyUI.git "$COMFY"
fi
git -C "$COMFY" fetch -q --all || true
git -C "$COMFY" checkout -q "$COMFY_COMMIT"

echo "== [3/6] Python venv (torch cu128 + requirements + transformers/gguf)"
if [ ! -x "$PY" ]; then
  python3 -m venv "$COMFY/.venv-moss"
  "$PY" -m pip install -q -U pip
  "$PY" -m pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
  "$PY" -m pip install -q -r "$COMFY/requirements.txt"
  "$PY" -m pip install -q transformers gguf
fi
"$PY" - <<'PY'
import torch
assert torch.cuda.is_available(), "Keine CUDA-GPU sichtbar"
print("CUDA OK:", torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PY

echo "== [4/6] ComfyUI-GGUF custom node"
mkdir -p "$COMFY/custom_nodes"
if [ ! -d "$COMFY/custom_nodes/ComfyUI-GGUF" ]; then
  git clone https://github.com/city96/ComfyUI-GGUF "$COMFY/custom_nodes/ComfyUI-GGUF"
fi
git -C "$COMFY/custom_nodes/ComfyUI-GGUF" checkout -q "$GGUF_NODE_COMMIT"

echo "== [5/6] Model downloads (~35 GB total)"
mkdir -p "$COMFY/models/unet" "$COMFY/models/diffusion_models" "$COMFY/models/text_encoders" \
         "$COMFY/models/vae" "$COMFY/models/loras" "$COMFY/user/default/workflows"
dl() { # dl <url> <dest>
  local url="$1" dest="$2"
  local part="$dest.part" expected=""
  if [[ -n "${MODEL_SHA256_FILE:-}" ]]; then
    expected=$(awk -v name="$(basename "$dest")" '$2 == name {print $1; exit}' "$MODEL_SHA256_FILE")
    [[ "$expected" =~ ^[[:xdigit:]]{64}$ ]] || { echo "Missing checksum for $dest" >&2; return 1; }
  fi
  if [[ -s "$dest" ]]; then
    if [[ -n "$expected" ]]; then
      printf '%s  %s\n' "$expected" "$dest" | sha256sum -c -
    fi
    return 0
  fi
  echo "  get: $(basename "$dest")"
  curl -fL -C - --retry 5 --connect-timeout 25 -sS -o "$part" "$url"
  [[ -s "$part" ]] || return 1
  if [[ -n "$expected" ]] && ! printf '%s  %s\n' "$expected" "$part" | sha256sum -c -; then
    mv "$part" "$part.invalid"
    return 1
  fi
  mv "$part" "$dest"
}
MOSS=https://huggingface.co/Comfy-Org/MOSS-Image/resolve/2929efe3cdd506c0a430bcfca70a9a8d805cc095
dl "$MOSS/diffusion_models/moss_image_sft_int8_convrot.safetensors" "$COMFY/models/diffusion_models/moss_image_sft_int8_convrot.safetensors"
dl "$MOSS/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"          "$COMFY/models/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"
dl "$MOSS/vae/flux2-vae_small.safetensors"                         "$COMFY/models/vae/flux2-vae_small.safetensors"
dl "$MOSS/loras/moss_image_edit_lora_rank_64_bf16.safetensors"     "$COMFY/models/loras/moss_image_edit_lora_rank_64_bf16.safetensors"
dl "https://huggingface.co/axiomofmind/Moss-image-nsfw-uncensored-lora/resolve/main/MOSS-Image-NSFW-Uncensored-LoRA-ComfyUI.safetensors" \
   "$COMFY/models/loras/MOSS-Image-NSFW-Uncensored-LoRA-ComfyUI.safetensors"
dl "https://huggingface.co/YarvixPA/FLUX.1-Fill-dev-GGUF/resolve/main/flux1-fill-dev-Q4_K_S.gguf" \
   "$COMFY/models/unet/flux1-fill-dev-Q4_K_S.gguf"
for quant in ${FILL_EXTRA_QUANTS:-}; do
  case "$quant" in
    Q6_K|Q8_0) dl "https://huggingface.co/YarvixPA/FLUX.1-Fill-dev-GGUF/resolve/main/flux1-fill-dev-$quant.gguf" \
      "$COMFY/models/unet/flux1-fill-dev-$quant.gguf" ;;
    *) echo "Unsupported Fill quantization: $quant" >&2; exit 1 ;;
  esac
done
dl "https://huggingface.co/QuantStack/FLUX.1-Kontext-dev-GGUF/resolve/main/flux1-kontext-dev-Q4_K_M.gguf" \
   "$COMFY/models/unet/flux1-kontext-dev-Q4_K_M.gguf"
dl "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors" \
   "$COMFY/models/text_encoders/clip_l.safetensors"
dl "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn_scaled.safetensors" \
   "$COMFY/models/text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors"
dl "https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors" \
   "$COMFY/models/vae/ae.safetensors"
for wf in "$REPO_DIR"/bridge/workflows/*.json; do cp -f "$wf" "$COMFY/user/default/workflows/"; done

echo "== [6/6] Install node helpers + start services"
install -m 0755 "$REPO_DIR/gpu/start_comfy.sh" "$HOME/start_comfy.sh"
install -m 0644 "$REPO_DIR/gpu/mask_srv.py"    "$HOME/mask_srv.py"
install -m 0644 "$REPO_DIR/gpu/logtail.py"     "$HOME/logtail.py"
install -m 0755 "$REPO_DIR/gpu/install-moss.sh" "$HOME/install-moss.sh" 2>/dev/null || true

port_up() { (echo > /dev/tcp/127.0.0.1/"$1") 2>/dev/null; }
if ! port_up 8188; then
  (setsid nohup "$HOME/start_comfy.sh" > /dev/null 2>&1 < /dev/null &)
  for i in $(seq 1 45); do sleep 2; port_up 8188 && break; done
fi
if ! port_up 8898; then
  (setsid nohup "$COMFY/.venv-moss/bin/python" "$HOME/mask_srv.py" > "$HOME/mask_srv.log" 2>&1 < /dev/null &)
fi
if ! port_up 8899; then
  (setsid nohup python3 "$HOME/logtail.py" > /dev/null 2>&1 < /dev/null &)
fi
port_up 8188 && echo "ComfyUI   : OK (127.0.0.1:8188)" || echo "ComfyUI   : FAILED — see ~/comfyui/comfy2.log"
port_up 8898 && echo "mask_srv  : OK (127.0.0.1:8898)" || echo "mask_srv  : FAILED — see ~/mask_srv.log"
port_up 8899 && echo "logtail   : OK (127.0.0.1:8899)" || echo "logtail   : FAILED"

cat <<EOF

GPU node ready.
VPS side (tunnel + bridge + Open WebUI): see docs/VPS.md in this repo.
SSH targets for the tunnel:  8188 -> ComfyUI, 8898 -> mask service, 8899 -> log tail.
EOF
