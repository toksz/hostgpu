#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "Fehler in Zeile $LINENO" >&2' ERR
root=${COMFYUI_DIR:-"$HOME/comfyui"}
die(){ echo "$*" >&2; exit 1; }
for tool in git curl python3 sha256sum flock; do
  command -v "$tool" >/dev/null || die "Fehlt: $tool"
done
mkdir -p "$(dirname "$root")"
exec 9>"$root.install.lock"
flock -n 9 || die "Installation läuft bereits."
if [[ ! -f "$root/main.py" ]]; then
  git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git "$root" ||
    die "Clone fehlgeschlagen. Bei belegtem Ziel COMFYUI_DIR auf einen freien Pfad setzen."
fi
cd "$root"
[[ -f requirements.txt && -d comfy ]] || die "Kein ComfyUI-Verzeichnis"
py=.venv-moss/bin/python
[[ -x $py ]] || python3 -m venv .venv-moss
if [[ ! -f .venv-moss/installed ]] || ! sha256sum -c --status .venv-moss/installed; then
  "$py" -m pip install -U pip
  "$py" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
  "$py" -m pip install -r requirements.txt
  sha256sum requirements.txt > .venv-moss/installed
fi
"$py" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("Keine CUDA-GPU sichtbar. Treiber und GPU-Zugriff prüfen.")
print(torch.cuda.get_device_name(), torch.ones(1, device="cuda").sum().item())
PY

valid(){ [[ -f $1 ]] && printf '%s  %s\n' "$2" "$1" | sha256sum -c --status; }
fetch(){
  local url=$1 dest=$2 hash=$3 part="$2.part"
  mkdir -p "$(dirname "$dest")"
  if [[ -e $dest ]]; then
    valid "$dest" "$hash" || die "Abweichende Datei bleibt erhalten: $dest"
    return 0
  fi
  if ! valid "$part" "$hash"; then
    curl -fLSs --show-error --retry 5 --connect-timeout 25 --speed-limit 1024 --speed-time 120 -C - -o "$part" "$url" || {
      echo "Download unterbrochen: $part. Skript erneut starten." >&2
      return 1
    }
  fi
  if ! valid "$part" "$hash"; then
    mv "$part" "$part.invalid.$$"
    die "Prüfsumme falsch: $dest. Bitte erneut starten."
  fi
  mv "$part" "$dest"
}
base=https://huggingface.co/Comfy-Org/MOSS-Image/resolve/2929efe3cdd506c0a430bcfca70a9a8d805cc095
model(){ echo "Prüfe/lade $1"; fetch "$base/$1" "models/$1" "$2"; }
model diffusion_models/moss_image_sft_int8_convrot.safetensors b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f
model text_encoders/qwen3.5_9b_w4a8_gptq.safetensors 4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c
model vae/flux2-vae_small.safetensors d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b
if [[ ${INSTALL_LORA:-1} == 1 ]]; then
  file=MOSS-Image-NSFW-Uncensored-LoRA-ComfyUI.safetensors
  fetch "https://huggingface.co/axiomofmind/Moss-image-nsfw-uncensored-lora/resolve/main/$file" "models/loras/$file" 4480e3154fd663d5ee6daa86ac59d0fd211ce495b9dfeedfb914c38f777f3a0b
fi
for name in t2i t2i_bboxes; do
  file=image_moss_image_$name.json
  dest=user/default/workflows/$file
  if [[ ! -e $dest ]]; then
    mkdir -p user/default/workflows
    curl -fsSL --retry 4 "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/$file" -o "$dest.part"
    "$py" - "$dest.part" <<'PY'
import json,sys
data=json.load(open(sys.argv[1],encoding="utf-8"))
if not data.get("nodes") or "moss_image_sft_int8_convrot.safetensors" not in str(data):
    raise SystemExit("Unpassender MOSS-Workflow")
PY
    mv "$dest.part" "$dest"
  fi
done
exec 9>&-
exec "$py" main.py --listen 127.0.0.1 --port "${PORT:-8188}"
