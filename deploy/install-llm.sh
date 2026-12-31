#!/usr/bin/env bash
# Optional CPU assistant, independent of the GPU workers.
set -euo pipefail
cd "$(dirname "$0")"
[[ $EUID -eq 0 ]] || { echo "Run with sudo" >&2; exit 1; }
id imgbridge >/dev/null
test -x /usr/local/bin/llama-server || { echo "Install llama-server at /usr/local/bin first" >&2; exit 1; }
dest=/opt/hostgpu-llm
install -d -m 755 "$dest"
repo=noctrex/Huihui-Qwen3-VL-4B-Instruct-abliterated-GGUF
revision=$(curl -fsSL "https://huggingface.co/api/models/$repo" | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])')
[[ $revision =~ ^[0-9a-f]{40}$ ]]
fetch_weight() {
    local file="$1" target="$dest/$2" hash
    hash=$(curl -fsSL "https://huggingface.co/$repo/raw/$revision/$file" | awk -F: '/^oid sha256:/ {print $2}')
    [[ $hash =~ ^[a-f0-9]{64}$ ]] || { echo "Missing LFS checksum for $file" >&2; exit 1; }
    if [[ -f $target ]]; then
        printf '%s  %s\n' "$hash" "$target" | sha256sum -c -
        return
    fi
    curl -fL --retry 4 -C - "https://huggingface.co/$repo/resolve/$revision/$file" -o "$target.$revision.part"
    printf '%s  %s\n' "$hash" "$target.$revision.part" | sha256sum -c -
    chmod 644 "$target.$revision.part"
    mv "$target.$revision.part" "$target"
}
fetch_weight Huihui-Qwen3-VL-4B-Instruct-abliterated-Q4_K_M.gguf model.gguf
fetch_weight mmproj-F32.gguf mmproj.gguf
printf '%s\n' "$revision" > "$dest/revision"
install -m 644 studio-llm.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now studio-llm.service
curl -fsS --retry 30 --retry-connrefused --retry-delay 2 http://127.0.0.1:8081/health
