#!/usr/bin/env bash
# Upgrade an existing bridge. The operator controls the service restart.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${BRIDGE_DIR:-/srv/openai-image-bridge}
env_file="$dest/bridge.env"
[[ $EUID -eq 0 ]] || { echo "Run with sudo" >&2; exit 1; }
test -f "$dest/bridge.py" && test -f "$env_file" || { echo "Existing bridge required" >&2; exit 1; }
getent group imgbridge >/dev/null
python3 -m py_compile bridge/bridge.py bridge/studio_api.py
umask 077
backup=$(mktemp -d /root/hostgpu-studio.XXXXXXXX)
echo "Backup: $backup"
for path in bridge.py bridge.env studio studio_api.py; do
    if [[ -e "$dest/$path" ]]; then cp -a "$dest/$path" "$backup/"; fi
done
install -d -m 755 "$dest/studio/prompts"
install -m 644 bridge/studio/*.{html,css,json,js} "$dest/studio/"
install -m 644 bridge/studio/prompts/*.txt "$dest/studio/prompts/"
for path in studio_api.py bridge.py; do
    install -m 644 "bridge/$path" "$dest/$path.new"
    mv "$dest/$path.new" "$dest/$path"
done
python3 - "$env_file" <<'PY'
from pathlib import Path
import os, re, secrets, sys
p=Path(sys.argv[1])
text=p.read_text()
defaults={line.split("=",1)[0]:line.split("=",1)[1] for line in
          Path("bridge/bridge.env.example").read_text().splitlines() if line.startswith("STUDIO_")}
defaults["STUDIO_KEY"]=secrets.token_hex(32)
for name,value in defaults.items():
    pattern=rf"(?m)^{name}=(.*)$"
    match=re.search(pattern,text)
    if not match:
        text+="\n"+name+"="+value
    elif name=="STUDIO_KEY" and not match[1].strip().strip("\"'"):
        text=re.sub(pattern,name+"="+value,text)
tmp=p.with_suffix(".env.new")
tmp.write_text(text.rstrip()+"\n")
os.chown(tmp,p.stat().st_uid,p.stat().st_gid)
tmp.chmod(p.stat().st_mode & 0o640)
tmp.replace(p)
PY
echo "Review STUDIO_* in $env_file. Restart your bridge only once the queue is empty."
