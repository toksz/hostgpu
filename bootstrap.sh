#!/usr/bin/env bash
# One-liner bootstrap:  curl -fsSL https://raw.githubusercontent.com/toksz/hostgpu/main/bootstrap.sh | bash
set -Eeuo pipefail
DEST="${HOSTGPU_DIR:-$HOME/hostgpu}"
if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/toksz/hostgpu.git "$DEST"
else
  git -C "$DEST" pull -q --ff-only || true
fi
exec bash "$DEST/setup.sh"
