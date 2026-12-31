#!/bin/bash
cd /home/ubuntu/comfyui
export HAISHARE_IDLE_RELEASE_DWELL_MS=1200000
export HAISHARE_LOAD_HOLD_MS=1200000
exec .venv-moss/bin/python main.py --listen 127.0.0.1 --port 8188 >> /home/ubuntu/comfyui/comfy2.log 2>&1
