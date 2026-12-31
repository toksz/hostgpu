#!/bin/bash
set -e
cd /home/ubuntu/comfyui
curl -fL -C - -sS -o models/unet/flux1-kontext-dev-Q4_K_M.gguf "https://huggingface.co/QuantStack/FLUX.1-Kontext-dev-GGUF/resolve/main/flux1-kontext-dev-Q4_K_M.gguf"
curl -fL -C - -sS -o models/text_encoders/clip_l.safetensors "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors"
curl -fL -C - -sS -o models/text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn_scaled.safetensors"
curl -fL -C - -sS -o models/vae/ae.safetensors "https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors"
echo KONTEXT_DL_DONE
