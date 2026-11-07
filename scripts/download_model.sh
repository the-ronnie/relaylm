#!/usr/bin/env bash
# Download model weights into the Hugging Face cache. On Ada, run this on the login node:
# compute nodes may have no internet access.
#   scripts/download_model.sh Qwen/Qwen2.5-0.5B
set -euo pipefail
MODEL=${1:-Qwen/Qwen2.5-0.5B}
echo "HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}"
huggingface-cli download "$MODEL" --exclude "*.bin" "*.pth" "*.gguf"
