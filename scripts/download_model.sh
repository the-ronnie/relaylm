#!/usr/bin/env bash
# Download model weights into the Hugging Face cache ($HF_HOME). On Ada, SLURM jobs call
# this themselves: compute nodes have internet and cache weights on their local /scratch.
#   scripts/download_model.sh Qwen/Qwen2.5-0.5B
set -euo pipefail
MODEL=${1:-Qwen/Qwen2.5-0.5B}
echo "HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}"
huggingface-cli download "$MODEL" --exclude "*.bin" "*.pth" "*.gguf"
