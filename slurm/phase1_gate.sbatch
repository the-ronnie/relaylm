#!/bin/bash
# Phase 1 gate on one 4-GPU node: 3 stages + standby, golden match and micro-batch speedup.
#   sbatch --constraint=2080ti slurm/phase1_gate.sbatch
#   sbatch --nodelist=<untagged 4-GPU node> slurm/phase1_gate.sbatch   # GTX 1080 Ti
#SBATCH --job-name=relaylm-phase1
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/ada_env.sh

echo "node $(hostname), job $SLURM_JOB_ID, ports from $RELAYLM_PORT_BASE"
nvidia-smi --query-gpu=index,name --format=csv,noheader
scripts/download_model.sh Qwen/Qwen2.5-0.5B 060db6499f32faf8b98477b0a26969ef7d8b9987 > /dev/null
python scripts/phase1_gate.py --config configs/local.toml
