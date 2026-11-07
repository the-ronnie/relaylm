# Source this on Ada (login or compute node) to get the RelayLM environment:
#   source scripts/ada_env.sh
# Home has little free space, so model weights live on /share1. /share1 limits the number
# of files, so the conda env stays in home.
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate relaylm
export HF_HOME="/share1/$USER/hf_cache"
export PIP_NO_CACHE_DIR=1
# Compute nodes read weights from the cache only; download on the login node first
# (scripts/download_model.sh).
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  export HF_HUB_OFFLINE=1
  export RELAYLM_PORT_BASE=$((20000 + SLURM_JOB_ID % 20000))
fi
