#!/bin/bash
# STEP 0. One-time setup on the LOGIN node (installing and downloading is fine there; training is not).
#   export HF_TOKEN=hf_...      # a Hugging Face token whose account accepted the DINOv3 license
#   bash cluster/setup_env.sh
set -e
cd "$(dirname "$0")/.."
: "${HF_TOKEN:?export HF_TOKEN=hf_... first (huggingface.co/settings/tokens)}"
export PIP_NO_CACHE_DIR=1           # saves several GB of your disk quota
python3 -m venv .venv || { echo "python3-venv missing: try 'python3 -m pip install --user virtualenv && python3 -m virtualenv .venv'"; exit 1; }
. .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision       # the default Linux wheels bundle CUDA 12 and run on the A100
pip install -r requirements.txt
# Download every model now, so jobs run offline (compute nodes may have no internet).
export HF_HOME="$PWD/.hf_cache"
python3 - <<'P'
from huggingface_hub import snapshot_download
for repo in ["facebook/dinov3-vitb16-pretrain-lvd1689m", "facebook/dinov3-vits16-pretrain-lvd1689m",
             "stabilityai/sd-vae-ft-mse", "stabilityai/sdxl-vae"]:
    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    print("downloaded", repo)
P
python3 -c "import torch, transformers, diffusers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| diffusers', diffusers.__version__)"
python3 scripts/check_data.py data/train.csv data/val.csv data/manifests/*.csv
du -sh .venv .hf_cache data 2>/dev/null
echo "Setup OK. Next: sbatch cluster/smoke.sbatch"
