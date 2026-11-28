# Sourced by the job scripts: environment, and the profile that matches the GPU memory SLURM gave this job.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
. .venv/bin/activate
export HF_HOME="$PWD/.hf_cache"
export HF_HUB_OFFLINE=1            # models were downloaded on the login node by setup_env.sh
export PYTHONUNBUFFERED=1           # log lines appear immediately
export OMP_NUM_THREADS=4
echo "job ${SLURM_JOB_ID:-local} on $(hostname), GPU: ${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi -L || true
GPU_GB=$(python3 -c "import torch;print(int(torch.cuda.get_device_properties(0).total_memory/2**30) if torch.cuda.is_available() else 0)")
echo "GPU memory visible to this job: ${GPU_GB} GB"
if   [ "$GPU_GB" -ge 35 ]; then PROFILE=a100_40gb; CONFIG=configs/cluster_a100.yaml;      EDGE_BATCH=16; FP_BATCH=256; VAE_SIDE=768
elif [ "$GPU_GB" -ge 18 ]; then PROFILE=a100_20gb; CONFIG=configs/cluster_a100_20gb.yaml; EDGE_BATCH=8;  FP_BATCH=128; VAE_SIDE=640
elif [ "$GPU_GB" -ge 9 ];  then PROFILE=a100_10gb; CONFIG=configs/cluster_a100_10gb.yaml; EDGE_BATCH=4;  FP_BATCH=64;  VAE_SIDE=512
else echo "ERROR: ${GPU_GB} GB GPU is too small (or no GPU). Request --gres=gpu:a100:1, a100_3g.20gb or a100_2g.10gb."; exit 1
fi
echo "profile: $PROFILE  config: $CONFIG"
COMMON_ARGS="--preset laptop --base-config $CONFIG --with-vae --vae-max-side $VAE_SIDE \
  --skip casia2 sagid coco_real cocoglide_test chameleon_test wildrf_test synthbuster_test \
  --forensic-dir runs/forensic_$PROFILE --edge-batch $EDGE_BATCH --fp-batch $FP_BATCH"
python3 scripts/check_data.py data/train.csv data/val.csv data/manifests/*.csv
