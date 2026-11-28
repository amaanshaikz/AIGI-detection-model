#!/bin/bash
# STEP 1. Short end-to-end check (about 1-3 h, most of it the one-time VAE copies, which later jobs reuse).
# Every stage runs once at the largest crop and batch size, so if this passes the other jobs fit in GPU memory.
#   sbatch cluster/smoke.sbatch                                   (full 40 GB A100)
#   sbatch --gres=gpu:a100_3g.20gb:1 cluster/smoke.sbatch         (if no full A100 is free)
#SBATCH --job-name=aigi_smoke
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=16
#SBATCH --mem=96000
#SBATCH --time=06:00:00
#SBATCH --output=logs/smoke_%j.out
#SBATCH --error=logs/smoke_%j.err
set -e
. cluster/common.sh
# own run and forensic folders, so nothing from this short test is reused by the real runs
python3 scripts/run_all.py $COMMON_ARGS --run-name "smoke_$PROFILE" --forensic-dir "runs/forensic_smoke_$PROFILE" --redo \
    --edge-epochs 1 --fp-pairs 300 --fp-epochs 1 --np-steps 50 --epochs 1 --report-levels 2
echo "SMOKE_OK profile=$PROFILE"
