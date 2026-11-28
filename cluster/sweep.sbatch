#!/bin/bash
# STEP 2 (recommended). Find the best training mix: trains the forensic CNNs once (reused by the full run), then
# 4 short runs (3 epochs each) with different shares of real / fully generated / edited images, and keeps the
# one with the best held-out validation score in runs/best_mix_<profile>.txt. About 6-10 h on a full A100.
# Use the same --gres as the smoke test that passed. If stopped, submit again: finished runs are reused.
#SBATCH --job-name=aigi_sweep
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=16
#SBATCH --mem=96000
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/sweep_%j.out
#SBATCH --error=logs/sweep_%j.err
set -e
. cluster/common.sh
for TAG in mix40 balanced real50 natural; do
  TW=$(python3 -c "import sys; sys.path.insert(0, 'scripts'); from pick_mix import MIXES; print(MIXES['$TAG'])")
  python3 scripts/run_all.py $COMMON_ARGS --run-name "sweep_${TAG}_$PROFILE" --type-weights "$TW" \
      --edge-epochs 10 --fp-pairs 12000 --fp-epochs 20 --np-steps 4000 --epochs 3 --train-only
done
python3 scripts/pick_mix.py --profile "$PROFILE"
echo "SWEEP_OK profile=$PROFILE best=$(cat runs/best_mix_$PROFILE.txt)"
