#!/bin/bash
# STEP 3. The full run: VAE copies -> edge prior -> fingerprint CNN -> noise print -> train -> calibrate -> reports.
# Uses the mix chosen by cluster/sweep.sbatch if it ran (runs/best_mix_<profile>.txt), else the config's default
# (40% real, 25% fully generated, 35% edited). Estimated 10-20 h on a full A100, longer on a MIG slice.
# Use the SAME --gres as the smoke test. If the job stops, submit it again: finished stages are reused and training
# resumes from runs/main_<profile>/last.pt.
#SBATCH --job-name=aigi
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=16
#SBATCH --mem=96000
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/aigi_%j.out
#SBATCH --error=logs/aigi_%j.err
set -e
. cluster/common.sh
MIX=()
if [ -f "runs/best_mix_$PROFILE.txt" ]; then
  MIX=(--type-weights "$(cat runs/best_mix_$PROFILE.txt)"); echo "training mix from the sweep: ${MIX[1]}"
else
  echo "no sweep result: using the config's default training mix"
fi
python3 scripts/run_all.py $COMMON_ARGS --run-name "main_$PROFILE" "${MIX[@]}" \
    --edge-epochs 10 --fp-pairs 12000 --fp-epochs 20 --np-steps 4000
echo "RUN_OK profile=$PROFILE"
