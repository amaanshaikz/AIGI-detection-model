#!/bin/bash
# Laptop rehearsal of the cluster flow (cluster/sweep.sbatch + cluster/run.sbatch), on the slice in data_test/.
# Real DINOv3 ViT-S backbone and real VAEs; tiny data and models so it runs on a CPU. It cannot check GPU memory.
set -e
cd "$(dirname "$0")/.."
export PROFILE=testfull PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
COMMON_ARGS="--preset laptop --data data_test --base-config configs/test_full.yaml --with-vae --vae-max-side 256 \
  --skip casia2 sagid coco_real cocoglide_test chameleon_test wildrf_test synthbuster_test \
  --forensic-dir runs/forensic_$PROFILE --edge-batch 4 --fp-batch 8 --fp-queue 64 --fp-topk 8 \
  --edge-epochs 1 --fp-pairs 24 --fp-epochs 1 --np-steps 10 --np-groups 4 --np-per-group 2"
python3 scripts/check_data.py data_test/manifests/*.csv
for TAG in mix40 balanced real50 natural; do      # as in cluster/sweep.sbatch
  TW=$(python3 -c "import sys; sys.path.insert(0, 'scripts'); from pick_mix import MIXES; print(MIXES['$TAG'])")
  python3 scripts/run_all.py $COMMON_ARGS --run-name "sweep_${TAG}_$PROFILE" --type-weights "$TW" --train-only
done
python3 scripts/pick_mix.py --profile "$PROFILE"
MIX=()                                            # as in cluster/run.sbatch
if [ -f "runs/best_mix_$PROFILE.txt" ]; then MIX=(--type-weights "$(cat runs/best_mix_$PROFILE.txt)"); echo "training mix from the sweep: ${MIX[1]}"; fi
python3 scripts/run_all.py $COMMON_ARGS --run-name "main_$PROFILE" "${MIX[@]}" --report-levels 2
python3 scripts/check_data.py data_test/train_alts.csv
python3 -I - <<'P'   # the VAE step must keep the source column, or weighted sampling cannot soften big sources
import csv
rows = list(csv.DictReader(open("data_test/train_alts.csv")))
assert rows and all(r.get("method") for r in rows), "train_alts.csv lost its method (source) column"
assert any(r["alts"] for r in rows if r["type"] == "real"), "no VAE copies attached to real rows"
print("train_alts.csv ok:", len(rows), "rows,", sum(bool(r["alts"]) for r in rows), "with VAE copies")
P
echo FULLFLOW_OK
