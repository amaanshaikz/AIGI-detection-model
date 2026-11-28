# Training aigi-detloc on the Mahindra DGX A100 (student account)

This is the end-to-end plan, from this laptop to a trained model and test reports. Do the steps in order. Every
command is in a box you can copy and paste.

## What you will get

| Output | Where | What it is |
| --- | --- | --- |
| Best training mix | `runs/best_mix_<profile>.txt` | Chosen by the sweep (Step 4): share of real / fully generated / edited images |
| Trained model | `runs/main_<profile>/best.pt` | The best epoch on held-out validation data (EMA weights) |
| Thresholds | `runs/main_<profile>/thresholds.json` | Fake/real and mask cut-offs, chosen on validation data |
| Training curve | `runs/main_<profile>/history.csv` | Loss, validation AUC and mask F1 per epoch |
| Test reports | `report/main_<profile>/<test set>/report.html` | Results on 2 test sets the model never saw |

The two test sets are `openfake_test` (unseen generators) and `sofake_ood_test` (out-of-distribution social-media
images). `<profile>` is set by the GPU you get: `a100_40gb`, `a100_20gb` or `a100_10gb`.

## The limits you work within (student account)

- 1 GPU per job (a MIG slice counts as one GPU), 32 CPUs, 256 GB RAM, **7 days** per job, **70 GB disk**.
- GPU choices: a full `a100` (40 GB) is best, but only 7 exist across both machines. The next best is a
  `a100_3g.20gb` or `a100_4g.20gb` slice, then `a100_2g.10gb`. **The 5 GB slice is too small for this model.**
- Access only from the Mahindra network. Never run training on the login node; always use `sbatch`.

### Disk plan (70 GB)

| Item | Size |
| --- | --- |
| Data (extracted) | 13 GB |
| The `.tar` while you extract it (delete it right after) | 13 GB, temporary |
| Python environment (`.venv`) | about 7 GB |
| Downloaded models (`.hf_cache`) | about 1.5 GB |
| VAE copies of the real images (made by the first job) | 6-10 GB |
| Fingerprint pairs | about 3 GB |
| Checkpoints, logs, reports (smoke, 4 sweep runs, main run) | about 3 GB |
| **Total after setup** | **about 35-40 GB** |

Check with `du -sh ~` at any time.

---

## Step 0. Before you go to the cluster (once)

1. **Ask the HPC admin two questions.** Email `aman.iftekhar@mahindrauniversity.edu.in` from your MU email.
   - "Can a student account request a full A100 (`--gres=gpu:a100:1`) or a 20 GB MIG slice on `gpu_student`?"
   - "Do the compute nodes have internet access?" The setup downloads everything on the login node, so jobs work
     either way. Knowing this helps when something fails.
2. **Hugging Face token.**
   - Log in at huggingface.co with the account that accepted the DINOv3 license (you already have access).
   - Create a **Read** token at huggingface.co/settings/tokens.
   - Keep it private.
3. **The data bundle** is already built on this laptop: `aigi_data_bundle.tar` (13 GB). If you change the data,
   rebuild it:
   ```bash
   sh scripts/package_data.sh
   ```

## Step 1. Copy the code and data to the cluster

On this laptop, connected to the Mahindra network. Replace `<user>` with your DGX user id.

```bash
ssh <user>@10.59.121.172 "mkdir -p ~/aigi"
```
```bash
rsync -avP --exclude data --exclude data_mini --exclude runs --exclude report --exclude .venv --exclude .hf_cache --exclude aigi_data_bundle.tar --exclude .git ./ <user>@10.59.121.172:~/aigi/
```
```bash
rsync -avP aigi_data_bundle.tar <user>@10.59.121.172:~/aigi/
```

If the copy breaks, run the same command again; `rsync -P` resumes where it stopped.

Then on the cluster:

```bash
ssh <user>@10.59.121.172
```
```bash
cd ~/aigi && tar -xf aigi_data_bundle.tar && rm aigi_data_bundle.tar
```

## Step 2. Set up the environment (login node, about 15 minutes)

```bash
cd ~/aigi
export HF_TOKEN=hf_your_token_here
bash cluster/setup_env.sh
```

It ends with `Setup OK`, after it:
- installed PyTorch and the requirements,
- downloaded DINOv3 and the two VAEs,
- checked every data file.

If `python3 -m venv` fails, see Troubleshooting.

## Step 3. Smoke test (1-3 hours)

This runs every stage once, briefly, at the largest memory setting. It also makes the VAE copies once, which takes
most of its time and which the full run reuses. **Do not skip it.** It catches memory, path and download problems
in a couple of hours instead of a day.

```bash
cd ~/aigi && sbatch cluster/smoke.sbatch
```

If no full A100 is free (the job waits for a long time in `squeue`), ask for a 20 GB slice instead. Cancel the
waiting job with `scancel <jobid>`, then:

```bash
sbatch --gres=gpu:a100_3g.20gb:1 cluster/smoke.sbatch
```

Watch it:

```bash
squeue -u $USER
```
```bash
tail -f logs/smoke_<jobid>.out
```

It passed when the last line is `SMOKE_OK profile=...`. The profile line near the top says which settings it chose
for the GPU you got. If it failed, look at `logs/smoke_<jobid>.err` and the Troubleshooting table.

## Step 4. Find the best training mix (about 6-10 hours on a full A100)

The training data is 29% real, 52% fully generated and 18% edited. Which share of each the model should see in
training changes the results:
- More **real** images lower false alarms.
- More **edited** images (the only ones with a partial mask) teach the mask head where edits begin and end.

Instead of guessing, this job tries four mixes and keeps the one with the best held-out validation score. That
score is the mean of detection AUC and mask F1, the same one training uses to pick its best epoch.

| Mix | real | fully generated | edited |
| --- | --- | --- | --- |
| `mix40` (default if you skip this step) | 40% | 25% | 35% |
| `balanced` | 33% | 33% | 33% |
| `real50` | 50% | 20% | 30% |
| `natural` (as in the data) | 29% | 52% | 18% |

Inside each type, big source datasets are toned down (`source_power: 0.5`), so SID-Set does not crowd out the
other generators.

This job also trains the three forensic CNNs once (edge prior, fingerprint, noise print), and the full run reuses
them. Each mix trains for 3 epochs.

```bash
cd ~/aigi && sbatch cluster/sweep.sbatch
```

The job ends with `SWEEP_OK ... best=...`. The comparison table is in `runs/sweep_<profile>.csv`:

```bash
cat runs/sweep_*.csv
```

You can skip this step: the full run then uses `mix40`. Running it is better and gives you a table for your report.

## Step 5. Full training run (about 10-20 hours on a full A100; longer on a slice)

It uses the mix the sweep chose (it prints `training mix from the sweep: ...`). Submit it with **the same `--gres`
as the smoke test that passed**:

```bash
cd ~/aigi && sbatch cluster/run.sbatch
```

(or `sbatch --gres=gpu:a100_3g.20gb:1 cluster/run.sbatch`).

Follow it with `tail -f logs/aigi_<jobid>.out`. You will see the stages `2/7` to `7/7`. During training there is one
line per 50 steps and, after each epoch:

```
epoch 3: held-out AUC 0.9412  partial-edit pixel F1 0.5873
```

**If the job stops** (time limit, node problem, you cancelled it), submit the same command again. Finished stages are
reused (`=== reusing ...`) and training continues from the last finished epoch.

## Step 6. Read the results

On the cluster:

```bash
cat runs/main_*/history.csv
```
```bash
cat report/main_*/*/results.json | head -60
```

Copy the reports to the laptop to open them in a browser (run on the laptop):

```bash
rsync -avP <user>@10.59.121.172:~/aigi/report ./ && rsync -avP <user>@10.59.121.172:~/aigi/runs/main_a100_40gb/{best.pt,thresholds.json,history.csv} ./runs_cluster/
```

(Use your profile name in the second command.) Then open `report/main_*/openfake_test/report.html`.

### How to judge the results

| Number | Meaning | Rough guide |
| --- | --- | --- |
| Validation AUC (`history.csv`) | Detection quality on held-out validation data | Should rise over the first epochs and level off. 0.9+ is good |
| Test AUC (`report.html`) | Detection on unseen generators and images | Expect lower than validation. 0.8+ on `openfake_test` is solid; `sofake_ood_test` is the hardest |
| False alarms on real | Real photos wrongly called fake | Lower is better. Above ~15% means the threshold or model needs work |
| Mask F1 | Overlap of predicted and true edited region | 0.5+ is useful localization; 0.7+ is strong |
| **Shortcut check** (report section 4) | AUC inside JPEGs only and inside PNGs only | **Should be close to the overall AUC.** If the overall AUC is high but within-format AUC is near 0.5, the model learned file format, not forgery: the result is not trustworthy |
| Robustness table | Same tests after blur, noise, JPEG, resizing | A gentle drop is normal; a collapse at "mild" is a warning |

These guides are rough expectations for this kind of model, not promises. Report what you get, with the shortcut
check next to it.

### Warning signs in `history.csv`

- **Validation AUC stuck near 0.5:** the model is not learning. Check that the profile and config are right.
- **Training loss keeps falling while validation AUC falls after a peak:** overfitting. `best.pt` already keeps the
  best epoch, so this is handled.
- **`nan` in the loss:** lower `lr` in the config (`train.lr: 5.0e-5`) and resubmit with `--redo` for the main run.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `CUDA out of memory` | Use a smaller profile: lower `train.batch_size` or remove the largest of `data.crop_sizes` in the profile's config file (`configs/cluster_a100*.yaml`), then resubmit |
| Job waits forever (`PD` in `squeue`) | The GPU type is busy. Try another `--gres` (see Step 3), or wait. `sinfo` shows the partitions |
| `GPU is too small` | You got a 5 GB slice. Request `a100`, `a100_3g.20gb`, `a100_4g.20gb` or `a100_2g.10gb` |
| `401` / `gated repo` / cannot download DINOv3 | The token's account has not accepted the DINOv3 license, or `HF_TOKEN` was not exported before `setup_env.sh` |
| `OfflineModeIsEnabled` / model not found in a job | `setup_env.sh` did not finish its download step: run it again on the login node |
| `python3 -m venv` fails | `python3 -m pip install --user virtualenv && python3 -m virtualenv .venv`, then rerun `setup_env.sh` |
| `check_data` reports missing files | The `tar` extraction was incomplete: copy and extract the bundle again |
| Disk quota exceeded | `du -sh ~/aigi/*`. After the smoke test passes, delete `runs/smoke_*`, `runs/forensic_smoke_*` and `data/fp_pairs_forensic_smoke_*`. After the full run, delete `runs/sweep_*` (keep `runs/sweep_*.csv`) |
| Want to start a run from scratch | Add `--redo` to the `run_all.py` line in `cluster/run.sbatch`, or delete `runs/main_<profile>` |

When you email the admin, include your DGX user id, the SLURM job id, and the path of the `.err` log.

## What the job does (for your report or viva)

1. **Data:** 14,442 training and 1,800 validation images from SID-Set, So-Fake-Set, Community Forensics and OpenFake:
   real, fully generated, and AI-edited with masks. So-Fake's `flux.1-dev` generator is held out of training for
   validation. Two test sets are never used in training.
2. **Shortcut defences:**
   - VAE reconstructions of real images, labelled real, so "went through a VAE" alone is not evidence of fake.
   - Random JPEG re-encoding of 80% of training crops of every class, so file format is not a cue.
   - Random-size crops, so image size is not a cue.
3. **Forensic CNNs, trained first, then frozen:**
   - An edge prior that finds edit boundaries.
   - A generator-fingerprint CNN, trained contrastively on image / VAE-reconstruction pairs.
   - A noise-print CNN. This data has no camera EXIF, so it trains in same-photo mode: two patches of one photo
     count as "same". This is weaker than camera labels but better than an untrained network.
4. **Training mix:**
   - Weighted sampling by image type, with shares chosen by a 4-way sweep on held-out validation data.
   - Big source datasets are toned down inside each type.
5. **Main model:** DINOv3 ViT with LoRA plus the forensic stream, fused, with a detection head and a mask head.
   - Trained with a degradation curriculum: clean images first, then blur, noise, JPEG and resizing.
   - EMA weights.
   - The best epoch is chosen on held-out data.
6. **Calibration:** thresholds chosen on validation data, never on test data.
7. **Evaluation:** test reports at 3 degradation levels, with per-generator results and the shortcut check.
