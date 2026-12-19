# GDS-ParT setup guide: lab workstation, HPC cluster, Colab

This guide explains how to get the repository running on a new machine, check that the setup is correct, and launch training or evaluation. The same code runs everywhere. Only the paths and the GPU-memory settings change between machines.

---

## 0. Requirements

| | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA, 6 GB (laptop RTX 4050 works) | 24–80 GB (RTX 4090/A100/H100) |
| RAM | 16 GB | 32 GB+ |
| Disk | ~45 GB (10M train + 1M val + 1M test ROOT files + cache) | Extra scratch/headroom for checkpoints and reports |
| Python | 3.10+ | 3.11 |
| CUDA driver | anything that supports your torch wheel (`nvidia-smi`) | |

Disk usage for each split is about 1.5 GB of ROOT files per 1M jets, plus about 1.9 GB of cache per 1M jets.

---

## 1. Get the code

```bash
git clone https://github.com/Avinashistoocool/Gated-Dual-Stream-Particle-Transformer gds_part
cd gds_part
```

The repository does not contain caches, and normally no checkpoints (`*.pt`). To continue an existing run on another machine, copy its `checkpoints/<run>/last.pt` and train with `--resume` and the same `--checkpoint_dir`.

**Exception: the 20-epoch 10M run is committed so it can be resumed from a clone.**
`checkpoints/v2_shared_10M_20ep/last.pt` holds the state after epoch 8 of 20 (val acc 0.8473, model + EMA + optimizer + scheduler + history). To continue it, point `$DATA` at your JetClass folder (`train_10M`, `val`, `test`; see section 3) and run:

```bash
python train_gds_part.py --train $DATA/train_10M --val $DATA/val --test $DATA/test \
  --cache_dir $DATA/cache --epochs 20 --batch_size 512 --lr 1e-3 \
  --per_layer_gate 0 --ema_decay 0.9999 --log_every 500 \
  --checkpoint_dir ./checkpoints/v2_shared_10M_20ep --resume
```

Keep `--epochs 20`, `--batch_size 512` and the model flags unchanged, otherwise the LR schedule or the checkpoint will not match. The first run on a new machine rebuilds the cache in `--cache_dir`. The finished 10-epoch model (test acc 0.8484, AUC 0.9853) is in `checkpoints/v2_shared_10M_10ep/best.pt`, with its report in `results/v2_shared_10M_10ep/`.

---

## 2. Python environment

### Lab workstation (Linux or Windows)

```bash
python -m venv .venv
# Linux:   source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install --upgrade pip
# choose the wheel that matches your driver: cu121 / cu124 / cu128
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### HPC cluster (conda + modules)

```bash
bash hpc/setup_env.sh          # creates conda env "gds" and installs everything
```

To change the CUDA wheel, edit the `--index-url` line in `hpc/setup_env.sh`. Run setup on the **login node**, because compute nodes usually have no internet access.

### Verify

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python gds_part_colab.py       # forward/backward/step sanity check -> "SANITY CHECK PASSED"
python train_gds_part.py --synthetic --epochs 1 --synthetic_batches 4 --batch_size 8 \
  --embed_dim 32 --n_heads 4 --n_layers 2 --ffn_dim 64 --pairwise_embed_dim 16 \
  --max_particles 32 --checkpoint_dir ./checkpoints/smoke
```

---

## 3. Get JetClass data

`$DATA` is any folder you choose; it is not a fixed path. Set it before running the commands, for example `export DATA=/data/$USER/JetClass` (Linux) or `$env:DATA="D:\JetClass"` (PowerShell). Under it the trainer expects:

```
$DATA/
├── train_10M/   # 100 ROOT files, 10 per class (~14 GB)
├── val/         # 10 ROOT files (~1.4 GB)
├── test/        # 10 ROOT files (~1.4 GB)
└── cache/       # created by the trainer (~25 GB for the splits above)
```

**Option A: copy from a machine that already has it (fastest).** Copy `train_10M`, `val` and `test` (about 17 GB). You can also copy `cache` (about 25 GB) to skip the 20–40 min conversion. The cache directory names include the split folder name (for example `cache/train_train_10M_all_128`), so keep the folder names unchanged if you copy the cache.

```bash
rsync -avP user@laptop:/path/to/JetClass/ $DATA/          # or copy from an external drive
```

**Option B: download from Zenodo.**
Each JetClass ROOT file contains 100k jets of one class. `fetch_jetclass_subset.py` downloads only the files you request from Zenodo, using HTTP range reads, so you do not need to download the full 190 GB tarballs.

```bash
# 10M train (10 files/class), 1M val, 1M test  -> $DATA/{train,val,test}
python data/fetch_jetclass_subset.py --out $DATA --train_files 10 --val_files 1 --test_files 1
mv $DATA/train $DATA/train_10M      # match the folder name used by the committed 20-epoch run
# quick experiments: --train_files 1  (1M jets)
```

On HPC, use the scratch filesystem rather than `$HOME`, which has a small quota. Run the download on the login node or a data-transfer node:

```bash
DATA=/scratch/$USER/JetClass bash hpc/setup_env.sh data
```

When a split is first used, the trainer converts it into a ragged on-disk cache under `--cache_dir`. For 10M jets this takes 20–40 min of CPU time, and later runs reuse the cache. Caches are portable between machines because they are plain numpy memmaps, so you can rsync `$DATA/cache` to skip the conversion step.

---

## 4. Validate the pipeline (strongly recommended on a new machine)

This step runs the **official pretrained ParT** on your cached test data, using this repo's preprocessing and metric code. If the result matches the paper, your data, features, and metrics are correct.

```bash
pip install --no-deps weaver-core==0.4.17   # 0.5.x is incompatible with the released weights
curl -L -o ParT_full.pt https://raw.githubusercontent.com/jet-universe/particle_transformer/main/models/ParT_full.pt
python train_gds_part.py --train $DATA/train --val $DATA/val --test $DATA/test \
  --cache_dir $DATA/cache --cache_only --checkpoint_dir ./checkpoints/cache_only
python validate_pipeline.py --ckpt ParT_full.pt --cache $DATA/cache/test_test_all_128 --max_jets 200000
```

Expected output: accuracy ≈ **0.861** and AUC ≈ **0.9877**. On 2026-10-19 the reference laptop measured 0.8612 / 0.9877 on 200k jets. Rejection values at high efficiency are noisy on small test sets.

---

## 5. Train

### Lab workstation

```bash
python train_gds_part.py \
  --train $DATA/train --val $DATA/val --test $DATA/test --cache_dir $DATA/cache \
  --epochs 20 --batch_size 512 --lr 1e-3 \
  --max_pairs_per_step 8000000 --gpu_mem_fraction 1 \
  --checkpoint_dir ./checkpoints/v2_10M
# add --resume to continue after interruption
```

| Knob | Meaning | Guidance |
|---|---|---|
| `--max_pairs_per_step` | upper limit on B·N² for each forward pass. Larger batches are split into micro-batches with gradient accumulation (the effective batch size stays the same) | 2M for 6 GB, 4–8M for 24 GB, 8–16M for 40–80 GB |
| `--gpu_mem_fraction` | upper limit on PyTorch's share of VRAM | Keep 0.8 on **Windows** to avoid a ~4× slowdown from WDDM spilling into shared memory. Use 1 on Linux |
| `--epochs` | passes over the train set | With 10M jets, the curve is still rising at epoch 8 (see `results/`). Use ≥ 20 |
| `--jets_per_class` | subsample train | for quick experiments |

Monitor the run with `tail -f checkpoints/v2_10M/train.log`, or with `python monitor_training.py --log checkpoints/v2_10M/train.log`.

### HPC: PBS/Torque

```bash
# first edit the #PBS queue/resources and the module lines in hpc/train_pbs.sh
qsub -v DATA=/scratch/$USER/JetClass,EPOCHS=20,RUN=./checkpoints/v2_10M hpc/train_pbs.sh
qstat -u $USER
```

### HPC: SLURM

```bash
# first edit #SBATCH -p / --gres / modules in hpc/train_slurm.sh
sbatch --export=ALL,DATA=/scratch/$USER/JetClass,EPOCHS=20,RUN=./checkpoints/v2_10M hpc/train_slurm.sh
squeue -u $USER
```

By default both job scripts pass `--resume`. If a job reaches its walltime limit, resubmit the **same command with the same `RUN`** and training continues from `last.pt` (the optimizer, scheduler, and EMA state are restored as well). Set `RESUME=0` for an initial run and `RESUME=1` only to continue a matching run. To pass other trainer flags, use `EXTRA="--n_layers 8 --pair_bias 1"`.

The first job builds the cache. If your cluster limits CPU time on GPU nodes, build the cache beforehand in a CPU job with `--cache_only`.

### Preparing a new 128 -> 512 -> 128 embedding run at IIT Delhi

This is **not** a ready-to-submit IITD job specification: the PBS and Slurm scripts are generic alternatives, not verified against an IITD cluster. First obtain the actual scheduler and queue/partition, account/project, GPU type and memory, allowed walltime, CPU/RAM limits, module and conda setup, scratch and persistent storage locations/quotas, transfer or data-access policy, and whether compute nodes have internet access. Edit the scheduler directives and module lines for that environment. Check `nvidia-smi` **on a compute node** and choose a compatible PyTorch CUDA wheel; record `python --version`, `python -m pip freeze`, `torch.__version__`, `torch.version.cuda`, GPU/driver details, the code commit and the data manifest before training. The setup script currently selects a cu121 wheel and unpinned packages; verify and pin the resolved versions for the run, rather than assuming this script reproduces the original environment. Do not fetch data or run setup until the data location and cluster policy are confirmed.

The opt-in `--embedding_mode wide` keeps input `LayerNorm(17)`, GELU and output dropout, but projects 17 -> 128 -> 512 -> 128 for `--embed_dim 128`. It matches the **widths**, not the official ParT embedding: ParT uses input batch normalization, and activation/normalization details here are not asserted to match. The legacy default retains its original weights and checkpoint format. A wide model must train **from scratch**; never resume `v2_shared_10M_20ep/last.pt` or write into an old run directory. The new checkpoint stores `embedding_mode` in `config` and `args`; loading a legacy config without this field still selects the legacy architecture.

Choose a **new, empty** persistent `RUN` directory, and substitute the real locations below (including the existing `train_10M` split and cache, if transferred). Confirm the cache contains the expected `train_train_10M_all_128`, `val_val_all_128`, and `test_test_all_128` directories or allow the trainer to build them from ROOT files. If the copied split directory names or particle limit differ, the cache keys differ and the trainer will rebuild. Select **only one** scheduler after verifying its directives; these examples are for review, not instructions to submit immediately:

```bash
# Example PBS variables after adapting hpc/train_pbs.sh for the cluster:
qsub -v DATA=/chosen/JetClass,TRAIN=/chosen/JetClass/train_10M,CACHE=/chosen/JetClass/cache,RUN=./checkpoints/wide_128_512_128_10M,EMBEDDING_MODE=wide,PER_LAYER_GATE=0,EMA_DECAY=0.9999,RESUME=0 hpc/train_pbs.sh

# Or, after adapting hpc/train_slurm.sh for the cluster:
sbatch --export=ALL,DATA=/chosen/JetClass,TRAIN=/chosen/JetClass/train_10M,CACHE=/chosen/JetClass/cache,RUN=./checkpoints/wide_128_512_128_10M,EMBEDDING_MODE=wide,PER_LAYER_GATE=0,EMA_DECAY=0.9999,RESUME=0 hpc/train_slurm.sh
```

The examples use the **reported shared-gate** 10M settings (`--per_layer_gate 0 --ema_decay 0.9999`) deliberately. The scripts' defaults are per-layer gates and EMA 0.999, so those defaults do **not** reproduce that run. Other training choices (data, epochs, LR, seed, batch size, max pairs) must be recorded explicitly for a fair comparison. To continue only this new run, reuse its exact `RUN` and flags with `RESUME=1`. For a preliminary local/scheduled dry run, use `--synthetic` with a separate throwaway checkpoint directory; never place smoke checkpoints in the intended production `RUN`. The wider network changes parameter count/capacity, so compare test accuracy/AUC and rejection on identical data and budget, not visual PCA sharpness alone.

On the inspected IITD cluster, PBS `standard` and the `centos=icelake` resource select the A100-family nodes; verify the current queue limits, quotas, GPU/driver and CUDA environment before using these scripts. An allocation-manager project is required; retrieve its name and spending authorization privately from your IITD account rather than recording them in the repository. Authenticate with IITD's own tools on its login host. Never commit credentials, private paths or account transactions.

The IITD-specific scripts use PADUM Ice Lake A100 40GB, not ScAI or PARAM Pragya. The first 10k-train/1k-validation pilot `hpc/pilot_iitd_wide.pbs` established GPU compatibility and warm-up throughput. `hpc/pilot_iitd_aice_fullval.pbs` separately benchmarks 100k training jets and the complete 1M-jet validation/cache under a 25-minute debug cap. The 10M production and final held-out evaluation scripts are `hpc/train_iitd_wide.pbs` and `hpc/eval_iitd_wide.pbs`. Use the separate committed code copy in `BASE`, the existing scratch split root in `DATA`, and a fresh persistent `RUN` under `$HOME` (scratch is not backed up).

**Submit these steps one at a time**, never as unconditional PBS dependencies: confirm the preceding job exited successfully and inspect its GPU, cache, train and validation timings. After all 100 train, 10 validation and 10 test files arrive, freeze `DATA_HASHES` as a JSON object mapping every `train/`, `val/`, and `test/` ROOT filename to its SHA256 computed from the trusted source. Independently validate the full split and hashes on IITD, then run `hpc/prepare_iitd_cache.pbs` on a CPU compute node to build and hash the complete train/validation caches; its `CACHE_HASHES` JSON must be verified before training. The production job repeats both source and cache checks before GPU training. Check posted/authorized project charges **and** conservatively bound cumulative pilot, cache preparation, training, any continuation and final evaluation charges against the approved spending ceiling before each submission; warn at the user-requested ₹3,500 threshold. Project `Cost` units are not proven to be rupees, so do not equate delayed debits with verified INR. Fill the following paths and project name **privately** after independent verification; the commands are templates, not a submission authorization:

```bash
BASE=/private/staged/repository
DATA=/private/verified/JetClass
PYTHON=/private/verified/environment/bin/python
PROJECT=YOUR_AUTHORIZED_PROJECT
SOURCE_COMMIT=YOUR_REVIEWED_COMMIT
DATA_HASHES=/private/verified/source_sha256.json
CACHE_HASHES=/private/verified/cache_sha256.json
FROZEN_MANIFEST=/private/verified/frozen_manifest.json
CACHE_RUN=/private/new/cache_prep_status
PILOT=/private/new/wide_fullval_pilot
RUN=/private/new/wide_10M
qsub -P "$PROJECT" -v BASE="$BASE",DATA="$DATA",PYTHON="$PYTHON",RUN="$PILOT",SOURCE_COMMIT="$SOURCE_COMMIT" "$BASE/hpc/pilot_iitd_aice_fullval.pbs"
# Only after complete split hashes and the pilot finish:
qsub -P "$PROJECT" -v BASE="$BASE",DATA="$DATA",PYTHON="$PYTHON",CACHE_RUN="$CACHE_RUN",DATA_HASHES="$DATA_HASHES",CACHE_HASHES="$CACHE_HASHES",SOURCE_COMMIT="$SOURCE_COMMIT" "$BASE/hpc/prepare_iitd_cache.pbs"
# Only after verified caches, cost and fresh-RUN gates pass:
qsub -P "$PROJECT" -v BASE="$BASE",DATA="$DATA",PYTHON="$PYTHON",RUN="$RUN",DATA_HASHES="$DATA_HASHES",CACHE_HASHES="$CACHE_HASHES",SOURCE_COMMIT="$SOURCE_COMMIT",RESUME=0 "$BASE/hpc/train_iitd_wide.pbs"
# Only after all 20 training epochs finish successfully, with no prior test:
qsub -P "$PROJECT" -v BASE="$BASE",DATA="$DATA",PYTHON="$PYTHON",RUN="$RUN",DATA_HASHES="$DATA_HASHES",CACHE_HASHES="$CACHE_HASHES",FROZEN_MANIFEST="$FROZEN_MANIFEST",SOURCE_COMMIT="$SOURCE_COMMIT" "$BASE/hpc/eval_iitd_wide.pbs"
```

The 24-hour production script refuses an existing `RUN` when `RESUME=0`; if the bounded walltime ends after a saved epoch, continue **only that same wide RUN** with identical flags and `RESUME=1`, after another cumulative cost check. It never uses a legacy checkpoint. Training selects `best.pt` by validation accuracy and writes no test metric. Only the separate final job checks that training completed all epochs, verifies the held-out test files and evaluates the frozen best checkpoint once; it creates `test_predictions.npz` and `results.json.test`, then `RESULTS.md`. A canceled/failed final job leaves a `test_eval_started` marker to prevent silently repeating test use. PBS may queue A100 nodes even when node state looks "free": check **free GPUs and CPUs**, not merely node state. Do not train or run final GPU evaluation on the login node.

The final job also rechecks all 120 source hashes and both production caches before evaluating test. It builds the test cache **only after best-validation selection is locked**, then matches all 135 original ROOT/cache file hashes and preprocessing metadata against the independently frozen manifest before any test inference. A byte mismatch stops evaluation; do not generate a replacement manifest from the just-built test cache. **Do not queue it with an unconditional PBS `afterok` dependency.** IITD `amgr` is unavailable on the compute nodes in the verified environment; an automatic dependent job cannot perform the required fresh project spending/account check there. After the 20-epoch job exits successfully, use an authorized login session to check the latest project transactions and all outstanding job commitments against the ₹4,000 cap, then manually submit the final job once. A desktop check-in may help when online, but it does not run while the PC is offline and is not required for the PBS training or private viewer refresh.

For the matched-comparison protocol, conditional cost estimates and unresolved
accounting checks (not a permission to submit more jobs), see
[the IITD comparison plan](https://github.com/Avinashistoocool/Gated-Dual-Stream-Particle-Transformer/blob/main/docs/IITD_matched_comparison_launch_plan.md).

For a compact, read-only status card, an authorized terminal on the IITD login
host can run
`source /etc/profile.d/pbs.sh; python3 "$BASE/hpc/phone_status.py" --run "$RUN" --job JOB_ID.pbshpc`
The scheduled production job also refreshes an owner-only, sanitized `$BASE/viewer/snapshot.json`
once a minute **only while its PBS allocation is running**, if the private 0700 viewer
directory exists; final training and held-out evaluation update it on completion.
The snapshot contains no raw logs, checkpoint paths, personal identifiers or
unverified INR charges. Its timestamp is the last observed update, not proof
that a job remains running after an abrupt scheduler termination.
The status card reads the latest completed epoch from `events.jsonl`,
the best validation checkpoint, and a held-out test metric **only if**
`results.json` contains one. It also checks the PBS job state, including
historical exit status. A phone can use the same command only after its owner
has configured an IITD-approved private SSH/VPN connection and verified the
login host key against a trusted fingerprint; do not copy private keys into
the repository, expose a public dashboard, or publish logs/results merely
for mobile access. The status card is not a substitute for checking the
actual PBS output and completed metrics before interpreting a run.

---

## 6. Ablations

```bash
python run_ablations.py --train $DATA/train --val $DATA/val --cache_dir $DATA/cache \
  --jets_per_class 100000 --epochs 3 --out ./ablations
python run_ablations.py ... --only v2_full,no_gate   # run a subset of variants
```

For short runs (fewer than ~20k steps), add `--extra "--ema_decay 0"`, because an EMA with decay 0.999 lags behind and distorts the comparison. Summaries of the 2026-10-19 runs (with and without EMA) are in `results/ablation_summaries/`.

Every variant uses the same data and optimizer, and the script writes `ablations/ABLATIONS.md`. Completed variants are skipped when you run it again. Variants:

| Name | What changes |
|---|---|
| `v1` | original model: shared sigmoid gate, mean pooling, 6 layers |
| `v2_full` | current default |
| `no_gate` | v2 without Q/K gates, which is ParT-style bias-only attention. This is the control for "do the gates help?" |
| `no_pair_bias` | v2 with gates only |
| `shared_gate` | v2 with one uniform gate shared across layers |
| `v1_plus_cls` | v1 + class-attention pooling |

---

## 7. Evaluate and report

When training finishes, the trainer evaluates `best.pt` on val and test and writes `results.json` and `{val,test}_predictions.npz`. Then run:

```bash
python make_report.py --run_dir ./checkpoints/v2_10M   # plots + RESULTS.md with ParT-paper table
```

---

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA out of memory` | lower `--max_pairs_per_step` (training uses this value; evaluation uses 2× it) |
| Very slow on Windows, GPU "shared memory" usage growing | keep `--gpu_mem_fraction 0.8` |
| `no files for <class>` while building the cache | the directory must contain `<Prefix>_NNN.root` files (e.g. `HToBB_120.root`). Check `--train` |
| Changed `--max_particles` / `--jets_per_class` | a new cache directory is created automatically. Old caches can be deleted |
| Validation gives garbage (~10% acc) | wrong weaver-core version. Use 0.4.17 |
| Resume complains about missing keys | the architecture flags must match the run that produced `last.pt` (see `args` in the checkpoint) |
