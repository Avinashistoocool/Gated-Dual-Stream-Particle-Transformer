#!/bin/bash
# Common execution path for the 15 matched PBS job definitions.
set -euo pipefail

: "${PBS_JOBID:?run only inside a scheduled PBS GPU allocation}"
: "${ARM:?select one of L-G, L-B, W-G, W-B, P-O}"
: "${SEED:?select one of 11, 23, 37}"
: "${BASE:?set BASE to the reviewed staged code directory}"
: "${DATA:?set DATA to the independently verified JetClass root}"
: "${RUN_ROOT:?set RUN_ROOT to a private persistent matched_all15_* directory}"
: "${PYTHON:?set PYTHON to the verified CUDA environment Python executable}"
: "${SOURCE_COMMIT:?set SOURCE_COMMIT to the reviewed clean source revision}"
: "${CODE_HASHES:?set CODE_HASHES to the reviewed SHA256 code manifest}"
: "${DATA_HASHES:?set DATA_HASHES to the verified 120-file ROOT manifest}"
: "${CACHE_HASHES:?set CACHE_HASHES to the verified train/val cache manifest}"
: "${FROZEN_MANIFEST:?set FROZEN_MANIFEST to the original paper manifest}"

case "$ARM" in
  L-G) name=lg; embedding=legacy; gate=identity ;;
  L-B) name=lb; embedding=legacy; gate=none ;;
  W-G) name=wg; embedding=wide; gate=identity ;;
  W-B) name=wb; embedding=wide; gate=none ;;
  P-O) name=po ;;
  *) echo "Unsupported matched arm: $ARM" >&2; exit 1 ;;
esac
case "$SEED" in
  11|23|37) ;;
  *) echo "Unsupported matched seed: $SEED" >&2; exit 1 ;;
esac
if [[ "$RUN_ROOT" != /* || ! -d "$RUN_ROOT" || -L "$RUN_ROOT" ||
      "$(basename "$RUN_ROOT")" != matched_all15_* ]]; then
  echo "RUN_ROOT must be an existing, non-symlink absolute matched_all15_* directory" >&2
  exit 1
fi
if [ "$(dirname "$(realpath "$RUN_ROOT")")" != "$(realpath "$HOME/checkpoints")" ]; then
  echo "RUN_ROOT must be directly under persistent HOME/checkpoints, not inside an active run" >&2
  exit 1
fi
if [ "${PILOT_ONLY:-0}" = 1 ]; then
  RUN="$RUN_ROOT/pilot_${name}_s${SEED}"
else
  RUN="$RUN_ROOT/${name}_s${SEED}"
fi
if [ -e "$RUN" ] || [ -L "$RUN" ]; then
  echo "Matched run already exists; never overwrite or silently resume: $RUN" >&2
  exit 1
fi

cd "$BASE"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
echo "matched arm=$ARM seed=$SEED staged revision=$SOURCE_COMMIT"
"$PYTHON" - "$CODE_HASHES" <<'PY'
import re
import sys
from pathlib import Path, PurePosixPath

required = {
    "gds_part_colab.py", "train_gds_part.py", "train_part_official.py",
    "data/jetclass_cache.py", "run_logger.py", "validate_pipeline.py",
    "requirements.txt", "requirements/official-part.txt",
    "hpc/run_iitd_matched.sh",
    "hpc/pilot_iitd_exact.py", "hpc/pilot_iitd_exact.pbs",
    "hpc/verify_jetclass.py", "hpc/verify_cache.py",
    "hpc/verify_matched_manifest.py",
    *(f"hpc/matched_seed{seed}_{arm}.pbs" for seed in (11, 23, 37)
      for arm in ("lg", "lb", "wg", "wb", "po")),
}
entries = []
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    digest, separator, filename = line.partition("  ")
    path = PurePosixPath(filename)
    if (separator != "  " or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or path.is_absolute() or ".." in path.parts or not filename):
        raise ValueError("Invalid reviewed code SHA256 manifest entry")
    entries.append(filename)
if len(entries) != len(set(entries)) or not required.issubset(entries):
    raise ValueError(f"Code SHA256 manifest has duplicate or missing required files: "
                     f"{sorted(required - set(entries))}")
PY
sha256sum -c "$CODE_HASHES"
"$PYTHON" -m hpc.verify_jetclass --data "$DATA" \
  --data_hashes "$DATA_HASHES" --train-val-only
"$PYTHON" -m hpc.verify_cache --cache "$DATA/cache_wide_10M" \
  --manifest "$CACHE_HASHES" --verify
printf '%s  %s\n' \
  '2bb3498d97be8a673c4ed3ee7e6db6511a4a1cd823e542d67405594d1ead2e48' \
  "$FROZEN_MANIFEST" | sha256sum -c -
"$PYTHON" -m hpc.verify_matched_manifest --data "$DATA" \
  --cache "$DATA/cache_wide_10M" --manifest "$FROZEN_MANIFEST" --train-val-only

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"$PYTHON" - <<'PY'
import torch

assert torch.cuda.is_available(), "no scheduled CUDA GPU"
gpu = torch.cuda.get_device_properties(0)
assert "A100" in gpu.name and 35 * 1024**3 <= gpu.total_memory < 75 * 1024**3, (
    f"expected PADUM A100 40GB, got {gpu.name} ({gpu.total_memory / 1024**3:.1f} GiB)"
)
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "gpu", gpu.name, "memory_GiB", round(gpu.total_memory / 1024**3, 2), flush=True)
PY

mkdir -m 700 "$RUN"
if [ "${PILOT_ONLY:-0}" = 1 ]; then
  "$PYTHON" -m hpc.pilot_iitd_exact --train "$DATA/train" --val "$DATA/val" \
    --cache_dir "$DATA/cache_wide_10M" --output "$RUN"
  exit
fi
common=(
  --train "$DATA/train" --val "$DATA/val" --cache_dir "$DATA/cache_wide_10M"
  --epochs 10 --batch_size 512 --eval_batch_size 512
  --lr 0.001 --weight_decay 0.01 --warmup_frac 0.05
  --grad_clip 1 --max_pairs_per_step 2000000 --amp 1
  --gpu_mem_fraction 1 --seed "$SEED" --label_smoothing 0.1
  --ema_decay 0.9999 --max_particles 128 --checkpoint_dir "$RUN"
)
if [ "$ARM" = P-O ]; then
  "$PYTHON" train_part_official.py "${common[@]}"
else
  "$PYTHON" train_gds_part.py "${common[@]}" \
    --embed_dim 128 --n_heads 8 --n_layers 8 --ffn_dim 512 \
    --pairwise_embed_dim 64 --dropout 0.1 --n_cls_layers 2 \
    --pair_bias 1 --per_layer_gate 0 \
    --embedding_mode "$embedding" --gate_mode "$gate" --exact_updates
fi
