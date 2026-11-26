#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --keep-allocation ]]; then
    echo "[allocation] Worker will stay running after the training command exits."
    train_status=0
    bash "$0" || train_status=$?
    echo "[allocation] training_exit=$train_status; worker is holding the GPU allocation."
    nvidia-smi --query-gpu=name,uuid --format=csv,noheader || true
    while :; do sleep 3600; done
fi

# The submission bundle places start.sh next to cs336_basics/.
cd "$(dirname "$0")"
root=${CS336_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-friday-sam/luxuan/cs336/assignment1}
scratch=$(mktemp -d "${TMPDIR:-/tmp}/cs336-h20.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

python_bin=${CS336_PYTHON:-/usr/local/conda/bin/python}
if [[ -z ${CS336_PYTHON:-} && ! -x "$python_bin" ]]; then
    python_bin=$(command -v python3) || { echo "Could not find the worker's Python 3 interpreter" >&2; exit 1; }
fi
"$python_bin" - <<'PY'
import re
import sys

print(f"Python={sys.executable} version={sys.version.split()[0]}", flush=True)
import torch

if sys.version_info < (3, 11) or torch.__version__.split(".")[:2] != ["2", "6"]:
    raise SystemExit(f"Expected Python >=3.11 and PyTorch 2.6, got {sys.version} / {torch.__version__}")
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Expected one visible CUDA GPU")
gpu = torch.cuda.get_device_name(0)
if not re.search(r"\bH20\b", gpu, re.IGNORECASE):
    raise SystemExit(f"Expected H20, got {gpu}")
print(f"GPU={gpu} torch={torch.__version__} CUDA={torch.version.cuda}", flush=True)
PY

if ! "$python_bin" -c 'import regex, jaxtyping' >/dev/null 2>&1; then
    pip_source=()
    if [[ -d wheels ]]; then
        pip_source=(--no-index --find-links "$PWD/wheels")
    fi
    "$python_bin" -m pip install "${pip_source[@]}" --target "$scratch/deps" 'regex>=2024.11.6' 'jaxtyping>=0.3.0'
    export PYTHONPATH="$scratch/deps${PYTHONPATH:+:$PYTHONPATH}"
fi

export HOPE_TRACKING_RANK=0
tracking_wheels=${CS336_HOPE_WHEELS:-"$root/launch/tracking-sdk-368"}
if ! "$python_bin" -c 'from hope.tracking import log_metric, safe_close' >/dev/null 2>&1 && [[ -d "$tracking_wheels" ]]; then
    "$python_bin" -m pip install --disable-pip-version-check --no-index --no-deps \
        --target "$scratch/tracking" "$tracking_wheels"/*.whl
    export PYTHONPATH="$scratch/tracking${PYTHONPATH:+:$PYTHONPATH}"
fi
"$python_bin" -c 'from hope.tracking import log_metric, safe_close'

train=TinyStoriesV2-GPT4-train.bpe.uint32.bin
valid=TinyStoriesV2-GPT4-valid.bpe.uint32.bin
out="$root/runs/TinyPretrain/${AFO_APPID:?Missing Hope job ID}"
mkdir -p "$out"
resume="$root/runs/h20-5020-5200.aC1kv0E4/latest.pt"
min_step=5200
max_step=5200
if [[ -f "$out/latest.pt" ]]; then
    resume="$out/latest.pt"
    max_step=50000
fi
echo "[init] Output: $out  Resume: $resume" | tee -a "$out/train.log"
cp "$root/inputs/$train" "$root/inputs/$valid" "$scratch/"
cp "$resume" "$scratch/resume.pt"
(
    cd "$scratch"
    sha256sum -c <<'SUMS'
baf8dfd9fe93113cedc271fb8c48411ce6d81e5162eb1a76f63d176d7082d076  TinyStoriesV2-GPT4-train.bpe.uint32.bin
705c4d27dd6531c6e9a6d727f5eec14edfc197961681465534008bb6547fc4d1  TinyStoriesV2-GPT4-valid.bpe.uint32.bin
SUMS
)

verify_checkpoint() {
    "$python_bin" - "$@" <<'PY'
import sys
import torch

path, lower, upper = sys.argv[1:]
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
step = checkpoint["iteration"]
states = checkpoint["optimizer_state_dict"]["state"]
if not (int(lower) <= step <= int(upper) and len(states) == 57
        and all(s["step"] == step for s in states.values())
        and checkpoint.get("numpy_rng") is not None):
    raise SystemExit(f"Incomplete checkpoint or unexpected iteration {step} in {path}")
print(f"[verify] Reopened step {step}, {len(states)} optimizer states and sampling RNG from {path}", flush=True)
PY
}
verify_checkpoint "$scratch/resume.pt" "$min_step" "$max_step" | tee -a "$out/train.log"
"$python_bin" -u -m cs336_basics.train \
    --device cuda --train-data "$scratch/$train" --val-data "$scratch/$valid" \
    --data-dtype uint32 --tokenizer bpe --vocab-size 50257 \
    --vocab-path tests/fixtures/gpt2_vocab.json --merges-path tests/fixtures/gpt2_merges.txt \
    --num-layers 6 --d-model 256 --num-heads 8 --d-ff 1024 \
    --context-length 256 --max-seq-len 1024 --batch-size 32 \
    --resume-from "$scratch/resume.pt" --total-iters 50000 \
    --fixed-eval-seed 1337 --eval-batch-size 2 --eval-iters 64 --eval-every 200 \
    --config-out "$out/train_config.json" --checkpoint-path "$out/latest.pt" \
    --metrics-jsonl "$out/metrics.jsonl" --hope-tracking \
    --log-every 100 --save-every 500 2>&1 | tee -a "$out/train.log"

verify_checkpoint "$out/latest.pt" 50000 50000 | tee -a "$out/train.log"
