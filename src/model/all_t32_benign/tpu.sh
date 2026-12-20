#!/usr/bin/env bash
# Run from the repository root on one Cloud TPU v6e-1 VM.
set -euo pipefail
mode=${1:-benchmark}
seed=${2:-1}
[[ "$seed" == 1 || "$seed" == 2 ]] || { echo "Use seed 1 or 2" >&2; exit 2; }
export PJRT_DEVICE=TPU
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
py=${PY:-python3}
module=src.model.all_t32_benign.timesnet
name=model-t32b-tpu-seed$seed
root=src/runs/pretraining/all/T32_benign
run=$root/$name
inputs=(--data-dir "${T32_INPUT:-src/data/encoder_input/all/T32_benign}" --cache-dir "${T32_CACHE:-src/data/cache/all/T32_benign}")
args=("${inputs[@]}" --device tpu --no-resource-guard --max-hours 72)
case "$mode" in
    benchmark)
        trial=$name-benchmark-$(date -u +%Y%m%dT%H%M%SZ)
        "$py" -m "$module.train" "${args[@]}" --seed "$seed" --run-id "$trial" --short --short-shards 2 --max-epochs 2
        "$py" - "$root/$trial" <<'PY'
import json
from pathlib import Path
import statistics
import sys

folder = Path(sys.argv[1])
summary = json.loads((folder / "summary.json").read_text())
rows = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
times = [r["step_seconds"] for r in rows if r["epoch"] == 1]
if summary["epochs_run"] != 2 or len(times) < 20 or summary["device"] != "tpu":
    raise SystemExit("Incomplete TPU benchmark. No projection.")
seconds = statistics.mean(times)
hours = 37220 * seconds / 3600
print(f"Epoch two mean {seconds:.3f} s/update. Approximate training time per seed {hours:.2f} h.")
print(f"Two parallel VMs ~{hours:.2f} h, sequential ~{2*hours:.2f} h. Excludes setup, validation and scoring.")
PY
        "$py" -m "$module.evaluate" "${inputs[@]}" --device tpu --run "$root/$trial" --smoke --seed "$seed"
        exit ;;
    train)
        "$py" -m "$module.train" "${args[@]}" --seed "$seed" --run-id "$name" ;;
    resume)
        "$py" -m "$module.train" "${args[@]}" --resume "$run" ;;
    eval) ;;
    *) echo "Usage: bash $0 [benchmark|train|resume|eval] [1|2]" >&2; exit 2 ;;
esac
"$py" - "$run" "$seed" <<'PY'
import json
from pathlib import Path
import sys

s = json.loads((Path(sys.argv[1]) / "summary.json").read_text())
if (s["short"] or s["seed"] != int(sys.argv[2]) or s["device"] != "tpu"
        or s["planned_updates"] != 37220 or s["real_updates"] != s["steps"]
        or (s["steps"] != 37220 and s["stop_reason"] != "early_stopping")):
    raise SystemExit("Check training summary before evaluation. Resume an interrupted run.")
PY
for control in trained random-init; do
    flags=()
    out=src/runs/evaluation/all/T32_benign/$name
    if [[ "$control" == random-init ]]; then
        flags+=(--random-init)
        out=$out-random-init
    fi
    if [[ ! -f "$out/summary.json" ]]; then
        "$py" -m "$module.evaluate" "${inputs[@]}" --device tpu --run "$run" --out "$out" --seed "$seed" "${flags[@]}"
    fi
done
