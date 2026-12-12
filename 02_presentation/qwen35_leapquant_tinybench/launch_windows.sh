#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export LEAP_RUN_ID="${1:?run ID required}"
[[ "$LEAP_RUN_ID" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid run ID' >&2; exit 2; }
python="${LEAP_PYTHON:-$PWD/.venv/bin/python}"
[[ -x "$python" ]] || { echo "Python environment is missing: $python" >&2; exit 2; }
gpu_wait="${LEAP_GPU_WAIT_SECONDS:-120}"
[[ "$gpu_wait" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'Invalid GPU wait in seconds' >&2; exit 2; }

mkdir -p logs
exec 9>>logs/.h100-run.lock
flock -n 9 || { echo 'An H100 window run is already active in this directory' >&2; exit 3; }
if [[ -e run_id.txt && $(<run_id.txt) != "$LEAP_RUN_ID" ]]; then
    echo 'Existing results belong to a different run ID. Use a separate run directory.' >&2
    exit 3
fi
printf '%s\n' "$LEAP_RUN_ID" > run_id.txt

started=$(date -Iseconds)
phase=waiting_for_smoke_gpu
workers=0

write_status() {
    "$python" - "$started" "$phase" "$workers" "${1:-}" <<'PY'
import json
import os
import sys
from datetime import datetime
from pathlib import Path

started, phase, workers, code = sys.argv[1:]
exit_code = int(code) if code else None
status = {
    "run_id": os.environ["LEAP_RUN_ID"],
    "hardware": "H100",
    "phase": phase,
    "started": started,
    "finished": datetime.now().astimezone().isoformat() if code else None,
    "exit_code": exit_code,
    "workers": int(workers),
}
path = Path("run_status.json.next")
path.write_text(json.dumps(status, indent=2) + "\n")
path.replace("run_status.json")
PY
}

finish() {
    local code=$? pid
    trap - EXIT INT TERM
    if (( code )); then
        # Signal only currently running children of this supervisor.
        for pid in $(jobs -pr); do
            kill -TERM "$pid" 2>/dev/null || true
        done
        wait || true
        printf 'H100_WINDOW_RUN_FAILED phase=%s exit=%s\n' "$phase" "$code" >&2
    fi
    write_status "$code" || echo 'Could not record final H100 run status' >&2
    exit "$code"
}

trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'H100_WINDOW_RUN_START %s %s\n' "$started" "$LEAP_RUN_ID"

find_idle_gpus() {
    "$python" - <<'PY'
import csv
import os
import subprocess

def query(kind, fields):
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    )
    return [tuple(field.strip() for field in row) for row in csv.reader(output.splitlines())]

busy = {row[0] for row in query("compute-apps", "gpu_uuid,pid") if len(row) == 2}
visible = os.getenv("CUDA_VISIBLE_DEVICES")
allowed = None if visible is None else {device.strip() for device in visible.split(",") if device.strip()}
for index, uuid, name, memory, utilization, mode, mig in query(
    "gpu", "index,uuid,name,memory.used,utilization.gpu,compute_mode,mig.mode.current"
):
    if allowed is not None and not any(device == index or uuid.startswith(device) for device in allowed):
        continue
    if ("H100" in name and uuid not in busy and mode != "Prohibited" and mig != "Enabled"
            and memory.isdecimal() and int(memory) < 256 and utilization == "0"):
        print(uuid)
PY
}

wait_for_gpus() {
    local desired="$1" deadline=$((SECONDS + gpu_wait)) idle uuid
    while :; do
        idle=$(find_idle_gpus) || return 1
        devices=()
        if [[ -n "$idle" ]]; then
            while IFS= read -r uuid; do
                devices+=("$uuid")
                if (( ${#devices[@]} == desired )); then
                    break
                fi
            done <<< "$idle"
        fi
        if (( ${#devices[@]} >= desired || SECONDS >= deadline )); then
            (( ${#devices[@]} > 0 )) || { echo 'No idle H100 GPU found' >&2; return 2; }
            return 0
        fi
        sleep 5
    done
}

run_worker() {
    exec 9>&-
    export CUDA_VISIBLE_DEVICES="$1" LEAP_RANK="$2"
    shift 2
    source environment-h100.sh
    exec "$python" -u run_windows.py "$@"
}

if [[ -s results/comparison.json ]]; then
    phase=aggregate
    "$python" -u aggregate_windows.py --write
    phase=complete
    exit 0
fi

devices=()
write_status
wait_for_gpus 1
phase=smoke
write_status
printf 'SMOKE_START %s\n' "${devices[0]}"
run_worker "${devices[0]}" 0 --smoke \
    >"logs/$LEAP_RUN_ID.smoke.out" 2>"logs/$LEAP_RUN_ID.smoke.err" &
wait "$!"
printf 'SMOKE_COMPLETE\n'

phase=waiting_for_workers
write_status
wait_for_gpus 8
phase=evaluate
workers="${#devices[@]}"
write_status
printf '%s\n' "${devices[@]}" > active_gpu_uuids.txt
printf 'WORKERS %s GPUs\n' "$workers"
pids=()
for rank in "${!devices[@]}"; do
    run_worker "${devices[$rank]}" "$rank" \
        >"logs/$LEAP_RUN_ID.rank$rank.out" 2>"logs/$LEAP_RUN_ID.rank$rank.err" &
    pids+=("$!")
done
printf '%s\n' "${pids[@]}" > active_worker_pids.txt
worker_failures=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        worker_failures=$((worker_failures + 1))
    fi
done
printf 'WORKERS_EXIT failures=%s\n' "$worker_failures"

phase=aggregate
write_status
# A complete validated aggregate can still succeed if another worker retried a
# batch after the original worker encountered an error.
"$python" -u aggregate_windows.py --write
phase=complete
