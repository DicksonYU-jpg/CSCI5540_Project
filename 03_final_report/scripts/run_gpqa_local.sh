#!/usr/bin/env bash
# Local RTX 3070 GPQA-Diamond 4-bit Reasoning Benchmark (Qwen3.5-0.8B, W=16, G=32)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$REPORT_DIR/.." && pwd)"

PYTHON="${PYTHON:-$REPO_ROOT/qwen-quant-env/bin/python}"
export PYTHONPATH="$REPORT_DIR/src:${PYTHONPATH:-}"

MODEL="${MODEL:-$REPO_ROOT/model/Qwen3.5-0.8B-base}"
CALIB="${CALIB:-$REPORT_DIR/results/rtx3070/qwen35_08b_calib.pt}"
OUT_DIR="${OUT_DIR:-$REPORT_DIR/results/rtx3070/exp3b_gpqa}"
MAX_ITEMS="${MAX_ITEMS:-24}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-640}"
mkdir -p "$OUT_DIR"

for PAIR in "fp16:fp16" "naive:int4" "damp:int4" "leapquant:int4" "bch_alt:int4" "bch_alt:nf4" "hadamard_only:int4"; do
  METHOD="${PAIR%%:*}"
  PREC="${PAIR##*:}"
  echo "=== Running GPQA-Diamond ($MAX_ITEMS items): $METHOD ($PREC) ==="
  "$PYTHON" -u "$SCRIPT_DIR/exp3b_reasoning_eval.py" \
    --model "$MODEL" --model-label "Qwen3.5-0.8B" \
    --calibration "$CALIB" --benchmark gpqa_diamond \
    --method "$METHOD" --precision "$PREC" \
    --output-dir "$OUT_DIR" \
    --window-size 16 --group-size 32 \
    --batch-size "$BATCH_SIZE" --max-items "$MAX_ITEMS" \
    --max-new-tokens "$MAX_NEW_TOKENS" --disable-thinking
done

"$PYTHON" - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path
from tabulate import tabulate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out_dir = Path(sys.argv[1])
order = [
    ("FP16 Ceiling", "fp16", "fp16"),
    ("Naive (INT4)", "naive", "int4"),
    ("DAMP (INT4)", "damp", "int4"),
    ("LeapQuant (INT4)", "leapquant", "int4"),
    ("BCH-Alt (INT4)", "bch_alt", "int4"),
    ("BCH-Alt (NF4)", "bch_alt", "nf4"),
    ("Hadamard-Only (INT4)", "hadamard_only", "int4"),
]
rows = []
for label, m, p in order:
    f = out_dir / f"Qwen3.5-0.8B_gpqa_diamond_{m}_{p}_w16_g32.summary.json"
    if f.exists():
        d = json.loads(f.read_text())
        # Also count extracted (non-null prediction) rate
        jf = out_dir / f"Qwen3.5-0.8B_gpqa_diamond_{m}_{p}_w16_g32.items.jsonl"
        recs = [json.loads(line) for line in jf.read_text().splitlines() if line.strip()]
        extracted = sum(1 for r in recs if r.get("prediction") is not None)
        d["label"] = label
        d["extracted"] = extracted
        rows.append(d)

print("\n================================================================================")
print("  Exp 3B: Qwen3.5-0.8B GPQA-Diamond 4-bit Reasoning Comparison (W=16, G=32)")
print("================================================================================")
print(tabulate(
    [[r["label"], f"{r['correct']}/{r['completed']}", f"{r['accuracy_pct']:.1f}%", f"{r['extracted']}/{r['completed']}", f"{r['avg_tokens_per_sec']:.1f} tok/s"] for r in rows],
    headers=["Method", "Correct", "Accuracy", "Answered", "Throughput"],
    tablefmt="github",
))

(out_dir / "gpqa_summary.json").write_text(json.dumps(rows, indent=2))

fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=180)
labels = [r["label"] for r in rows]
accs = [r["accuracy_pct"] for r in rows]
colors = ["#4C78A8" if "FP16" in l else ("#E45756" if "BCH" in l else ("#F58518" if "Leap" in l else ("#54A24B" if "DAMP" in l else "#7F7F7F"))) for l in labels]
x = np.arange(len(labels))
bars = ax.bar(x, accs, color=colors, edgecolor="black", linewidth=0.6)
for bar, val in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=24, ha="right")
ax.set_ylim(0, max(max(accs) * 1.25, 45))
ax.set_ylabel("GPQA-Diamond Accuracy (%)")
ax.set_title("Exp 3B: Qwen3.5-0.8B GPQA-Diamond 4-bit Accuracy (W=16, G=32, n=24)", fontweight="bold")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "exp3b_gpqa_Qwen3.5-0.8B.png")
fig.savefig(out_dir / "exp3b_gpqa_Qwen3.5-0.8B.pdf")
plt.close(fig)
print(f"Saved GPQA chart: {out_dir / 'exp3b_gpqa_Qwen3.5-0.8B.png'}")
PY
