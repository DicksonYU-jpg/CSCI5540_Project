#!/usr/bin/env bash
# One-command local verification suite for 8GB GPU (e.g., RTX 3070)
# Runs Calibration + Exp 1 (Cross-Head) + Exp 2 (Cross-Length) +
# Exp 3A (WikiText-2 MSE & Perplexity) + Exp 4 (CUDA Efficiency) on Qwen3.5-0.8B (GDN)
# and optionally Kimi-K3-0.40B (KDA).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$REPORT_DIR/.." && pwd)"

PYTHON="${PYTHON:-$REPO_ROOT/qwen-quant-env/bin/python}"
export PYTHONPATH="$REPORT_DIR/src:${PYTHONPATH:-}"

MODEL_GDN="${MODEL_GDN:-$REPO_ROOT/model/Qwen3.5-0.8B-base}"
OUT_DIR="${OUT_DIR:-$REPORT_DIR/results/local_rtx3070}"
mkdir -p "$OUT_DIR"

echo "=== [1/5] Calibration on WikiText-2 (Qwen3.5-0.8B GDN) ==="
"$PYTHON" "$SCRIPT_DIR/calibrate.py" \
  --model "$MODEL_GDN" \
  --output "$OUT_DIR/qwen35_08b_calib.pt" \
  --num-chunks 16 --seq-len 1024 --window-size 16 --group-size 32

echo "=== [2/5] Exp 1: Cross-Head State Matrix Activation ==="
"$PYTHON" "$SCRIPT_DIR/exp1_cross_head.py" \
  --model "$MODEL_GDN" --model-label "Qwen3.5-0.8B" \
  --output-dir "$OUT_DIR/exp1" --heads 0 1 4 8 --seq-len 1024

echo "=== [3/5] Exp 2: Same-Head Cross-Length Stability ==="
"$PYTHON" "$SCRIPT_DIR/exp2_cross_length.py" \
  --model "$MODEL_GDN" --model-label "Qwen3.5-0.8B" \
  --output-dir "$OUT_DIR/exp2" --head 0 --lengths 128 256 512 1024 2048

echo "=== [4/5] Exp 3A: WikiText-2 State MSE, Output MSE & Perplexity ==="
"$PYTHON" "$SCRIPT_DIR/exp3a_wikitext_eval.py" \
  --model "$MODEL_GDN" --model-label "Qwen3.5-0.8B" \
  --calibration "$OUT_DIR/qwen35_08b_calib.pt" \
  --output-dir "$OUT_DIR/exp3a" \
  --num-chunks 4 --seq-len 1024 --window-size 16 --group-size 32 --include-bch-v2

echo "=== [5/5] Exp 4: Memory Bandwidth & CUDA Speed Efficiency ==="
"$PYTHON" "$SCRIPT_DIR/exp4_efficiency.py" \
  --output-dir "$OUT_DIR/exp4" \
  --num-layers 18 --num-heads 16 --dk 128 --dv 128 --batch-size 16

echo "All local experiments complete! Results saved under: $OUT_DIR"
