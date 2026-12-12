#!/usr/bin/env bash
# Turnkey GPU-Cluster Reproduction Script for CSCI5540 Final Report
# Models: Qwen/Qwen3.5-9B (GDN) & inclusionAI/Ling-3.0-tiny (KDA)
# Benchmarks: WikiText-2 (MSE & PPL), MathArena/aime_2026, fingertap/GPQA-Diamond
# Run with uv:  cd 03_final_report && uv sync --extra kda && bash scripts/run_all_cluster.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="${OUT_DIR:-$REPORT_DIR/results/cluster_final}"
mkdir -p "$OUT_DIR"

RUN="${RUN:-uv run --project $REPORT_DIR python}"
export PYTHONPATH="$REPORT_DIR/src:${PYTHONPATH:-}"

run_model_suite() {
  local MODEL_ID="$1"
  local LABEL="$2"
  local CALIB="$OUT_DIR/${LABEL}_wikitext2_calib.pt"

  echo "================================================================"
  echo " Running Final Report Suite for: $LABEL ($MODEL_ID)"
  echo "================================================================"

  # 0. Calibration: 35 chunks x 2048 tokens on WikiText-2 train split
  $RUN "$SCRIPT_DIR/calibrate.py" \
    --model "$MODEL_ID" --output "$CALIB" \
    --dataset "mindchain/wikitext2" --split train \
    --num-chunks 35 --seq-len 2048 --window-size 16 --group-size 32

  # 1. Exp 1: Cross-Head State Matrix Activation
  $RUN "$SCRIPT_DIR/exp1_cross_head.py" \
    --model "$MODEL_ID" --model-label "$LABEL" \
    --output-dir "$OUT_DIR/exp1" --heads 0 1 4 8 --seq-len 2048

  # 2. Exp 2: Same-Head Cross-Length Stability
  $RUN "$SCRIPT_DIR/exp2_cross_length.py" \
    --model "$MODEL_ID" --model-label "$LABEL" \
    --output-dir "$OUT_DIR/exp2" --head 0 --lengths 128 256 512 1024 2048

  # 3A. Exp 3A: WikiText-2 State MSE, Output MSE & Perplexity (100 x 2048 tokens)
  $RUN "$SCRIPT_DIR/exp3a_wikitext_eval.py" \
    --model "$MODEL_ID" --model-label "$LABEL" \
    --calibration "$CALIB" --output-dir "$OUT_DIR/exp3a" \
    --dataset "Salesforce/wikitext" --split test \
    --num-chunks 100 --seq-len 2048 --window-size 16 --group-size 32 --include-ablations

  # 3B. Exp 3B: AIME 2026 & GPQA-Diamond across FP16, DAMP, LeapQuant, BCH-Alt (INT8/INT4/NF4)
  for BENCH in aime_2026 gpqa_diamond; do
    for PAIR in "fp16:fp16" "damp:int8" "damp:int4" "leapquant:int8" "leapquant:int4" "bch_alt:int8" "bch_alt:int4" "bch_alt:nf4"; do
      METHOD="${PAIR%%:*}"
      PREC="${PAIR##*:}"
      $RUN "$SCRIPT_DIR/exp3b_reasoning_eval.py" \
        --model "$MODEL_ID" --model-label "$LABEL" \
        --calibration "$CALIB" --benchmark "$BENCH" \
        --method "$METHOD" --precision "$PREC" \
        --output-dir "$OUT_DIR/exp3b" --window-size 16 --group-size 32 --batch-size 8
    done
  done
}

run_model_suite "Qwen/Qwen3.5-9B" "Qwen3.5-9B"
run_model_suite "inclusionAI/Ling-3.0-tiny" "Ling-3.0-tiny"

# 4. Exp 4: Efficiency Evaluation (Qwen3.5-9B geometry: 24 linear layers, 32 heads, 128x128)
$RUN "$SCRIPT_DIR/exp4_efficiency.py" \
  --output-dir "$OUT_DIR/exp4" \
  --num-layers 24 --num-heads 32 --dk 128 --dv 128 --batch-size 16

echo "Final report cluster suite complete! Outputs in: $OUT_DIR"
