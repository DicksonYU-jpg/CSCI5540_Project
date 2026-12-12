#!/usr/bin/env bash
# Turnkey H100 / RTX PRO 6000 Cluster Reproduction Script for CSCI5540 Final Report
# Models: Qwen/Qwen3.5-9B (GDN) & inclusionAI/Ling-3.0-tiny (KDA)
# Benchmarks: WikiText-2 (MSE & PPL + ablations + BCH-v3), MathArena/aime_2026,
#             fingertap/GPQA-Diamond, and Exp 4 Triton Fused efficiency sweep.
#
# Run with uv (recommended inside tmux/screen):
#   cd 03_final_report && uv sync --extra kda && AUTO_PUSH=1 bash scripts/run_all_cluster.sh
#
# Optional env overrides (auto-tuned for H100 80GB / RTX PRO 6000 96GB / 48GB GPUs):
#   OUT_DIR=...               (default: 03_final_report/results/cluster_final)
#   EXP3B_BATCH_SIZE=...      (auto: 32 on >=75GB VRAM, 16 on <75GB; 16 if PARALLEL_MODELS=1)
#   EXP3B_MAX_NEW_TOKENS=4096 (default: 4096 for full CoT reasoning on AIME/GPQA)
#   EXP4_BATCH_SIZE=64        (default: 64 primary summary table)
#   EXP4_BATCH_SWEEP="1 4 16 32 64 128"
#   EXP3A_NUM_CHUNKS=100      (default: 100 x 2048 tokens)
#   PARALLEL_MODELS=0         (set 1 on >=80GB GPU to run 9B & Ling concurrently in Stages 2-4)
#   DISABLE_THINKING=0        (set 1 to disable CoT thinking mode for faster Exp 3B)
#   RUN_EXP3B_ABLATIONS=0     (set 1 to also run Stage 5 Exp 3B ablations; Exp 3A always includes them)
#   AUTO_PUSH=0               (set 1 to auto git add/commit/push results on completion)
#   GIT_BRANCH=main           (target branch when AUTO_PUSH=1)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$REPORT_DIR/.." && pwd)"
OUT_DIR="${OUT_DIR:-$REPORT_DIR/results/cluster_final}"
mkdir -p "$OUT_DIR"

RUN="${RUN:-uv run --project $REPORT_DIR python}"
export PYTHONPATH="$REPORT_DIR/src:${PYTHONPATH:-}"

# Auto-detect GPU VRAM (MiB) so the same script scales cleanly across H100 (80GB),
# RTX PRO 6000 Blackwell (96GB), and RTX 6000 Ada (48GB).
GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo 0)"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo Unknown-GPU)"

PARALLEL_MODELS="${PARALLEL_MODELS:-0}"
if [[ -z "${EXP3B_BATCH_SIZE:-}" ]]; then
  if [[ "$PARALLEL_MODELS" == "1" ]]; then
    EXP3B_BATCH_SIZE=16
  elif [[ "${GPU_VRAM_MIB:-0}" -ge 75000 ]]; then
    EXP3B_BATCH_SIZE=32
  else
    EXP3B_BATCH_SIZE=16
  fi
fi

EXP3B_MAX_NEW_TOKENS="${EXP3B_MAX_NEW_TOKENS:-4096}"
EXP4_BATCH_SIZE="${EXP4_BATCH_SIZE:-64}"
# shellcheck disable=SC2206
EXP4_BATCH_SWEEP=(${EXP4_BATCH_SWEEP:-1 4 16 32 64 128})
EXP3A_NUM_CHUNKS="${EXP3A_NUM_CHUNKS:-100}"
DISABLE_THINKING="${DISABLE_THINKING:-0}"
RUN_EXP3B_ABLATIONS="${RUN_EXP3B_ABLATIONS:-0}"
AUTO_PUSH="${AUTO_PUSH:-0}"
GIT_BRANCH="${GIT_BRANCH:-main}"

EXTRA_EXP3B_FLAGS=()
if [[ "$DISABLE_THINKING" == "1" ]]; then
  EXTRA_EXP3B_FLAGS+=(--disable-thinking)
fi

echo "================================================================"
echo " CSCI5540 Final Report — Turnkey Cluster Benchmark Suite"
echo " GPU Detected : ${GPU_NAME} (${GPU_VRAM_MIB} MiB)"
echo " Models       : Qwen/Qwen3.5-9B (GDN), inclusionAI/Ling-3.0-tiny (KDA)"
echo " Exp 3A       : 15 methods (incl. BCH-v3 + all ablations), ${EXP3A_NUM_CHUNKS} x 2048 tokens"
echo " Exp 3B       : AIME 2026 + GPQA-Diamond | B=${EXP3B_BATCH_SIZE} | max_tok=${EXP3B_MAX_NEW_TOKENS} | parallel=${PARALLEL_MODELS}"
echo " Exp 4        : 12 methods, Triton Fused (B=${EXP4_BATCH_SIZE}, sweep=${EXP4_BATCH_SWEEP[*]})"
echo " Output Dir   : $OUT_DIR"
echo "================================================================"

run_core_suite() {
  local MODEL_ID="$1"
  local LABEL="$2"
  local CALIB="$OUT_DIR/${LABEL}_wikitext2_calib.pt"

  echo "================================================================"
  echo " [Stage 1/4] Calibration (incl. Fisher+L3) + Exp 1 + Exp 2 + Exp 3A: $LABEL"
  echo "================================================================"

  # 0. Calibration: 35 chunks x 2048 tokens on WikiText-2 train + 8-chunk Fisher pass for BCH-v3
  $RUN "$SCRIPT_DIR/calibrate.py" \
    --model "$MODEL_ID" --output "$CALIB" \
    --dataset "mindchain/wikitext2" --split train \
    --num-chunks 35 --seq-len 2048 --window-size 16 --group-size 32 \
    --fisher-chunks 8 --fisher-seq-len 512 --v3-energy-p 3.0 --v3-fisher-alpha 0.5

  # 1. Exp 1: Cross-Head State Matrix Activation
  $RUN "$SCRIPT_DIR/exp1_cross_head.py" \
    --model "$MODEL_ID" --model-label "$LABEL" \
    --output-dir "$OUT_DIR/exp1" --heads 0 1 4 8 --seq-len 2048

  # 2. Exp 2: Same-Head Cross-Length Stability
  $RUN "$SCRIPT_DIR/exp2_cross_length.py" \
    --model "$MODEL_ID" --model-label "$LABEL" \
    --output-dir "$OUT_DIR/exp2" --head 0 --lengths 128 256 512 1024 2048

  # 3A. Exp 3A: WikiText-2 State MSE, Output MSE & Perplexity (all 15 methods incl. BCH-v3 & ablations)
  $RUN "$SCRIPT_DIR/exp3a_wikitext_eval.py" \
    --model "$MODEL_ID" --model-label "$LABEL" \
    --calibration "$CALIB" --output-dir "$OUT_DIR/exp3a" \
    --dataset "Salesforce/wikitext" --split test \
    --num-chunks "$EXP3A_NUM_CHUNKS" --seq-len 2048 \
    --window-size 16 --group-size 32 --include-ablations
}

run_exp3b_group() {
  local MODEL_ID="$1"
  local LABEL="$2"
  local GROUP_NAME="$3"
  shift 3
  local PAIRS=("$@")
  local CALIB="$OUT_DIR/${LABEL}_wikitext2_calib.pt"

  echo "================================================================"
  echo " Exp 3B ($GROUP_NAME): $LABEL | B=${EXP3B_BATCH_SIZE} | max_new_tokens=${EXP3B_MAX_NEW_TOKENS}"
  echo "================================================================"

  for BENCH in aime_2026 gpqa_diamond; do
    for PAIR in "${PAIRS[@]}"; do
      METHOD="${PAIR%%:*}"
      PREC="${PAIR##*:}"
      $RUN "$SCRIPT_DIR/exp3b_reasoning_eval.py" \
        --model "$MODEL_ID" --model-label "$LABEL" \
        --calibration "$CALIB" --benchmark "$BENCH" \
        --method "$METHOD" --precision "$PREC" \
        --output-dir "$OUT_DIR/exp3b" \
        --window-size 16 --group-size 32 \
        --batch-size "$EXP3B_BATCH_SIZE" \
        --max-new-tokens "$EXP3B_MAX_NEW_TOKENS" \
        "${EXTRA_EXP3B_FLAGS[@]}"
    done
  done
}

run_exp3b_both_models() {
  local GROUP_NAME="$1"
  shift
  if [[ "$PARALLEL_MODELS" == "1" ]]; then
    run_exp3b_group "Qwen/Qwen3.5-9B" "Qwen3.5-9B" "$GROUP_NAME" "$@" &
    local PID1=$!
    run_exp3b_group "inclusionAI/Ling-3.0-tiny" "Ling-3.0-tiny" "$GROUP_NAME" "$@" &
    local PID2=$!
    wait "$PID1"
    wait "$PID2"
  else
    run_exp3b_group "Qwen/Qwen3.5-9B" "Qwen3.5-9B" "$GROUP_NAME" "$@"
    run_exp3b_group "inclusionAI/Ling-3.0-tiny" "Ling-3.0-tiny" "$GROUP_NAME" "$@"
  fi
}

# ------------------------------------------------------------------
# Stage 0: Exp 4 Triton Fused Efficiency Sweep (always isolated GPU!)
# ------------------------------------------------------------------
echo "================================================================"
echo " [Stage 0/4] Exp 4 Triton Fused Efficiency Sweep (B=${EXP4_BATCH_SIZE}, sweep=${EXP4_BATCH_SWEEP[*]})"
echo "================================================================"
$RUN "$SCRIPT_DIR/exp4_efficiency.py" \
  --output-dir "$OUT_DIR/exp4" \
  --num-layers 24 --num-heads 32 --dk 128 --dv 128 \
  --batch-size "$EXP4_BATCH_SIZE" \
  --batch-sweep "${EXP4_BATCH_SWEEP[@]}" \
  --warmup 15 --iters 60

# ------------------------------------------------------------------
# Stage 1: Core Suite (Calibration + Exp 1 + Exp 2 + Exp 3A)
# ------------------------------------------------------------------
run_core_suite "Qwen/Qwen3.5-9B" "Qwen3.5-9B"
run_core_suite "inclusionAI/Ling-3.0-tiny" "Ling-3.0-tiny"

# ------------------------------------------------------------------
# Stage 2: Exp 3B P0 Core 4-bit (FP16 + BCH-Alt + LeapQuant + DAMP)
# ------------------------------------------------------------------
CORE_4BIT=("fp16:fp16" "bch_alt:nf4" "bch_alt:int4" "leapquant:int4" "damp:int4")
run_exp3b_both_models "Stage 2/4 — P0 FP16+4bit" "${CORE_4BIT[@]}"

# ------------------------------------------------------------------
# Stage 3: Exp 3B P0.5 Clean BCH-v3 (Fisher + L3, zero overhead)
# ------------------------------------------------------------------
V3_4BIT=("bch_v3:nf4" "bch_v3:int4")
run_exp3b_both_models "Stage 3/4 — P0.5 BCH-v3 4bit" "${V3_4BIT[@]}"

# ------------------------------------------------------------------
# Stage 4: Exp 3B P1 INT8 Comparison (completes full main table)
# ------------------------------------------------------------------
INT8_PAIRS=("bch_alt:int8" "leapquant:int8" "damp:int8")
run_exp3b_both_models "Stage 4/4 — P1 INT8" "${INT8_PAIRS[@]}"

# ------------------------------------------------------------------
# Stage 5 (Optional): Exp 3B Ablations & Naive Baseline
# Off by default because Exp 3A already covers all ablations cleanly.
# Enable with: RUN_EXP3B_ABLATIONS=1 bash scripts/run_all_cluster.sh
# ------------------------------------------------------------------
if [[ "$RUN_EXP3B_ABLATIONS" == "1" ]]; then
  ABLATION_PAIRS=("naive:int4" "bch_v2:int4" "hadamard_only:int4" "bch_no_temporal:int4")
  run_exp3b_both_models "Stage 5 — Optional Ablations" "${ABLATION_PAIRS[@]}"
else
  echo " [Stage 5] Skipped optional Exp 3B ablations (already covered in Exp 3A). Set RUN_EXP3B_ABLATIONS=1 to enable."
fi

echo "================================================================"
echo " Final report cluster suite complete! Outputs in: $OUT_DIR"
echo "================================================================"

if [[ "$AUTO_PUSH" == "1" ]]; then
  echo " [Git] Committing and pushing results to origin/${GIT_BRANCH}..."
  cd "$REPO_ROOT"
  git add "$OUT_DIR"
  git commit -m "[Results] Add cluster final report benchmarks (${GPU_NAME})" || echo "No new result changes to commit."
  git push origin "$GIT_BRANCH"
else
  echo ""
  echo "To push results to GitHub manually (large *.pt files are auto-ignored by .gitignore):"
  echo "  cd \"$REPO_ROOT\""
  echo "  git add 03_final_report/results/cluster_final"
  echo "  git commit -m '[Results] Add cluster final report benchmarks'"
  echo "  git push origin main"
fi
