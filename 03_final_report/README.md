# 03 — Final Report Codebase (`BCHQ` & `BCHQ-HP`)

Clean, reproducible, `uv`-managed experimental codebase supporting the CSCI5540 Final Report on **BCHQ** (Bilateral Channel-Scaled Hadamard Quantization, `--method bch_alt`) and **BCHQ-HP** (Hybrid Persistent low-rank subspace tracking, `--method bch_hybrid`) for hybrid linear-attention LLMs (**Gated DeltaNet / GDN** and **Kimi Delta Attention / KDA**).

---

## Task-level quality evaluation: MGSM, MBPP and MBPP+

For the Qwen3.5-9B comparison of Native BF16, the local LeapQuant reference and
BCH-Alt, follow the **[MGSM and MBPP/MBPP+ run guide](../01_exploratory_experiments/leapquant_prototypes/docs/bch-benchmark-guide.md)**.
Each method answers 250 English math questions and generates 378 programs.
MBPP uses the base tests; MBPP+ requires passing both base and additional tests.

The [reference runner](../01_exploratory_experiments/leapquant_prototypes/leapquant/study/native_baseline.py)
has its own environment, calibration and grading steps. The scripts in this
directory do not run that comparison. Its generation timings are not measurements
of the fused kernels described below.

## Algorithm Summary

### 1. Pure Regular-Format `BCHQ` (Hardware-Regularity & Throughput Track)

To overcome both **structured outliers** and **anisotropic channel sensitivity** ($Q_u, \gamma_u, M_j$) under pure low-bit state formats (`INT8`, `INT6`, `INT4`, `NF4`, `NVFP4`):

$$S_q = W_k^{-1} H_k^\top \mathcal{Q}_b\!\left(H_k W_k S W_v H_v\right) H_v^\top W_v^{-1}$$

### 2. `BCHQ-HP` (Ultra-Long 4-Bit Reasoning Track)

For ultra-long reasoning chains ($>16\text{K}$ tokens), `BCHQ-HP` pairs a compact FP16 rank-$r$ compensator with `BCHQ` residual NF4 quantization:

$$S_q = L R + W_k^{-1} H_k^\top \mathcal{Q}_b\!\left(H_k W_k (S - L R) W_v H_v\right) H_v^\top W_v^{-1}$$

At each window boundary ($W=64$, matching FlashLinearAttention's native chunk size), subspace iteration is warm-started from the previous window's orthonormal left basis $U_{t-W}$ blended with a $10^{-3}$ exploratory probe, followed by 3 subspace iterations and twice-orthogonalized modified Gram–Schmidt. At $r=6, G=16$, `BCHQ-HP` uses **6.50 effective bits** (strictly fewer than `LeapQuant` at `6.625` bits).

### 3. Core Components

1. **Offline WikiText-2 Calibration (`scripts/calibrate.py`)**: Single FP16/BF16 forward pass over WikiText-2 chunks (`--horizon 32768` supported) collecting $E_{u,j}$, $Q_u$, $\rho_u \implies \gamma_u$, and $M_j = \|W_O[:, j]\cdot g_{\text{norm},j}\|_2^2$.
2. **Globally Convex Closed-Form 1/4-Power BCD Solver (`src/bch_report/calibration.py`)**: Solves the log-domain Geometric Program via alternating Cauchy–Schwarz 1/4-power updates with exact projection onto $\{\prod w_i = 1\} \cap [0.05, 20.0]$ and verifies KKT global optimality.
3. **2D Fast Walsh–Hadamard Rotation (`src/bch_report/hadamard.py`) & Portable Triton Fused Kernels (`src/bch_report/triton_kernels.py`)**: Single-kernel fused readouts (7-stage pure-register 1D FWHT + on-the-fly `INT8`/`INT6`/`INT4`/`NF4`/`NVFP4` dequantization, zero intermediate HBM writeback) and two-stage zero-spill SRAM BF16 Tensor-Core 2D-FWHT + register-resident group quantization. Verified across NVIDIA Ampere (RTX 3070 `sm_86`), Hopper (H100 `sm_90`), and Blackwell (RTX PRO 6000 `sm_120`).
4. **Unified Comparison Baselines (`src/bch_report/quantizers.py`)**:
   - `Full Precision (FP16 / BF16 / FP32)` — lossless ceiling
   - `Naive AbsMax` — group-wise symmetric `INT8` / `INT6` / `INT4` / `NF4` / `NVFP4`
   - `DAMP` (arXiv:2608.27513) — decay-aware mixed precision (top-$\kappa$ high-risk key channels in FP16)
   - `LeapQuant` (arXiv:2609.38166) — low-rank FP16 compensator tokens + row residual smoothing + group quantization (with equivalent single-kernel Triton fused readout)
   - `BCHQ` (`--method bch_alt`) & `BCHQ-HP` (`--method bch_hybrid`) (Ours)

---

## Verified Final Report Results (`Qwen3.5-9B`)

| Benchmark | Method | Eff. Bits | Result |
|---|---|---:|---|
| **AIME 2026** (64K, RTX PRO 6000) | `BCHQ-HP (NF4, r=6, W=64, G=16)` | **6.50** | **83.33%** overall (**96.2%** on completed `<64K` items; beats BF16 `64.79%`, matches LeapQuant `85.00%` at `6.625` bits / 81K cap)\* |
| **AIME 2026** (pure non-compensator) | `BCHQ (INT6, W=16, G=32)` | **6.50** | **53.33%** (vs. `BCHQ INT4` `1.67%`) |
| **WikiText-2 PPL** (204K tok, `W=16, G=32`) | `BCHQ (NF4)` vs `LeapQuant (INT4)` | **4.50** vs 6.12 | **7.6998** (beats FP16 `7.7070`) vs `8.1212` |
| **RTX PRO 6000 Efficiency** (`B=64, W=16, G=32`) | `BCHQ (INT4 / INT6)` vs `LeapQuant` | **4.50 / 6.50** | **7.10×** memory reduction (`432.4 MB` vs `3072.0 MB`), Readout **`0.023 ms`** (beats FP16 `0.027 ms`), Quant **`8.30–8.35×`** faster |
| **One-Layer Latency Scaling** (`B=256, W=16, G=32`) | `BCHQ (INT4)` vs FP32 / FP16 / LeapQuant | **4.50** | Readout **`0.0585 ms`** (`6.22×` vs FP32, `3.34×` vs FP16); Amortized **`0.1306 ms`** (**`2.78×`** vs FP32, **`1.76×`** vs FP16, **`4.53×`** vs LeapQuant) |

\* Among the 4 items truncated at 64K tokens, 3 (`aime2026_014`, `027`, `028`) remained coherent multi-step reasoning hitting the 64K budget, and only 1 (`aime2026_009`) entered a late repetition loop. All corresponding raw result artifacts are stored under `results/pro6000/`.

---

## Supported Models

| Linear Attention Type | Local Verification (8GB GPU) | Full Report (Cluster GPU) |
|---|---|---|
| **Gated DeltaNet (GDN)** | `Qwen/Qwen3.5-0.8B` | `Qwen/Qwen3.5-9B` |
| **Kimi Delta Attention (KDA)** | `inference-optimization/Kimi-K3-0.40B` | `inclusionAI/Ling-3.0-tiny` |

---

## Experiments & Commands

### Setup with `uv`
```bash
cd 03_final_report
uv sync --extra dev          # Core + pytest
uv sync --extra kda          # Optional: installs fla-core for Kimi-K3 / Ling-3.0-tiny
uv run pytest -v             # Verify all mathematical & algorithmic invariants
```

### 0. Offline WikiText-2 Calibration (BCH-Alt + DAMP)
```bash
uv run python scripts/calibrate.py \
  --model Qwen/Qwen3.5-9B \
  --output results/qwen35_9b_calib.pt \
  --dataset mindchain/wikitext2 --split train \
  --num-chunks 35 --seq-len 2048 --window-size 16 --group-size 32
```

### Experiment 1 — Cross-Head Activation State Structure
```bash
uv run python scripts/exp1_cross_head.py \
  --model Qwen/Qwen3.5-9B --model-label Qwen3.5-9B \
  --output-dir results/exp1 --heads 0 1 4 8 --seq-len 2048
```
Outputs `RdBu_r` heatmaps (PNG + PDF) explicitly labeled with Model, Layer, and Head, plus cross-head heterogeneity JSON (kurtosis, Gini, pairwise cosine & top-10 Jaccard).

### Experiment 2 — Same-Head Cross-Length Pattern Stability
```bash
uv run python scripts/exp2_cross_length.py \
  --model Qwen/Qwen3.5-9B --model-label Qwen3.5-9B \
  --output-dir results/exp2 --head 0 --lengths 128 256 512 1024 2048
```
Outputs multi-length heatmaps + normalized key/value channel energy profiles + Spearman/Cosine stability metrics justifying fixed offline calibration.

### Experiment 3A — WikiText-2 Fidelity (State MSE, Attn Output MSE, Perplexity)
```bash
uv run python scripts/exp3a_wikitext_eval.py \
  --model Qwen/Qwen3.5-0.8B --model-label Qwen3.5-0.8B \
  --calibration results/qwen35_08b_calib.pt \
  --output-dir results/exp3a \
  --dataset Salesforce/wikitext --split test \
  --num-chunks 100 --seq-len 2048 --window-size 16 --group-size 32 --include-bch-v2
```
Prints a terminal comparison table with relative MSE reduction ratios (`OutMSE vs Naive`, `OutMSE vs LeapQ`) and exports JSON, CSV, LaTeX `.tex`, and PNG/PDF figures.

### Experiment 3B — Long-Horizon Reasoning (`AIME 2026`, 64K)
```bash
uv run python scripts/exp3b_reasoning_eval.py \
  --model Qwen/Qwen3.5-9B --model-label Qwen3.5-9B \
  --calibration results/pro6000/calibration/qwen35_9b_h32k_g16.pt \
  --benchmark aime_2026 --method bch_hybrid --precision nf4 --hybrid-rank 6 \
  --window-size 64 --group-size 16 --max-new-tokens 65536 --batch-size 12 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --seed 0 \
  --output-dir results/pro6000/pro6000_aime_64k
```
Supports `--benchmark {aime_2026,gpqa_diamond}`, `--method {fp16,naive,damp,leapquant,bch_alt,bch_hybrid}`, `--precision {fp16,int8,int6,int4,nf4,nvfp4}`, sampling (`--temperature`, `--top-p`, `--top-k`, `--seed`), resumable JSONL checkpointing, and `--shard-count` / `--shard-index` for multi-GPU servers.

### Experiment 4 — Efficiency (Memory Bandwidth & Runtime Speed)
```bash
uv run python scripts/exp4_efficiency.py \
  --output-dir results/exp4 \
  --num-layers 24 --num-heads 32 --dk 128 --dv 128 --batch-size 16
```
Prints a terminal efficiency table with exact effective bits, bandwidth savings vs FP32/FP16, and boundary compression speedup vs LeapQuant, plus exports JSON, CSV, LaTeX `.tex`, and PNG/PDF plots.
