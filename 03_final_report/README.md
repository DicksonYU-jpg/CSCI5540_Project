# 03 — Final Report Codebase (`BCH-Alt` Recurrent-State Quantization)

Clean, reproducible, `uv`-managed experimental codebase supporting the CSCI5540 Final Report on **BCH-Alt (Bilateral Channel-Scaled Hadamard Alternating Optimization)** for hybrid linear-attention LLMs (**Gated DeltaNet / GDN** and **Kimi Delta Attention / KDA**).

---

## Algorithm Summary (`BCH-Alt`)

To overcome both **structured outliers** and **anisotropic channel sensitivity** ($Q_u, \gamma_u, M_j$) under pure low-bit state formats (INT4 / NF4 / INT8, `window_size=16`, `group_size=32`):

$$S_q = W_k^{-1} H_k^\top \mathcal{Q}_b\!\left(H_k W_k S W_v H_v\right) H_v^\top W_v^{-1}$$

1. **Offline WikiText-2 Calibration (`scripts/calibrate.py`)**: Single FP16/BF16 forward pass over 35 chunks × 2048 tokens (`Salesforce/wikitext` or `mindchain/wikitext2`) collecting $E_{u,j} = \mathbb{E}[S_{u,j}^2]$, $Q_u = \mathbb{E}[q_{t,u}^2]$, $\rho_u = \mathbb{E}[\alpha_{t,u}(1-\beta_t k_{t,u}^2)] \implies \gamma_u = \frac{1-\rho_u^{2T}}{1-\rho_u^{2p}}$, and $M_j = \|W_O[:, j]\cdot g_{\text{norm},j}\|_2^2$.
2. **Globally Convex Closed-Form 1/4-Power BCD Solver (`src/bch_report/calibration.py`)**: Solves the log-domain Geometric Program via alternating Cauchy–Schwarz 1/4-power updates with exact projection onto $\{\prod w_i = 1\} \cap [0.05, 20.0]$ and verifies KKT global optimality.
3. **2D Fast Walsh–Hadamard Rotation (`src/bch_report/hadamard.py`) & Portable Triton Fused Kernels (`src/bch_report/triton_kernels.py`)**: $O(d \log d)$ orthonormal rotation homogenizing outliers into near-i.i.d. Gaussian coordinates — making **NF4** naturally matched to post-rotation states at the exact same ~4.5 effective bits as INT4. Includes portable Triton JIT fused INT4/NF4 state readout & INT4 group-pack kernels (zero FP32 state writeback to HBM, running identically on RTX 3070, A100, RTX 4090, and H100 with automatic PyTorch fallback on CPU).
4. **Unified Comparison Baselines (`src/bch_report/quantizers.py`)**:
   - `Full Precision (FP16 / FP32)` — lossless ceiling
   - `Naive AbsMax` — group-32 symmetric INT8 / INT4
   - `DAMP` (arXiv:2608.27513) — decay-aware mixed precision (top-$\kappa$ high-risk key channels in FP16, rest in group-32 INT8 / INT4)
   - `LeapQuant` (arXiv:2609.38166) — low-rank FP16 compensator tokens + row residual smoothing + group-32 INT8 / INT4
   - `BCH-Alt (Ours)` — bilateral scaled 2D FWHT + group-32 INT8 / packed INT4 / packed NF4 (plus 1D `BCH-v2` ablation)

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

### Experiment 3B — Reasoning Benchmarks (`AIME 2026` & `GPQA-Diamond`)
```bash
uv run python scripts/exp3b_reasoning_eval.py \
  --model Qwen/Qwen3.5-9B --model-label Qwen3.5-9B \
  --calibration results/qwen35_9b_calib.pt \
  --benchmark aime_2026 --method bch_alt --precision int4 \
  --output-dir results/exp3b --window-size 16 --group-size 32
```
Supports `--benchmark {aime_2026,gpqa_diamond}`, `--method {fp16,naive,damp,leapquant,bch_alt,bch_v2}`, `--precision {fp16,int8,int4,nf4}`, resumable JSONL checkpointing, and `--shard-count` / `--shard-index` for multi-GPU servers.

### Experiment 4 — Efficiency (Memory Bandwidth & Runtime Speed)
```bash
uv run python scripts/exp4_efficiency.py \
  --output-dir results/exp4 \
  --num-layers 24 --num-heads 32 --dk 128 --dv 128 --batch-size 16
```
Prints a terminal efficiency table with exact effective bits, bandwidth savings vs FP32/FP16, and boundary compression speedup vs LeapQuant, plus exports JSON, CSV, LaTeX `.tex`, and PNG/PDF plots.
