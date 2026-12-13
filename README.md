# CSCI5540 Project — Recurrent-State Quantization for Hybrid Linear-Attention LLMs

This repository is organized into **three clearly separated categories** reflecting the complete lifecycle of our CSCI5540 project:

| Category | Directory | Purpose & Contents |
|---|---|---|
| **1. Exploratory Experiments & Task Evaluation** | [`01_exploratory_experiments/`](01_exploratory_experiments/) | MGSM and MBPP/MBPP+ evaluation on Qwen3.5-9B, early weight quantization (`AWQ`, `HQQ`, `GPTQ`, `QuaRot`, `SpinQuant`, `FlatQuant`), `KIVI` KV-cache quantization + `Qwen3-1.7B` logs, and `LeapQuant` prototypes. |
| **2. Presentation Materials** | [`02_presentation/`](02_presentation/) | H100 `Qwen3.5-0.8B` LeapQuant window & bit-width sweep (`tinyMMLU` / `tinyGSM8k`), published JSON telemetry, and presentation LaTeX table (`main.tex`). |
| **3. Final Report Codebase** | [`03_final_report/`](03_final_report/) | Clean, `uv`-managed, reproducible **BCH-Alt** & **BCH-Hybrid-Persistent** codebase supporting **GDN** (`Qwen3.5-0.8B / 9B`) & **KDA** (`Kimi-K3-0.40B / Ling-3.0-tiny`), portable single-kernel Triton fused kernels (`INT8`, `INT6`, `INT4`, `NF4`, `NVFP4`), and **Experiments 1–4** with verified RTX PRO 6000 Blackwell & RTX 3070 results. |

---

## Task-level quality: MGSM, MBPP and MBPP+ (Qwen3.5-9B)

**[Run the comparison](01_exploratory_experiments/leapquant_prototypes/docs/bch-benchmark-guide.md)** · [Runner](01_exploratory_experiments/leapquant_prototypes/leapquant/study/native_baseline.py) · [Configuration](01_exploratory_experiments/leapquant_prototypes/leapquant/study/config.py)

How does recurrent-state compression affect math and code generation? We compared
**Native BF16**, the **LeapQuant reference** and **BCH-Alt** on the same 250 English
MGSM questions and 378 sanitized coding tasks. MBPP and MBPP+ score the same
programs with different tests. The guide also describes a separate four-arm ablation plan.

This study uses its own reference runner, not the `03_final_report` launchers.
With the study dependencies installed, check the CLI without loading a model:

```bash
cd 01_exploratory_experiments/leapquant_prototypes
.venv/bin/python -m leapquant.study.native_baseline --help
```

For a full run, follow the guide for local checkpoints, the paired input file,
calibration and collection. MGSM is scored during collection. **MBPP+ requires
separate sandbox grading**; generated solutions alone are not pass@1 results.

---

## Quick Start (Final Report Suite — `uv`)

```bash
cd 03_final_report

# 1. Sync environment with uv (add `--extra kda` for Kimi-K3 / Ling-3.0-tiny)
uv sync --extra dev

# 2. Run unit & mathematical verification tests (FWHT, BCD KKT optimality, NF4/INT4, GDN/KDA)
uv run pytest -v

# 3. Run local 8GB GPU verification suite (Qwen3.5-0.8B GDN: Calib + Exp 1–4)
bash scripts/run_all_local.sh

# 4. Run full GPU-cluster Final Report suite (Qwen3.5-9B + Ling-3.0-tiny: WikiText-2 + AIME 2026 + GPQA-Diamond)
bash scripts/run_all_cluster.sh
```

See [`03_final_report/README.md`](03_final_report/README.md) for detailed CLI options, mathematical derivations, and experiment outputs.

---

## Repository Tree Overview

```text
CSCI5540_Project/
├── README.md                              # Project Map (this file)
├── 01_exploratory_experiments/            # [1] Tested & exploratory pipelines
│   ├── README.md
│   ├── weight_quantization/               # AWQ, HQQ, GPTQ, QuaRot, SpinQuant, FlatQuant
│   ├── kv_cache_kivi/                     # KIVI KV-cache + Qwen3-1.7B evaluation archive
│   └── leapquant_prototypes/              # MGSM + MBPP/MBPP+ runner and LeapQuant prototypes
├── 02_presentation/                       # [2] Presentation benchmark & LaTeX table
│   ├── README.md
│   └── qwen35_leapquant_tinybench/        # H100 Qwen3.5-0.8B sweep (main.tex + published/)
└── 03_final_report/                       # [3] Final Report BCH-Alt experiment suite (uv)
    ├── README.md
    ├── pyproject.toml
    ├── configs/                           # local_rtx3070.json, full_report_cluster.json
    ├── src/bch_report/                    # Core algorithms, GDN/KDA adapter, datasets, plotting
    ├── scripts/                           # calibrate.py, exp1..exp4, run_all_local/cluster.sh
    ├── results/                           # Verified figures (PNG/PDF), CSV/JSON, LaTeX tables
    └── tests/                             # pytest verification suite
```

## Team
- Dickson, Kelvin, Justin, Qing (CSCI5540)
