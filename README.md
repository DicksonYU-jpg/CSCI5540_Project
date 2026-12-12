# CSCI5540 Project — Recurrent-State Quantization for Hybrid Linear-Attention LLMs

This repository is organized into **three clearly separated categories** reflecting the complete lifecycle of our CSCI5540 project:

| Category | Directory | Purpose & Contents |
|---|---|---|
| **1. Exploratory & Tested Experiments** (`我們測試過的`) | [`01_exploratory_experiments/`](01_exploratory_experiments/) | Early weight quantization (`AWQ`, `HQQ`, `GPTQ`, `QuaRot`, `SpinQuant`, `FlatQuant`), `KIVI` KV-cache quantization + `Qwen3-1.7B` logs, and intermediate `LeapQuant` adaptive/dual-budget/MGSM-MBPP study prototypes. |
| **2. Presentation Materials** (`Presentation 時用的`) | [`02_presentation/`](02_presentation/) | H100 `Qwen3.5-0.8B` LeapQuant window & bit-width sweep (`tinyMMLU` / `tinyGSM8k`), published JSON telemetry, and presentation LaTeX table (`main.tex`) demonstrating 4-bit LeapQuant accuracy collapse. |
| **3. Final Report Codebase** (`Final Report 用的`) | [`03_final_report/`](03_final_report/) | Clean, `uv`-managed, reproducible **BCH-Alt** codebase supporting **GDN** (`Qwen3.5-0.8B / 9B`) & **KDA** (`Kimi-K3-0.40B / Ling-3.0-tiny`), all 5 methods (`Full Precision`, `Naive`, `DAMP`, `LeapQuant`, `BCH-Alt INT8/INT4/NF4`), and **Experiments 1–4** with terminal tables, LaTeX tables, and publication-quality figures. |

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
│   └── leapquant_prototypes/              # Adaptive/dual-budget LeapQuant & early BCH study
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
