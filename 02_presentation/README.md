# 02 — Presentation Materials (`Presentation 時用的`)

This directory contains the reproducible H100 benchmark suite, published JSON telemetry, and LaTeX result table used for the CSCI5540 project presentation.

## Contents

- [`qwen35_leapquant_tinybench/`](qwen35_leapquant_tinybench/)
  - `main.tex` — Presentation LaTeX table (`tab:qwen35-leapquant-windows`) comparing `FP32`, `BF16`, and `LeapQuant` across bit-widths (`8/6/4-bit`) and window sizes (`W = 16, 32, 64`) on `Qwen3.5-0.8B` (100 examples each on `tinyMMLU` and `tinyGSM8k`, NVIDIA H100, reasoning enabled).
  - `published/comparison.json`, `published/run_status.json`, `published/smoke.json` — Official published H100 measurement records.
  - `baseline-comparison.json` — Baseline comparison telemetry.
  - `run_official.py`, `run_windows.py`, `run_eval.py`, `aggregate_windows.py`, `compress_state.py`, `state_adapter.py`, `environment-h100.sh`, `launch_windows.sh` — Full H100 reproduction scripts.

## Key Presentation Finding (Motivation for Final Report)

| Recurrent State (`Qwen3.5-0.8B`, BF16 weights) | tinyMMLU Acc | tinyMMLU Tok/s | tinyMMLU Peak (GiB) | tinyGSM8k Acc | tinyGSM8k Tok/s | tinyGSM8k Peak (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 43% | 214.8 | 7.01 | 67% | 242.4 | 7.01 |
| BF16 | 39% | **230.2** | 6.87 | 60% | **266.6** | 6.87 |
| LeapQuant 8-bit ($W=16$) | **44%** | 198.0 | 6.89 | 65% | 207.9 | 6.89 |
| LeapQuant 8-bit ($W=32$) | 37% | 167.4 | 6.96 | 66% | 200.4 | 6.96 |
| LeapQuant 8-bit ($W=64$) | 39% | 163.1 | 7.11 | **69%** | 185.9 | 7.11 |
| LeapQuant 6-bit ($W=16$) | 41% | 185.5 | 6.90 | 62% | 206.1 | 6.90 |
| **LeapQuant 4-bit ($W=16$)** | **18%** | 205.5 | **3.98** | **2%** | 216.9 | **4.61** |

**Takeaway:** While 8-bit and 6-bit LeapQuant preserve accuracy, pushing recurrent states to **4-bit ($W=16$)** causes severe accuracy collapse (**43% → 18%** on tinyMMLU, **67% → 2%** on tinyGSM8k) due to structured outliers and anisotropic channel sensitivity. This directly motivates our **BCH-Alt** algorithm implemented and evaluated in [`../03_final_report/`](../03_final_report/).
