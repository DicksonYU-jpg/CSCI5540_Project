# 01 — Exploratory & Tested Experiments (`我們測試過的`)

This directory archives all exploratory quantization pipelines, early prototypes, and intermediate study runs conducted during the CSCI5540 project before converging on the final BCH-Alt recurrent-state quantization methodology.

## Structure

| Subdirectory | What was tested | Key Takeaways |
|---|---|---|
| [`weight_quantization/`](weight_quantization/) | Weight-only fake-quantization runners (`AWQ`, `HQQ`, `GPTQ`, `QuaRot`, `SpinQuant`, `FlatQuant`) on `Qwen3.5-0.8B` | Established baseline quantization harness; confirmed that for hybrid linear-attention LLMs, recurrent state memory/bandwidth—not only weights—is a primary bottleneck at low bit-widths. |
| [`kv_cache_kivi/`](kv_cache_kivi/) | Packed 2/4-bit `KIVI` KV-cache quantization (`kv_cache/kivi_core.py`) + paired Qwen3 quality evaluator (`evaluator.py`) + `Qwen3-1.7B` tinyMMLU/tinyGSM8k logs | Validated KV-cache compression on full-attention layers; highlighted that linear-attention layers maintain fixed-size 2D recurrent state matrices $S_t \in \mathbb{R}^{d_k \times d_v}$ requiring dedicated state quantization. |
| [`leapquant_prototypes/`](leapquant_prototypes/) | Adaptive/layerwise/dual-budget/theory-selection LeapQuant prototypes (`leapquant/`), earlier MGSM/MBPP 4-arm BCH harness (`leapquant/study/`), and diagnostic evidence JSONs | Explored per-layer precision/window allocation, theory-based error surrogates, and early BCH-Alt prototyping that directly informed the unified final report codebase in [`../03_final_report/`](../03_final_report/). |

## Notes

- All files were preserved via `git mv` so full Git commit history remains intact (`archive_manifest.json` records the earlier archival mapping).
- For the presentation results (H100 `Qwen3.5-0.8B` window/precision sweep), see [`../02_presentation/`](../02_presentation/).
- For the clean, reproducible final report codebase (GDN + KDA, WikiText-2 MSE/PPL, AIME 2026 & GPQA-Diamond, Efficiency), see [`../03_final_report/`](../03_final_report/).
