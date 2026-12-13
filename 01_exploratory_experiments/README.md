# 01 — Exploratory Experiments & Task Evaluation

**Looking for MGSM, MBPP or MBPP+?** Start with the [Qwen3.5-9B run guide](leapquant_prototypes/docs/bch-benchmark-guide.md).
The [task evaluation code](leapquant_prototypes/leapquant/study/) lives here alongside
the earlier quantization experiments. Use the study environment inside
`leapquant_prototypes/` rather than the final report's `uv` environment.

## Structure

| Subdirectory | What was tested | Key Takeaways |
|---|---|---|
| [`weight_quantization/`](weight_quantization/) | Weight-only fake-quantization runners (`AWQ`, `HQQ`, `GPTQ`, `QuaRot`, `SpinQuant`, `FlatQuant`) on `Qwen3.5-0.8B` | Established baseline quantization harness; confirmed that for hybrid linear-attention LLMs, recurrent state memory/bandwidth—not only weights—is a primary bottleneck at low bit-widths. |
| [`kv_cache_kivi/`](kv_cache_kivi/) | Packed 2/4-bit `KIVI` KV-cache quantization (`kv_cache/kivi_core.py`) + paired Qwen3 quality evaluator (`evaluator.py`) + `Qwen3-1.7B` tinyMMLU/tinyGSM8k logs | Validated KV-cache compression on full-attention layers; highlighted that linear-attention layers maintain fixed-size 2D recurrent state matrices $S_t \in \mathbb{R}^{d_k \times d_v}$ requiring dedicated state quantization. |
| [`leapquant_prototypes/`](leapquant_prototypes/) | Paired MGSM and MBPP/MBPP+ evaluation, BCH ablations and adaptive/layerwise/dual-budget/theory-selection LeapQuant prototypes | The task comparison uses Native BF16, the local LeapQuant reference and BCH-Alt. The [final report suite](../03_final_report/) uses separate launchers and kernels. |

## Notes

- All files were preserved via `git mv` so full Git commit history remains intact (`archive_manifest.json` records the earlier archival mapping).
- For the presentation results (H100 `Qwen3.5-0.8B` window/precision sweep), see [`../02_presentation/`](../02_presentation/).
- For the clean, reproducible final report codebase (GDN + KDA, WikiText-2 MSE/PPL, AIME 2026 & GPQA-Diamond, Efficiency), see [`../03_final_report/`](../03_final_report/).
