# Qwen3.5 recurrent-state precision and window allocation

The current fixed 4-bit/window-16 BCH four-arm MGSM English250 + MBPP+378
panel has a separate [runnable benchmark guide](docs/bch-benchmark-guide.md).
The Full/Half allocator workflow below describes the earlier study.

This study asks how to allocate recurrent-state precision and update windows
across Qwen3.5 linear-attention layers under shared memory and precision budgets.
Model weights stay BF16; compressed arms use custom FP32 recurrence, and full-attention KV stays
native. The current pipeline does not quantize weights or full-attention KV.

The main model is `Qwen/Qwen3.5-9B`; `Qwen/Qwen3.5-0.8B` provides a confirmation
panel. Each layer chooses a pair `(b, p)`: state precision `b` in {4, 6, 8} bits
and update window `p` in {8, 16, 32, 64}, with rank 6 compression. Offline calibration
scores all 12 candidates. The prescribed two-cap allocator selects layer
choices without using held-out correctness.

| Arm | Meaning |
|---|---|
| F | Downloaded uncompressed Qwen with native inference, kernels and cache state dtype (BF16 with BF16 weights). |
| U | Uniform state precision/window `(6, 16)` control. |
| J | Joint precision/window allocation using the theoretical score. |
| P | Precision allocation with window fixed at 16. |
| W | Window allocation with precision fixed at 6. |
| E | Joint allocation using empirical calibration error. |

The 9B model uses all six arms; the 0.8B confirmation uses F/U/J. MATH-500 and
MBPP+ measure generated-answer quality. PG19 streams support frozen-input
recurrent-error diagnostics and matched fixed-work profiling. Error evidence
separates initial, pre-compression and post-compression errors, recursion
residuals and diagnostic theory proxies. Profiling measures prefill, cached
decode, actual storage components and allocator peaks. Preparation recommends
Full/Half and stops. An explicit operator choice freezes membership; later
overruns leave an incomplete study, never an automatic tier downgrade.

After provisioning local checkpoints, prepared inputs, a compatible GPU and a
reviewed evaluator image, copy the [example config](leapquant/study/example.toml)
to `study.toml`, set absolute paths, and use the two-stage workflow:

```bash
.venv/bin/csci5540-study prepare --config /absolute/path/study.toml
# STOP: inspect run_dir/exports/decision.md, then choose one fitting tier.
.venv/bin/csci5540-study run --config /absolute/path/study.toml --tier full
# Use --tier half instead if chosen; after approval, plain run resumes.
```

Use the short [operator guide](docs/groupmate-guide.md) first and the
[experiment runbook](docs/experiment-runbook.md) for setup, exit codes,
source identity, admission, isolation and recovery. The [metrics inventory](docs/metrics.md)
describes exactly what raw evidence is saved and what can be regenerated.
The [configuration fields](leapquant/study/config.py) define operational settings;
the scientific protocol remains prescribed in code. `plan`, `status` and `report`
use the same entry point without loading checkpoints.

The [theory-selection note](docs/theory-selection.md) explains the implemented
calibrated absolute state-energy surrogate and the approved 12-pair grid. Both
tiers retain a frozen-input replay of all 12 pairs on the first two reserved 9B
PG19 TEST books, using the first 2048 recurrent updates after the 32-token prefill.
This is numerical analysis; Full/Half quality counts remain 3834/1917.
`theory-grid.csv`, `theory-grid-ranking.csv` and `theory-grid.svg` retain per-layer
energy comparisons, conditional ranks and a summed-layer energy heatmap. The
proxy is neither an accuracy theorem nor a guaranteed bound. Calibration and
all-pair timing pilots are charged preparation work; the full panel starts only
after a subsequent explicit `run --tier` approval.

Compressed state storage uses int8 containers plus FP32 scales, smoothing,
compensators and update buffers. F retains the actual native recurrent state dtype. Reported low-bit packed bytes are hypothetical, and do not
establish packed-kernel speedup. Memory components are end-of-work snapshots
plus allocator peaks, not per-token traces. Diagnostic profiling scopes overlap
and cannot be added to reconstruct primary wall time.

Local CPU tests and random tiny-model smoke checks validate mechanics only.
Production checkpoints, prepared benchmark data, BF16 GPU performance, H100
execution and evaluator container isolation have not been validated here; no
benchmark results or GPU speedup are claimed. Paired item bootstrap uncertainty
at one sampling seed does not establish robustness across experiment seeds.

The [numerical package overview](leapquant/README.md) links retained reference
validation. Earlier weight/KV and tiny benchmark workflows are preserved in the
[historical archive](archive/README.md); reproducing them requires their original
commit, including shared runtime files.

F preserves native Qwen inference. U/J versus F therefore include deployed runtime and state precision effects. Pure compression diagnostics use a separate internal custom FP32 capture and frozen-input replay control named `FP32-reference`; this is not a quality arm or native F. Memory reports measure actual stored tensors and dtypes, including native BF16 recurrent state, separately from hypothetical packed bytes. The frozen protocol records these semantics and rejects older FP32-F runs on resume; historical artifacts are not migrated. Local tiny-model checks do not establish real 9B/CUDA correctness, U/J quality or speed.
