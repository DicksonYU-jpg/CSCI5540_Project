# Saved metrics and reproducibility

Paths below are relative to the configured `run_dir` unless stated otherwise.
This inventory follows the current [store](../leapquant/study/store.py),
[suite](../leapquant/study/suite.py), [runtime](../leapquant/study/runtime.py),
[replay](../leapquant/study/replay.py), [grading/input preparation](../leapquant/study/tasks.py),
[evaluator](evaluator/evaluator.py) and [report exporter](../leapquant/study/report.py).
It describes the production schema, not evidence that a production study has run.

| Retained data | Actual location | Units / denominator and use |
|---|---|---|
| Preparation, explicit choice and frozen plan | `state.json` | Preparation completion, original forecast/recommendation and pending decision; explicit operator tier/time/mechanism with contemporaneous budget; then atomically frozen task membership, item seeds, prompt IDs, policies, input/source identities and execution revision. A recommendation is not approval. |
| Physical work and spending | `attempts.jsonl` | Seconds per physical attempt, outcomes/failures and reservations. Unclosed attempts retain a separate conservative reservation charge; they are not measured successful work. |
| Gold/reference inputs | Configured `inputs` JSON, normally outside `run_dir` (default `output/study/inputs.json`) | MATH gold answers, MBPP canonical solutions and expanded base/plus inputs, tokenized streams, tokenizer/source provenance and disjoint memberships. Gold/reference data is not duplicated in each generation record. Required for regrading and recapture. |
| Raw generated answers | `records/quality/{model}/{arm}/{workload}/batch-*.json` | Per-item IDs, seeds, prompt/output token IDs, raw decoded text, EOS/length/budget finish status. Prefill/decode/generation seconds, generated tokens, actual cached forwards, padded prompt/decode token work, state and memory belong to the physical batch. Enables regrading, truncation analysis and throughput; no independent per-item latency or per-token TTFT trace. |
| Grades | `records/grades/{model}/{arm}/{workload}/batch-*.json` | Item correctness booleans/status; MBPP base/plus status and checked/passed counts from the sandbox; MATH status/boolean. Extracted code, parsed expressions, individual test-result vectors and stderr are not separately retained. Raw text, prepared inputs and pinned extraction/grading enable regrading. |
| Calibration and allocations | `records/calibration/{model}/layer-*.json`, `summary.json` in the same directory | Twelve `(b,p)` candidates per layer, empirical/theoretical scores, raw squared error/reference energy and scored-step counts, feasibility/SNR/rejection reasons, caps and chosen layer pairs. Relative MSE is summed squared error / summed reference energy; packed byte costs are models. |
| Long-stream error evidence | `records/error/{model}/book-*/` and `curves/{model}/book-*/{arm}/layer-*.jsonl` / `.pt` | Initial squared error E0, pre-compression/readout and post-compression state errors, accumulated raw errors/reference energies, per-step curves, recursion residuals, proxy ratios/exceedance counts and ex-post norm envelope. Selected lowest layers/first two heads retain noise, bias and cross-term tensors. Ratios and envelopes are diagnostics, not predictive guarantees. |
| Capture/replay inputs | `traces/{model}/` with per-capture manifests/initial states/tokens; capture records under `records/capture/` | Regenerable full capture chunks are deliberately released only after evidence commits. Retained inputs, identities and manifests support recapture with matching source/checkpoints; they do not imply all full traces remain on disk. |
| Primary fixed-work profile | `records/profile/{arm}/b{batch}-p{prompt}/repeat-*.json` (warmup separately) | Matched prefill/decode seconds, measured cached forwards, state/storage bytes, CUDA allocated/reserved peak bytes. Five primary repeats per cell; 256 teacher-forced cached forwards per repeat. Decode throughput uses batch × forwards / decode seconds. |
| Instrumented diagnostics | `records/profile-diagnostic/{arm}/b{batch}-p{prompt}.json` | Inclusive synchronized linear-attention, full-attention, cached-state-kernel, reconstruction and compression scopes in seconds; approximate update/other-work times. Scopes overlap and include instrumentation overhead; they are not an additive decomposition of primary wall time. |
| Readiness and admission costs | `records/startup/{model}.json`, `records/grader-cost/{workload}/`, `records/pilots/`, `records/pilotwork/`, `records/pilotprofile/`, `records/pilotreplay/`, admission in `state.json` | Startup parity/tolerances and maximum errors; canonical-reference whole-request timing seconds and readiness; measured pilots and forecast assumptions. These are mechanics/cost evidence, not held-out model accuracy. |
| Regenerable views | `exports/decision.md`, `report.json`, `report.md`, `quality.csv`, `paired.csv`, `allocations.csv`, `calibration-candidates.csv`, `profile.csv`, `error-summary.csv`, `measured-costs.csv`, `grader-cost.csv`, `startup.csv`, SVG files | Decision view distinguishes preparation/main completion, original/current recommendation, safety/reserve-inclusive tier requirements and current remaining budget. Other views summarize raw evidence; CSVs do not contain every field. Regenerate with the report command in the [runbook](experiment-runbook.md). |

Accuracy reports distinguish correct / planned and correct / graded. Missing
planned generations/grades remain visible. Throughput is sum of generated tokens
/ sum of physical batch generation seconds, counting each batch once. Paired,
cross-model and four-way degradation comparisons retain planned-common,
observed-paired and missing membership/counts. Intervals use 2,000 item bootstrap
resamples with seed 0 over observed pairs at one generation sampling seed; they
do not measure variance across experiment seeds.

Actual storage components include int8 containers, FP32 scales/smoothing,
compensators/update buffers, native convolution/full-attention KV and weights.
Component bytes are end-of-work snapshots, with allocator peaks recorded
separately, not per-token memory traces. Logical low-bit packed bytes are
hypothetical; no packed-kernel acceleration is established.

Not collected: GPU power/energy/utilization time series, per-token latency
percentiles or true serving TTFT, task token logits/perplexity/KL, complete
per-test failure traces, or multi-seed experiment variance. Formal checkpoints,
benchmark data, H100 execution and container isolation were not exercised by
local CPU validation. Random-model smoke records are synthetic mechanics, not
benchmark results.

Back up **both the complete configured `run_dir` and the separate configured
`inputs` file**, plus matching source revision, model checkpoints/tokenizers,
resolved identities and evaluator environment. Saving only the run directory
loses gold/reference data needed for regrading. Preserve committed records and
saved execution identities unchanged. Existing production runs need their exact
matching clean checkout for execution resume; reports can use separately labeled
report code. See the [archive policy](../archive/README.md) for historical workflows.

The approved candidate grid is b={4,6,8} × p={8,16,32,64}. The new frozen protocol saves `theory_grid={model:9B, books:2, prefill:32, steps:2048, pilot_steps:256}`. Historical reports use saved protocol membership and do not inherit new obligations. Scientific changes reject execution resume.

`records/theory-grid/9B/book-{0,1}/{bits}-{window}/layer-{id}.json` and `summary.json` cover every actual linear layer and all12 pairs. Distinct relative `curves/theory-grid/...jsonl`/`.pt` references retain contiguous exact steps, finite energies, E0, recursion/proxy diagnostics, and lowest-two-layer/first-two-head tensors at the first two boundaries. Initial-state and source-token identities refer to the existing main-book capture; pairs and books never carry approximate state. Cleanup requires both panel summaries. The old8192-step fixed-pair namespace is unchanged.

`records/pilot-theory-grid/9B/book-0/` uses the same cell work on the existing256-step diagnostic capture without duplicate capture. Matching successful journal timings or conservative unclosed reservations determine the separate `theory_grid` cost, scaled by2×2048/256 in both tiers. Expanded calibration/pilots are already charged preparation work; numerical errors do not enter admission.

`exports/theory-grid.csv` contains calibrated score, all-step mean state-error energy, POST-BOUNDARY mean/sum/count for t=p,2p,…,floor(T/p)*p after compression (excluding t=0; count=floor(T/p)), initial error, output-relative-MSE, noise/recursion diagnostics and references. Zero-proxy ratios are null with a reason. `theory-grid-ranking.csv` gives tie-aware Spearman across12 pairs within each fixed book/layer, null with coverage/reason for partial/constant/nonfinite groups, no p-values. Absolute state energy is compared to the proxy; output-relative-MSE remains a separate diagnostic. Ranks are conditional descriptions.

`theory-grid.svg` is a compact standalone two-book heatmap, predicted/observed3×4 grids with numeric cells and a shared log color scale within each book. Cells sum layer scores or post-boundary mean energies only with complete layer membership. Missing coverage is labeled, never zero-filled or presented as a complete partial sum. Labels include source IDs, coverage, synthetic status and E0/steady-proxy limitations. Summed layer energy is not end-to-end model error; the raw per-layer CSV is authoritative.
