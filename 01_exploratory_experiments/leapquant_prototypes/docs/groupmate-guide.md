# Operator guide: prepare, inspect, then choose

Use a clean checkout of the agreed revision. `csci5540-study --help` must list `prepare`; older revisions automatically admitted a tier and are not this workflow. Finalize the scientific matrix **before calibration**. The approved implemented grid is b={4,6,8}, p={8,16,32,64} (12 pairs). Both tiers keep the complete new numerical replay panel, with unchanged quality counts. See [theory and grid discussion](theory-selection.md).

## Before either step

Follow the [runbook](experiment-runbook.md) for the GPU-compatible environment, local post-trained 9B and 0.8B checkpoints/tokenizers and resolved revisions, and an independently reviewed, approved existing evaluator image. The runner does not provision checkpoints, CUDA or containers. CPU tests do not validate the production GPU or sandbox.

Copy `leapquant/study/example.toml` to `study.toml`. Set absolute checkpoint/input/run paths, actual allocated active-work hours and a timezone-aware deadline; the example budget is not an allocation. Public dataset preparation requires explicit permission and `prepare=true` if the inputs file is absent. This config field permits **data acquisition**; the CLI `prepare` command is the entire first stage. Use one writer. Do not overwrite an existing run or upgrade its source revision in place.

## Step 1 — prepare and stop

From the checkout:

```bash
.venv/bin/csci5540-study plan --config /absolute/path/study.toml
.venv/bin/csci5540-study prepare --config /absolute/path/study.toml
```

This runs prerequisite/input checks, reference-grader timing, development canaries, calibration, memory checks and timing/replay pilots. It does **not** start main benchmark generation or the full diagnostics/profile panels. On readiness it unloads the model and stops at `awaiting-decision`, with `tier=null`, `freeze=false`, `complete=false`. Exit 0 means preparation succeeded, **not** that the experiment is complete. An untiered `run` before approval stops at the same gate; repeated pending commands do not reload models or repeat completed pilots.

Read `run_dir/exports/decision.md` and the admission components/assumptions in `exports/report.json`. Check actual spending, remaining hours/deadline, both forecasts including the safety factor and reserve, and prerequisites. The recommendation uses costs, not held-out model correctness.

| Choice | Main quality generations | Decision |
|---|---:|---|
| Full | 3,834 | Choose if its conservative forecast fits and the allocated time is acceptable. |
| Half | 1,917 | Choose for a smaller quality panel; allowed even when Full is recommended. |
| Neither fits | No main work | Stop and arrange more time or discuss a revised study. Do not force-run. |

Counts exclude preparation/pilots. Half retains both models, prescribed arms and full diagnostic/profile panels: it is not half the total runtime. Forecasts remain uncertain. Waiting consumes wall time to the deadline but is not charged as active work.

## Step 2 — explicitly choose and run

Run **one**, not both:

```bash
.venv/bin/csci5540-study run --config /absolute/path/study.toml --tier full
# OR
.venv/bin/csci5540-study run --config /absolute/path/study.toml --tier half
```

Approval is accepted only after completed preparation. Current remaining time and prerequisites are checked again. A nonfitting choice is rejected, never silently replaced. The explicit choice, task membership and settings commit together before main work. Do not change tier, grid, SNR, rank, inputs, batch, sampling or source after freeze; changing the study requires a separate agreed run. A recommendation alone never starts main work.

## Interruptions and completion

```bash
.venv/bin/csci5540-study status --config /absolute/path/study.toml
.venv/bin/csci5540-study report --config /absolute/path/study.toml
.venv/bin/csci5540-study run --config /absolute/path/study.toml
```

After approval, the last command resumes the frozen tier and preserves completed records. `prepare` refuses to restart a frozen study. Resolve infrastructure/source/input errors; do not delete ownership markers or edit saved state to bypass them. A saved budget-aborted batch remains incomplete and is not silently regenerated. If more time is genuinely allocated, increase cumulative `available_hours` and/or `deadline`, then add `--extend-budget` to `prepare` while pending, or to `run` for approval/resume; spending is not reset. Do not lower safety/reserve to force admission.

Exit 2 means a prerequisite/invalid decision/runtime error; 3 means neither tier fits; 4 means budget stop/incomplete execution. Check the message, not just the exit code. Accept completion only when report/status shows `complete=true` with no missing required records; inspect quality denominators, failures and truncations before interpreting results. An honest partial run must be reported as partial.

Back up **both** the complete `run_dir` and the configured `inputs` JSON, plus matching source/checkpoints/evaluator identity. Exports alone are insufficient; see [saved metrics](metrics.md). Historical auto-admitted runs remain readable, but execution must use their original matching checkout, not fabricated manual approval.

Inspect `exports/theory-grid.csv`, `theory-grid-ranking.csv` and `theory-grid.svg` after approved main execution. The panel reuses captures from the first two reserved9B PG19 TEST books and replays all12 pairs over2048 updates after32-token prefill, on every actual linear layer. It measures frozen-input state error, not12 new quality arms. The heatmap sums layer proxy/POST-BOUNDARY mean energy only when every layer is present; missing cells stay missing. Per-layer CSV and raw curves are authoritative. Proxy magnitude is an absolute state-energy surrogate, not an accuracy guarantee. E0, bias/correlation and transient effects remain diagnostic limitations.

Preparation charges expanded calibration and measures256-step pilots for every pair/layer using the existing diagnostic capture. The separate `theory_grid` forecast is the same in Full/Half; missing measured cells block recommendation. Policies commit before timing pilots. Full held-out replay requires the subsequent explicit tier choice; a recommendation alone never starts it. Historical reports use their saved scientific protocol.
