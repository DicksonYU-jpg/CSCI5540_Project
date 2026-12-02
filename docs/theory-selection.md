# Candidate grid, theoretical selection and validation

## Status and recommendation

The implemented grid remains **b={4,6,8}, p={8,16,32}**. Extending windows to **{8,16,32,64}** is a recommendation requiring a scientific decision before calibration, not an implemented protocol change. It increases candidates per layer from 9 to 12; the 33.3% candidate-count increase is **not** a runtime estimate.

Recommendation: add p64 to the calibration/search space, retain U=(6,16), rank6, the existing separate precision/buffer caps and quality arms. J/W/E must use the same applicable expanded window set; P still fixes p16. Do not make every candidate a new benchmark-generation arm. Under that design the main generation counts remain Full3,834/Half1,917, while calibration and any additional replay costs must be remeasured.

Historical [tiny-benchmark aggregate](../archive/legacy/benchmark_artifacts/qwen35_leapquant_tinybench/main.tex) motivates testing p64, not declaring it best: the 8-bit p16/p32/p64 results change differently across the two tasks. Those archived aggregates alone do not establish paired statistical significance or transfer to the current post-trained-model protocol. No historical GPU measurement was rerun for this note.

In the current resource model, a layer's FP32 update-buffer capacity is

$$C_\ell(p)=4H_\ell(1+d_{k,\ell}+d_{v,\ell})p.$$

Thus p64 charges four times p16's update buffer, not four times total GPU memory. Logical precision and update buffers have **separate** caps; lowering b does not buy permission to exceed the buffer cap. With identical layer geometry and p>=8, at most floor(L/7) layers can use p64 under a p16-average buffer cap: at most 3 of 24 or 2 of 18. This is a feasibility ceiling, not a recommended allocation. Actual int8 storage/metadata/temporaries/KV and GPU peaks remain separate measurements.

## What the current program actually optimizes

Inspect [theory.py](../leapquant/theory.py), [budget.py](../leapquant/budget.py), and the active [calibration/allocator bridge](../leapquant/study/replay.py). For layer l and channel c=(head,key), calibration estimates:

- rho_hat_lc = exp(mean(log alpha_lc)) on exact frozen-input trajectories;
- sigma_hat_lc^2(b): mean squared reconstruction error of the **actual** b-bit compressor on a shared set of exact boundary states, summed over value channels; this is an error second moment, not automatically a centered variance;
- G_hat_lc(p): measured window signal after subtracting the full homogeneous GDN transition, including decay and delta erasure.

The score is

$$\widehat J_\ell(b,p)=\sum_c\frac{\widehat\sigma^2_{\ell c}(b)}{1-\widehat\rho_{\ell c}^{\,2p}}.$$

A candidate needs contracting estimated gates and the **layer aggregate** screen

$$\sum_c\widehat G_{\ell c}(p)\geq10\sum_c\widehat\sigma^2_{\ell c}(b).$$

The program minimizes sum_l J_hat_l(b_l,p_l), choosing one pair per layer, subject to

$$\sum_\ell C_\ell(p_\ell)\leq\sum_\ell C_\ell(16),\qquad
\sum_\ell N_\ell b_\ell\leq6\sum_\ell N_\ell,\quad N_\ell=H_\ell d_{k,\ell}d_{v,\ell}.$$

This is the exact discrete optimizer **for the supplied candidate table and additive proxy**, not for benchmark accuracy or latency. J uses joint theoretical selection; P/W restrict one axis; E is a separate empirical-output-MSE selector. U remains the mandatory fixed control even if its diagnostic SNR screen fails. Scores, measurements, feasibility and selected pairs are already retained in calibration JSON and `exports/calibration-candidates.csv`/`allocations.csv`. There is no need to invent a fitted 2^(-2b) noise law.

The score's units are absolute state-error energy. Do not compare its numeric magnitude directly to relative output MSE or accuracy. Keeping measured noise/gates fixed, its denominator favors longer windows; that algebra alone is not evidence that longer windows improve end-to-end quality.

## Why this is not yet a certified bound

In repository [key,value] state orientation, the frozen-input homogeneous transition includes

$$A_t=\alpha_t(I-\beta_t k_tk_t^\top),$$

not only alpha_t. The underlying gated delta recurrence is given in Gated Delta Networks, arXiv:2412.06464v3 (2025-03-06), Section3.1 Eq10; inspected at `https://arxiv.org/html/2412.06464v3` on2026-12-02. The paper uses the transposed state orientation. This primary source establishes the transition structure, **not this project's quantization proxy**.

An illustrative scalar boundary model e_n=a e_(n-1)+eta_n with a=rho^p, fixed e0, and independent zero-mean innovations of second moment sigma^2 gives

$$\mathbb E[e_n^2]=a^{2n}e_0^2+\sigma^2\frac{1-a^{2n}}{1-a^2}.$$

Only its steady-state limit is sigma^2/(1-rho^(2p)). Nonzero initial error must not disappear from finite-horizon comparisons. General deterministic compression may be biased and temporally correlated; geometric mean gates do not certify uniform contraction on future data; GDN mixes channels; free-running quantized layers also change downstream inputs. The active implementation explicitly records these limitations. The supplied original proof itself was not re-reviewed in this lifecycle change.

**Exhaustive mathematical illustration, not model results:** rho=.99, p=16, n=8, e0=.3 and independent eta=+/-0.1 with equal probability. Enumerating all256 paths gives MSE0.04045449299368149, exactly matching the finite formula at displayed precision. The steady proxy is0.036361036345632036, already below finite MSE because of the initial term. Keeping the same zero-mean marginal innovations but using one common sign across all windows gives MSE0.2442653775079288. Independence matters; zero mean alone is insufficient. These numbers were calculated, not sampled benchmark outcomes.

## Proposed evidence panel (not implemented or run)

1. **Implementation identity:** on identical frozen inputs, verify the full error recursion E_t=A_t E_(t-1)+eta_t+r_t, initial error, boundary placement and readout. Report numerical residual r_t. The existing replay already saves these diagnostics.
2. **Conditional bound vs surrogate:** plot the actual state-error norm against the observed-innovation ex-post envelope separately from the calibrated score. The envelope includes measured roundoff and innovations; agreement is a consistency check, not advance prediction. An expected-energy expression is not a per-trajectory guarantee.
3. **Held-out predictive check:** after freezing calibration/selection, replay all12 proposed pairs on a small prespecified held-out panel, e.g. the first two already reserved 9B PG19 test-book prefixes with2048updates each. Match initial states, phase (post-boundary vs all-step average), units and horizon. Show predicted/measured state-energy heatmaps, rank association, ratios and disagreements. Do not tune the score/SNR threshold using this held-out panel. The current error panel is only a subset of pairs, so this complete12-pair test requires additional implementation, inventory and measured cost accounting.
4. **Assumptions and decision utility:** examine innovation means, lag correlations and propagated-error cross terms; retained selected-head evidence is diagnostic, not all-head certification. Report variability by independent book, not by treating correlated time steps as independent samples. Finally compare frozen J/U/E on paired held-out task quality and resource budgets. State-error agreement does not itself establish task-accuracy gains.

Appropriate conclusion: numerical consistency under stated assumptions, predictive ranking/support or failure on held-out data, and measured allocation utility. Finite experiments do not prove a universal theorem. Preserve counterexamples and failed assumptions rather than presenting only favorable configurations.
