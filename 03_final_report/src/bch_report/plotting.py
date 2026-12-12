"""Publication-Quality Figures for CSCI5540 Final Report (Experiments 1, 2, 3, 4).

Matches the exact visual conventions of `實驗.docx`:
  - Symmetric diverging `RdBu_r` heatmaps for state matrices S_t in R^{dk x dv}
  - Explicit colorbar scientific notation (x 10^{-2})
  - Clear labeling of Model, Layer, and Head on every panel
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def _get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 180,
            "savefig.bbox": "tight",
        }
    )
    return plt, ScalarFormatter


def _format_state_axes(ax, dk: int, dv: int, show_ylabel: bool = True) -> None:
    ticks_k = [0, dk // 4, dk // 2, (3 * dk) // 4, dk - 1]
    ticks_v = [0, dv // 4, dv // 2, (3 * dv) // 4, dv - 1]
    ax.set_xticks(ticks_v)
    ax.set_yticks(ticks_k)
    ax.set_xlabel("Value dimension $v$")
    if show_ylabel:
        ax.set_ylabel("Key channel $u$")


def plot_cross_head_states(
    matrices: Sequence[np.ndarray],
    head_indices: Sequence[int],
    *,
    model_name: str,
    arch_name: str,
    layer_idx: int,
    token_len: int,
    out_path: Path,
    vmax_percentile: float = 99.5,
) -> None:
    """Plot Experiment 1: Cross-Head State Matrix heatmaps for the same layer."""
    plt, ScalarFormatter = _get_plt()
    n = len(matrices)
    fig, axes = plt.subplots(1, n, figsize=(4.1 * n, 3.8), squeeze=False)
    axes_row = axes[0]

    for i, (mat, h_idx) in enumerate(zip(matrices, head_indices)):
        ax = axes_row[i]
        vmax = float(np.percentile(np.abs(mat), vmax_percentile))
        vmax = max(vmax, 1e-6)
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal", interpolation="nearest")
        _format_state_axes(ax, mat.shape[0], mat.shape[1], show_ylabel=(i == 0))
        ax.set_title(f"({chr(97 + i)}) {arch_name} | Layer {layer_idx}, Head {h_idx}", fontweight="bold", pad=8)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((-2, 2))
        cbar.formatter = fmt
        cbar.update_ticks()

    fig.suptitle(
        f"Cross-Head Linear Attention State Structure — {model_name} ({arch_name}, Layer {layer_idx}, L={token_len})",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def plot_cross_length_stability(
    matrices_by_len: Sequence[Tuple[int, np.ndarray]],
    stability_stats: Dict[str, Any],
    *,
    model_name: str,
    arch_name: str,
    layer_idx: int,
    head_idx: int,
    out_path: Path,
    vmax_percentile: float = 99.5,
) -> None:
    """Plot Experiment 2: Same Head across token lengths + normalized channel energy overlay."""
    plt, ScalarFormatter = _get_plt()
    n = len(matrices_by_len)
    fig = plt.figure(figsize=(3.8 * max(n, 3), 7.2))
    gs = fig.add_gridspec(2, n, height_ratios=[1.15, 0.95], hspace=0.40, wspace=0.32)

    # Top row: state heatmaps at each token length
    for i, (length, mat) in enumerate(matrices_by_len):
        ax = fig.add_subplot(gs[0, i])
        vmax = max(float(np.percentile(np.abs(mat), vmax_percentile)), 1e-6)
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal", interpolation="nearest")
        _format_state_axes(ax, mat.shape[0], mat.shape[1], show_ylabel=(i == 0))
        ax.set_title(f"Token Length L = {length}", fontweight="bold", pad=6)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((-2, 2))
        cbar.formatter = fmt
        cbar.update_ticks()

    # Bottom-left: Normalized Key-channel energy profile across lengths
    split = max(1, n // 2)
    ax_k = fig.add_subplot(gs[1, :split])
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, n))
    for (length, mat), col in zip(matrices_by_len, colors):
        e_k = (mat ** 2).mean(axis=1)
        e_k = e_k / max(e_k.sum(), 1e-12)
        ax_k.plot(e_k, label=f"L={length}", color=col, linewidth=1.3, alpha=0.88)
    ax_k.set_title("Normalized Key-Channel Energy $E_u$ Across Lengths", fontweight="bold")
    ax_k.set_xlabel("Key channel $u$")
    ax_k.set_ylabel("Normalized Energy")
    ax_k.legend(fontsize=8, ncol=2)
    ax_k.grid(alpha=0.25)

    # Bottom-right: Normalized Value-channel energy profile + correlation summary
    ax_v = fig.add_subplot(gs[1, split:])
    for (length, mat), col in zip(matrices_by_len, colors):
        e_v = (mat ** 2).mean(axis=0)
        e_v = e_v / max(e_v.sum(), 1e-12)
        ax_v.plot(e_v, label=f"L={length}", color=col, linewidth=1.3, alpha=0.88)
    ax_v.set_title("Normalized Value-Channel Energy $E_v$ Across Lengths", fontweight="bold")
    ax_v.set_xlabel("Value dimension $v$")
    ax_v.set_ylabel("Normalized Energy")
    ax_v.legend(fontsize=8, ncol=2)
    ax_v.grid(alpha=0.25)

    mean_k_cos = stability_stats.get("mean_key_cosine_vs_max_len", float("nan"))
    mean_v_cos = stability_stats.get("mean_val_cosine_vs_max_len", float("nan"))
    fig.suptitle(
        f"Cross-Length State Stability — {model_name} ({arch_name}, Layer {layer_idx}, Head {head_idx})\n"
        f"Mean Cosine Similarity vs Longest Context: Key={mean_k_cos:.4f}, Value={mean_v_cos:.4f}",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def plot_efficiency_charts(
    rows: Sequence[Dict[str, Any]],
    batch_scaling: Sequence[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot Experiment 4: Effective Bits, Compression Latency, and Triton Fused Readout Latency."""
    plt, ScalarFormatter = _get_plt()
    has_read = any("fused_read_ms" in r for r in batch_scaling)
    if has_read:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.4))
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
        ax3 = None

    # Panel (a): Effective Bits per State Element
    labels = [r["label"] for r in rows]
    ebits = [r["effective_bits"] for r in rows]
    palette = ["#4C78A8" if "FP" in lbl else ("#E45756" if "BCH" in lbl else "#72B7B2") for lbl in labels]
    x = np.arange(len(labels))
    bars = ax1.bar(x, ebits, color=palette, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars, ebits):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right")
    ax1.set_ylim(0, max(ebits) * 1.14)
    ax1.set_ylabel("Effective Bits / State Element")
    ax1.set_title("(a) Memory Bandwidth Footprint", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    # Panel (b): Boundary Compression Latency vs Batch Size (quantized INT4/NF4 methods)
    quant_labels = sorted({r["label"] for r in batch_scaling if "FP" not in r["label"]})
    for m_lbl in quant_labels:
        pts = sorted([r for r in batch_scaling if r["label"] == m_lbl], key=lambda d: d["batch_size"])
        bs = [p["batch_size"] for p in pts]
        ms = [p["boundary_quant_ms"] for p in pts]
        ax2.plot(bs, ms, marker="o", linewidth=2.0, label=m_lbl)
    ax2.set_xlabel("Batch Size $B$")
    ax2.set_ylabel("Boundary Compression Latency (ms)")
    ax2.set_title("(b) Boundary Compression Speed (Triton Pack)", fontweight="bold")
    ax2.legend(fontsize=8.0)
    ax2.grid(alpha=0.25)

    # Panel (c): Triton Fused State Readout Latency vs Batch Size (compared to FP32 & FP16)
    if ax3 is not None:
        read_labels = ["FP32 Baseline", "FP16 Baseline", "BCH-Alt (INT4)", "BCH-Alt (NF4)", "Naive (INT4)"]
        for m_lbl in read_labels:
            pts = sorted([r for r in batch_scaling if r["label"] == m_lbl], key=lambda d: d["batch_size"])
            if not pts:
                continue
            bs = [p["batch_size"] for p in pts]
            ms = [p["fused_read_ms"] for p in pts]
            ls = "--" if "FP" in m_lbl else "-"
            ax3.plot(bs, ms, marker="s" if "FP" in m_lbl else "o", linestyle=ls, linewidth=2.0, label=m_lbl)
        ax3.set_xlabel("Batch Size $B$")
        ax3.set_ylabel("State Readout Latency (ms, Lower is Better)")
        ax3.set_title("(c) Triton Fused 4-bit Readout vs FP32/FP16", fontweight="bold")
        ax3.legend(fontsize=8.0)
        ax3.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def plot_wikitext_comparison(
    rows: Sequence[Dict[str, Any]],
    model_name: str,
    out_path: Path,
) -> None:
    """Plot Experiment 3A: Output MSE & Perplexity comparison across methods."""
    plt, ScalarFormatter = _get_plt()
    quant_rows = [r for r in rows if str(r.get("method", "")).lower() != "full_precision"]
    fp_row = next((r for r in rows if str(r.get("method", "")).lower() == "full_precision"), None)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))

    labels = [r["label"] for r in quant_rows]
    omse = [max(float(r.get("output_mse", 1e-16)), 1e-16) for r in quant_rows]
    ppls = [float(r.get("perplexity", 0.0)) for r in quant_rows]
    colors = ["#E45756" if "BCH" in l else ("#F58518" if "Leap" in l else ("#54A24B" if "DAMP" in l else "#7F7F7F")) for l in labels]
    x = np.arange(len(labels))

    ax1.bar(x, omse, color=colors, edgecolor="black", linewidth=0.6)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=32, ha="right")
    ax1.set_ylabel("Linear-Attn Output MSE (log scale)")
    ax1.set_title("(a) Linear Attention Block Output MSE", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    ax2.bar(x, ppls, color=colors, edgecolor="black", linewidth=0.6)
    valid_ppls = [p for p in ppls if p > 0]
    if valid_ppls and max(valid_ppls) > 3.0 * float(np.median(valid_ppls)):
        ax2.set_yscale("log")
        ax2.set_ylabel("WikiText-2 Perplexity (log scale)")
    else:
        ax2.set_ylabel("WikiText-2 Perplexity (Lower is Better)")
    if fp_row is not None and fp_row.get("perplexity"):
        ax2.axhline(float(fp_row["perplexity"]), color="#222222", linestyle="--", linewidth=1.4, label=f"FP16 Ceiling ({fp_row['perplexity']:.2f})")
        ax2.legend(fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=32, ha="right")
    ax2.set_title("(b) WikiText-2 Perplexity", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Recurrent-State Quantization Fidelity — {model_name} (W=16, G=32)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
