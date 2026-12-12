#!/usr/bin/env python3
"""Experiment 1: Cross-Head Recurrent State Matrix Activation Analysis (GDN & KDA).

Extracts recurrent state matrices S_t in R^{dk x dv} across multiple attention
heads within the same linear-attention layer to verify structured outliers and
cross-head heterogeneity (supporting per-head BCH-Alt calibration).

Outputs:
  - Publication-quality RdBu_r heatmaps (PNG + PDF) labeled with Model, Layer, Head
  - Cross-head heterogeneity statistics JSON & terminal summary table
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import kurtosis
from tabulate import tabulate
import torch

from bch_report.datasets import load_wikitext_chunks
from bch_report.model_adapter import LinearAttentionAdapter, load_model_and_tokenizer
from bch_report.plotting import plot_cross_head_states
from bch_report.reporting import save_json


def _gini(x: np.ndarray) -> float:
    v = np.sort(np.abs(x).ravel())
    if v.sum() <= 0:
        return 0.0
    n = v.size
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * v) / (n * np.sum(v))) - (n + 1) / n)


def compute_cross_head_metrics(state_h_dk_dv: np.ndarray, head_indices: List[int]) -> Dict[str, Any]:
    """Compute per-head outlier statistics and pairwise cross-head similarity."""
    per_head = []
    key_profiles = []
    val_profiles = []
    top10_key_sets = []

    for h in head_indices:
        mat = state_h_dk_dv[h]
        e_k = (mat ** 2).mean(axis=1)
        e_v = (mat ** 2).mean(axis=0)
        key_profiles.append(e_k / max(np.linalg.norm(e_k), 1e-12))
        val_profiles.append(e_v / max(np.linalg.norm(e_v), 1e-12))
        top10_key_sets.append(set(np.argsort(e_k)[-10:].tolist()))

        abs_m = np.abs(mat)
        per_head.append(
            {
                "head": int(h),
                "max_abs": float(abs_m.max()),
                "mean_abs": float(abs_m.mean()),
                "max_over_mean": float(abs_m.max() / max(abs_m.mean(), 1e-12)),
                "kurtosis": float(kurtosis(mat.ravel(), fisher=True)),
                "key_energy_gini": _gini(e_k),
                "val_energy_gini": _gini(e_v),
                "top5_key_channels": [int(i) for i in np.argsort(e_k)[-5:][::-1]],
                "top5_val_channels": [int(i) for i in np.argsort(e_v)[-5:][::-1]],
            }
        )

    # Pairwise cosine similarity and top-10 Jaccard overlap across distinct heads
    pair_key_cos, pair_val_cos, pair_jaccard = [], [], []
    for i in range(len(head_indices)):
        for j in range(i + 1, len(head_indices)):
            pair_key_cos.append(float(np.dot(key_profiles[i], key_profiles[j])))
            pair_val_cos.append(float(np.dot(val_profiles[i], val_profiles[j])))
            inter = len(top10_key_sets[i] & top10_key_sets[j])
            union = len(top10_key_sets[i] | top10_key_sets[j])
            pair_jaccard.append(inter / max(union, 1))

    return {
        "per_head": per_head,
        "mean_pairwise_key_energy_cosine": float(np.mean(pair_key_cos)) if pair_key_cos else 1.0,
        "mean_pairwise_val_energy_cosine": float(np.mean(pair_val_cos)) if pair_val_cos else 1.0,
        "mean_pairwise_top10_key_jaccard": float(np.mean(pair_jaccard)) if pair_jaccard else 1.0,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--model-label", default=None, help="Short display label for figure titles")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--layer", type=int, default=None, help="Linear-attention layer index (default: middle linear layer)")
    p.add_argument("--heads", type=int, nargs="+", default=[0, 1, 4, 8], help="Head indices to compare")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--dataset", default="Salesforce/wikitext")
    p.add_argument("--split", default="test")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_label = args.model_label or Path(args.model).name

    model, tokenizer = load_model_and_tokenizer(args.model, dtype=args.dtype)
    device = next(model.parameters()).device

    chunks = load_wikitext_chunks(tokenizer, dataset_name=args.dataset, split=args.split, num_chunks=1, seq_len=args.seq_len)
    input_ids = chunks[0].unsqueeze(0).to(device)

    # Pick middle linear layer if unspecified
    probe_adapter = LinearAttentionAdapter(model)
    lin_indices = [info.layer_idx for info in probe_adapter.layer_infos]
    target_layer = args.layer if args.layer is not None else lin_indices[len(lin_indices) // 2]
    if target_layer not in lin_indices:
        raise ValueError(f"Layer {target_layer} is not a linear-attention layer. Available: {lin_indices}")

    with LinearAttentionAdapter(
        model,
        window_size=0,
        snapshot_steps=[args.seq_len],
        snapshot_layers=[target_layer],
    ) as adapter:
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
        state = adapter.snapshots[target_layer][args.seq_len][0].numpy()  # [H, dk, dv]
        arch_name = adapter.arch.upper()

    valid_heads = [h for h in args.heads if 0 <= h < state.shape[0]]
    matrices = [state[h] for h in valid_heads]
    metrics = compute_cross_head_metrics(state, valid_heads)

    fig_path = out_dir / f"exp1_cross_head_{model_label}_L{target_layer}.png"
    plot_cross_head_states(
        matrices,
        valid_heads,
        model_name=model_label,
        arch_name=arch_name,
        layer_idx=target_layer,
        token_len=args.seq_len,
        out_path=fig_path,
    )

    payload = {
        "experiment": "exp1_cross_head_activation",
        "model": args.model,
        "model_label": model_label,
        "arch": arch_name,
        "layer_idx": target_layer,
        "heads": valid_heads,
        "seq_len": args.seq_len,
        "figure": str(fig_path),
        "metrics": metrics,
    }
    save_json(out_dir / f"exp1_cross_head_{model_label}_L{target_layer}.json", payload)

    rows = [
        [
            f"Head {r['head']}",
            f"{r['max_abs']:.4f}",
            f"{r['max_over_mean']:.1f}x",
            f"{r['kurtosis']:.1f}",
            f"{r['key_energy_gini']:.3f}",
            f"{r['val_energy_gini']:.3f}",
            str(r["top5_key_channels"]),
        ]
        for r in metrics["per_head"]
    ]
    print(f"\n=== Exp 1: Cross-Head State Heterogeneity ({model_label} | {arch_name} | Layer {target_layer}) ===")
    print(tabulate(rows, headers=["Head", "Max|S|", "Max/Mean", "Kurtosis", "Key Gini", "Val Gini", "Top-5 Key Channels"], tablefmt="github"))
    print(
        f"\nCross-Head Pairwise Similarity -> Key Energy CosSim: {metrics['mean_pairwise_key_energy_cosine']:.4f} | "
        f"Val Energy CosSim: {metrics['mean_pairwise_val_energy_cosine']:.4f} | "
        f"Top-10 Key Outlier Jaccard: {metrics['mean_pairwise_top10_key_jaccard']:.4f}"
    )
    print(f"Saved figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
