#!/usr/bin/env python3
"""Experiment 2: Same-Head Cross-Length State Pattern Stability (GDN & KDA).

Tracks the SAME attention head (fixed Model, Layer, Head) across increasing
token lengths (e.g. L = 128, 256, 512, 1024, 2048) to verify that structured
row/column outlier patterns remain stable over decoding context length. This
directly supports fixed offline per-head calibration of (W_k, W_v).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr
from tabulate import tabulate
import torch

from bch_report.datasets import load_wikitext_chunks
from bch_report.model_adapter import LinearAttentionAdapter, load_model_and_tokenizer
from bch_report.plotting import plot_cross_length_stability
from bch_report.reporting import save_json


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def compute_stability_metrics(matrices_by_len: List[Tuple[int, np.ndarray]], top_k: int = 16) -> Dict[str, Any]:
    ref_len, ref_mat = matrices_by_len[-1]
    ref_ek = (ref_mat ** 2).mean(axis=1)
    ref_ev = (ref_mat ** 2).mean(axis=0)
    ref_top_k = set(np.argsort(ref_ek)[-top_k:].tolist())
    ref_top_v = set(np.argsort(ref_ev)[-top_k:].tolist())

    per_len = []
    for length, mat in matrices_by_len:
        ek = (mat ** 2).mean(axis=1)
        ev = (mat ** 2).mean(axis=0)
        k_cos = _cosine(ek, ref_ek)
        v_cos = _cosine(ev, ref_ev)
        k_spear = float(spearmanr(ek, ref_ek).statistic)
        v_spear = float(spearmanr(ev, ref_ev).statistic)
        tk = set(np.argsort(ek)[-top_k:].tolist())
        tv = set(np.argsort(ev)[-top_k:].tolist())
        k_jacc = len(tk & ref_top_k) / max(len(tk | ref_top_k), 1)
        v_jacc = len(tv & ref_top_v) / max(len(tv | ref_top_v), 1)
        per_len.append(
            {
                "length": int(length),
                "frob_norm": float(np.linalg.norm(mat)),
                "key_energy_cosine": k_cos,
                "val_energy_cosine": v_cos,
                "key_energy_spearman": k_spear,
                "val_energy_spearman": v_spear,
                f"top{top_k}_key_jaccard": k_jacc,
                f"top{top_k}_val_jaccard": v_jacc,
            }
        )

    non_ref = per_len[:-1] if len(per_len) > 1 else per_len
    return {
        "reference_length": int(ref_len),
        "per_length": per_len,
        "mean_key_cosine_vs_max_len": float(np.mean([r["key_energy_cosine"] for r in non_ref])),
        "mean_val_cosine_vs_max_len": float(np.mean([r["val_energy_cosine"] for r in non_ref])),
        "mean_key_spearman_vs_max_len": float(np.mean([r["key_energy_spearman"] for r in non_ref])),
        "mean_val_spearman_vs_max_len": float(np.mean([r["val_energy_spearman"] for r in non_ref])),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--model-label", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--head", type=int, default=0)
    p.add_argument("--lengths", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    p.add_argument("--dataset", default="Salesforce/wikitext")
    p.add_argument("--split", default="test")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_label = args.model_label or Path(args.model).name
    lengths = sorted(set(args.lengths))
    max_len = lengths[-1]

    model, tokenizer = load_model_and_tokenizer(args.model, dtype=args.dtype)
    device = next(model.parameters()).device

    chunks = load_wikitext_chunks(tokenizer, dataset_name=args.dataset, split=args.split, num_chunks=1, seq_len=max_len)
    input_ids = chunks[0].unsqueeze(0).to(device)

    probe_adapter = LinearAttentionAdapter(model)
    lin_indices = [info.layer_idx for info in probe_adapter.layer_infos]
    target_layer = args.layer if args.layer is not None else lin_indices[len(lin_indices) // 2]

    with LinearAttentionAdapter(
        model,
        window_size=0,
        snapshot_steps=lengths,
        snapshot_layers=[target_layer],
    ) as adapter:
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
        snaps = adapter.snapshots[target_layer]
        arch_name = adapter.arch.upper()

    matrices_by_len = [(L, snaps[L][0, args.head].numpy()) for L in lengths]
    stats = compute_stability_metrics(matrices_by_len)

    fig_path = out_dir / f"exp2_cross_length_{model_label}_L{target_layer}_H{args.head}.png"
    plot_cross_length_stability(
        matrices_by_len,
        stats,
        model_name=model_label,
        arch_name=arch_name,
        layer_idx=target_layer,
        head_idx=args.head,
        out_path=fig_path,
    )

    payload = {
        "experiment": "exp2_cross_length_stability",
        "model": args.model,
        "model_label": model_label,
        "arch": arch_name,
        "layer_idx": target_layer,
        "head_idx": args.head,
        "lengths": lengths,
        "figure": str(fig_path),
        "stability": stats,
    }
    save_json(out_dir / f"exp2_cross_length_{model_label}_L{target_layer}_H{args.head}.json", payload)

    rows = [
        [
            r["length"],
            f"{r['frob_norm']:.3f}",
            f"{r['key_energy_cosine']:.4f}",
            f"{r['val_energy_cosine']:.4f}",
            f"{r['key_energy_spearman']:.4f}",
            f"{r['val_energy_spearman']:.4f}",
            f"{r['top16_key_jaccard']:.3f}",
        ]
        for r in stats["per_length"]
    ]
    print(f"\n=== Exp 2: Cross-Length Stability ({model_label} | {arch_name} | Layer {target_layer}, Head {args.head}) ===")
    print(tabulate(rows, headers=["Length", "||S||_F", "Key Cos", "Val Cos", "Key Spearman", "Val Spearman", "Top-16 Key Jaccard"], tablefmt="github"))
    print(f"Saved figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
