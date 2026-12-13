#!/usr/bin/env python3
"""Experiment 3A: WikiText-2 Numerical Fidelity (State MSE, Output MSE, Perplexity).

Evaluates all recurrent-state quantization algorithms under window_size=16,
group_size=32 on WikiText-2 (`Salesforce/wikitext` or `mindchain/wikitext2`):
  1. Full Precision (FP16 ceiling)
  2. Naive Quantization (Group-32 AbsMax INT8 & INT4)
  3. DAMP (Decay-Aware Mixed Precision INT8 & INT4)
  4. LeapQuant (Compensators + Residual Smoothing + Group-32 INT8 & INT4)
  5. BCH-Alt / Ours (Bilateral Scaled 2D Hadamard INT8, INT4 & NF4)
  6. Optional BCH-v2 (1D Key-Axis Hadamard ablation)

Prints a rich terminal comparison table with relative improvement multipliers,
and exports JSON, CSV, LaTeX (.tex), and comparison PNG/PDF figures.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from bch_report.calibration import build_layer_transforms_from_artifact
from bch_report.datasets import load_wikitext_chunks
from bch_report.hadamard import BilateralHadamardTransform
from bch_report.model_adapter import LinearAttentionAdapter, load_model_and_tokenizer
from bch_report.plotting import plot_wikitext_comparison
from bch_report.quantizers import BaseStateQuantizer, build_quantizer
from bch_report.reporting import (
    export_latex_table,
    print_performance_table,
    save_csv,
    save_json,
)


DEFAULT_MATRIX: List[Tuple[str, str, str]] = [
    ("Full Precision (FP16)", "full_precision", "fp16"),
    ("Naive AbsMax (INT8)", "naive", "int8"),
    ("DAMP (INT8)", "damp", "int8"),
    ("LeapQuant (INT8)", "leapquant", "int8"),
    ("BCH-Alt / Ours (INT8)", "bch_alt", "int8"),
    ("Naive AbsMax (INT4)", "naive", "int4"),
    ("DAMP (INT4)", "damp", "int4"),
    ("LeapQuant (INT4)", "leapquant", "int4"),
    ("BCH-Alt / Ours (INT4)", "bch_alt", "int4"),
    ("BCH-Alt / Ours (NF4)", "bch_alt", "nf4"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--model-label", default=None)
    p.add_argument("--calibration", required=True, help="Calibration .pt artifact from calibrate.py")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dataset", default="Salesforce/wikitext")
    p.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    p.add_argument("--split", default="test")
    p.add_argument("--num-chunks", type=int, default=20, help="Number of WikiText-2 evaluation chunks (e.g., 10-100)")
    p.add_argument("--seq-len", type=int, default=2048, help="Tokens per evaluation chunk (default 2048)")
    p.add_argument("--window-size", type=int, default=16)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--damp-fp16-ratio", type=float, default=0.20)
    p.add_argument("--hybrid-rank", type=int, default=2, help="Low-rank FP16 compensator rank for BCH-Hybrid (default 2)")
    p.add_argument("--include-hybrid", action="store_true", help="Also evaluate BCH-Hybrid (NF4/NVFP4) + LeapQuant (NVFP4) + BCH-Alt (NVFP4/INT6)")
    p.add_argument("--include-bch-v2", action="store_true", help="Also run 1D BCH-v2 INT4 ablation")
    p.add_argument(
        "--include-ablations",
        action="store_true",
        help="Also run Hadamard-Only, BCH-NoTemporal, and BCH-v2 1D INT4 ablations",
    )
    p.add_argument("--only-int4", action="store_true", help="Evaluate FP16 + INT4/NF4 methods only (faster)")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    return p.parse_args()


def _build_sensitivity_weights(artifact: Optional[Dict[str, Any]]) -> Dict[int, torch.Tensor]:
    if not artifact or "layers" not in artifact:
        return {}
    weights: Dict[int, torch.Tensor] = {}
    for k, entry in artifact["layers"].items():
        if "Q" in entry and "gamma" in entry and "M" in entry:
            q = entry["Q"].float()
            gamma = entry["gamma"].float()
            m = entry["M"].float()
            weights[int(k)] = (q * gamma).unsqueeze(-1) * m.unsqueeze(-2)
    return weights


def _make_layer_quantizers(
    adapter_layers,
    method: str,
    precision: str,
    group_size: int,
    artifact: Optional[Dict[str, Any]],
    device: torch.device,
    damp_fp16_ratio: float,
    hybrid_rank: int = 2,
) -> Dict[int, BaseStateQuantizer]:
    transforms: Dict[int, BilateralHadamardTransform] = {}
    if artifact and method in ("bch_alt", "bch", "ours", "bch_v2", "bch_v3", "bch_hybrid", "hadamard_only", "bch_no_temporal"):
        transforms = build_layer_transforms_from_artifact(artifact, device=device, mode=method)

    out: Dict[int, BaseStateQuantizer] = {}
    for info in adapter_layers:
        idx = info.layer_idx
        t = None
        damp_idx = None
        if method in ("bch_alt", "bch", "ours", "bch_v3", "bch_hybrid", "hadamard_only", "bch_no_temporal"):
            t = transforms.get(idx) or BilateralHadamardTransform.identity(
                info.num_heads, info.dk, info.dv, layer_idx=idx, device=device
            )
        elif method == "bch_v2":
            t = transforms.get(idx) or BilateralHadamardTransform.identity(
                info.num_heads, info.dk, info.dv, layer_idx=idx, rotate_v=False, device=device
            )
        elif method == "damp" and artifact is not None and str(idx) in artifact["layers"]:
            rank_key = "damp_rank_int8" if precision == "int8" else "damp_rank_int4"
            damp_idx = artifact["layers"][str(idx)][rank_key]

        out[idx] = build_quantizer(
            method=method,
            precision=precision,
            group_size=group_size,
            transform=t,
            damp_protected_indices=damp_idx,
            damp_fp16_ratio=damp_fp16_ratio,
            hybrid_rank=hybrid_rank,
        )
    return out


@torch.no_grad()
def evaluate_method(
    model,
    chunks: List[torch.Tensor],
    *,
    label: str,
    method: str,
    precision: str,
    window_size: int,
    group_size: int,
    artifact: Optional[Dict[str, Any]],
    damp_fp16_ratio: float,
    hybrid_rank: int = 2,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    probe = LinearAttentionAdapter(model)
    quantizers = _make_layer_quantizers(
        probe.layer_infos, method, precision, group_size, artifact, device, damp_fp16_ratio, hybrid_rank=hybrid_rank
    )

    total_nll = 0.0
    total_tokens = 0
    is_full = method == "full_precision"
    sensitivity_weights = _build_sensitivity_weights(artifact)

    with LinearAttentionAdapter(
        model,
        quantizers=quantizers,
        window_size=window_size,
        collect_metrics=True,
        sensitivity_weights=sensitivity_weights,
    ) as adapter:
        for chunk in tqdm(chunks, desc=f"Eval {label}", leave=False):
            input_ids = chunk.unsqueeze(0).to(device)
            outputs = model(input_ids=input_ids, use_cache=False)
            logits = outputs.logits[:, :-1, :].float()
            targets = input_ids[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            total_nll += float(loss.item())
            total_tokens += int(targets.numel())
        agg = adapter.aggregate_metrics()

    ppl = math.exp(min(total_nll / max(total_tokens, 1), 30.0))
    return {
        "label": label,
        "method": method,
        "precision": precision,
        "window_size": window_size,
        "group_size": group_size,
        "effective_bits": 16.0 if is_full else agg.get("effective_bits", 0.0),
        "state_mse": agg.get("state_mse", 0.0),
        "state_rel_mse": agg.get("state_rel_mse", 0.0),
        "weighted_state_mse": agg.get("weighted_state_mse", 0.0),
        "weighted_state_rel_mse": agg.get("weighted_state_rel_mse", 0.0),
        "output_mse": agg.get("output_mse", 0.0),
        "output_rel_mse": agg.get("output_rel_mse", 0.0),
        "output_cosine": agg.get("output_cosine", 1.0),
        "perplexity": ppl,
        "tokens_evaluated": total_tokens,
    }


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_label = args.model_label or Path(args.model).name

    model, tokenizer = load_model_and_tokenizer(args.model, dtype=args.dtype)
    chunks = load_wikitext_chunks(
        tokenizer,
        dataset_name=args.dataset,
        dataset_config=args.dataset_config,
        split=args.split,
        num_chunks=args.num_chunks,
        seq_len=args.seq_len,
    )
    artifact = torch.load(args.calibration, map_location="cpu", weights_only=False)
    print(f"[Exp3A] Evaluating {model_label} on {len(chunks)} x {args.seq_len} WikiText-2 chunks (W={args.window_size}, G={args.group_size})")

    matrix = list(DEFAULT_MATRIX)
    first_layer = next(iter(artifact["layers"].values())) if artifact and artifact.get("layers") else {}
    if "wk_v3" in first_layer:
        matrix.extend(
            [
                ("BCH-v3 (INT4)", "bch_v3", "int4"),
                ("BCH-v3 (NF4)", "bch_v3", "nf4"),
            ]
        )
    if args.only_int4:
        matrix = [m for m in matrix if m[2] in ("fp16", "int4", "nf4", "nvfp4")]
    if args.include_hybrid:
        matrix.extend(
            [
                ("BCH-Alt (INT6)", "bch_alt", "int6"),
                ("BCH-Alt (NVFP4)", "bch_alt", "nvfp4"),
                ("LeapQuant (NVFP4)", "leapquant", "nvfp4"),
                (f"BCH-Hybrid (NF4, r={args.hybrid_rank})", "bch_hybrid", "nf4"),
                (f"BCH-Hybrid (NVFP4, r={args.hybrid_rank})", "bch_hybrid", "nvfp4"),
            ]
        )
    if args.include_ablations:
        matrix.extend(
            [
                ("Hadamard-Only (INT4)", "hadamard_only", "int4"),
                ("BCH-NoTemporal (INT4)", "bch_no_temporal", "int4"),
                ("BCH-v2 1D (INT4)", "bch_v2", "int4"),
            ]
        )
    elif args.include_bch_v2:
        matrix.append(("BCH-v2 1D (INT4)", "bch_v2", "int4"))

    rows: List[Dict[str, Any]] = []
    for label, method, prec in matrix:
        row = evaluate_method(
            model,
            chunks,
            label=label,
            method=method,
            precision=prec,
            window_size=args.window_size,
            group_size=args.group_size,
            artifact=artifact,
            damp_fp16_ratio=args.damp_fp16_ratio,
            hybrid_rank=args.hybrid_rank,
        )
        rows.append(row)

    print_performance_table(
        rows,
        title=f"Exp 3A: {model_label} WikiText-2 Performance (W={args.window_size}, G={args.group_size}, {len(chunks)}x{args.seq_len} tok)",
    )

    stem = f"exp3a_wikitext_{model_label}"
    save_json(out_dir / f"{stem}.json", {"model": args.model, "model_label": model_label, "rows": rows})
    save_csv(out_dir / f"{stem}.csv", rows)
    export_latex_table(
        out_dir / f"{stem}.tex",
        rows,
        columns=[
            ("label", "Method", ""),
            ("effective_bits", "Eff. Bits", ".2f"),
            ("state_mse", "State MSE", ".2e"),
            ("weighted_state_mse", "W-State MSE", ".2e"),
            ("output_mse", "Attn Out MSE", ".2e"),
            ("output_cosine", "Out CosSim", ".4f"),
            ("perplexity", "WikiText PPL", ".3f"),
        ],
        caption=f"WikiText-2 recurrent-state quantization fidelity on {model_label} ($W={args.window_size}$, group size $G={args.group_size}$).",
        label=f"tab:exp3a-{model_label.lower().replace('.', '')}",
    )
    plot_wikitext_comparison(rows, model_label, out_dir / f"{stem}.png")
    print(f"[Exp3A] Saved JSON, CSV, LaTeX table, and PNG/PDF chart to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
