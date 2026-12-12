#!/usr/bin/env python3
"""Experiment 4: Efficiency Evaluation (Memory Bandwidth & Runtime Speed).

Compares memory footprint / effective bit-width / bandwidth savings AND
real GPU/CPU compression & dequantization latency across all methods at
window_size=16, group_size=32:
  - FP32 (32.0 eff bits)
  - FP16 (16.0 eff bits)
  - Naive AbsMax (INT8, INT4)
  - DAMP (INT8, INT4 — 20% FP16 protected key channels)
  - LeapQuant (INT8 r=4, INT4 r=6 — low-rank compensators + smoothing)
  - BCH-Alt / Ours (INT8, INT4, NF4 — diagonal scaling + 2D FWHT)
  - BCH-v2 (INT4 — 1D Key-axis FWHT)

Prints a detailed terminal table showing exact bandwidth savings (vs FP32/FP16)
and speedups (vs LeapQuant), and exports JSON, CSV, LaTeX table, and PNG/PDF plots.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import torch

from bch_report.hadamard import BilateralHadamardTransform
from bch_report.plotting import plot_efficiency_charts
from bch_report.quantizers import build_quantizer
from bch_report.reporting import (
    export_latex_table,
    print_efficiency_table,
    save_csv,
    save_json,
)


def _time_fn(fn, *, warmup: int = 10, iters: int = 50, use_cuda: bool = True) -> float:
    """Return average execution time in milliseconds."""
    for _ in range(warmup):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end)) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return 1000.0 * (time.perf_counter() - t0) / iters


def benchmark_single(
    label: str,
    method: str,
    precision: str,
    *,
    batch_size: int,
    num_heads: int,
    num_layers: int,
    dk: int,
    dv: int,
    window_size: int,
    group_size: int,
    damp_fp16_ratio: float,
    device: torch.device,
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    use_cuda = device.type == "cuda"
    state = torch.randn((batch_size, num_heads, dk, dv), dtype=torch.float32, device=device)

    transform = None
    damp_idx = None
    if method == "bch_alt":
        transform = BilateralHadamardTransform.identity(num_heads, dk, dv, layer_idx=0, device=device)
    elif method == "bch_v3":
        base_t = BilateralHadamardTransform.identity(num_heads, dk, dv, layer_idx=0, device=device)
        uv_eye = torch.eye(dv, dtype=torch.float32, device=device).unsqueeze(0).expand(num_heads, dv, dv).contiguous()
        transform = BilateralHadamardTransform(base_t.wk, base_t.wv, base_t.sk, base_t.sv, uv=uv_eye)
    elif method == "bch_v2":
        transform = BilateralHadamardTransform.identity(num_heads, dk, dv, layer_idx=0, rotate_v=False, device=device)
    elif method == "damp":
        damp_idx = torch.arange(dk, device=device).unsqueeze(0).expand(num_heads, dk)

    quantizer = build_quantizer(
        method=method,
        precision=precision,
        group_size=group_size,
        transform=transform,
        damp_protected_indices=damp_idx,
        damp_fp16_ratio=damp_fp16_ratio,
    )

    q_vec = torch.randn((batch_size, num_heads, dk), dtype=torch.float32, device=device)
    qstate = quantizer.quantize(state)
    q_ms = _time_fn(lambda: quantizer.quantize(state), warmup=warmup, iters=iters, use_cuda=use_cuda)
    dq_ms = _time_fn(lambda: qstate.dequantize(), warmup=warmup, iters=iters, use_cuda=use_cuda)
    read_ms = _time_fn(lambda: qstate.read(q_vec), warmup=warmup, iters=iters, use_cuda=use_cuda)

    # Full-model state memory across `num_layers` linear-attention layers (MB)
    layer_bytes = qstate.total_bytes
    total_model_mb = (layer_bytes * num_layers) / (1024.0 ** 2)
    # Effective per-token state cost: fused readout each token + amortized boundary compression every W tokens
    amort_ms = read_ms + (q_ms / max(window_size, 1))

    return {
        "label": label,
        "method": method,
        "precision": precision,
        "batch_size": batch_size,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "dk": dk,
        "dv": dv,
        "window_size": window_size,
        "group_size": group_size,
        "effective_bits": round(qstate.effective_bits, 4),
        "layer_bytes": layer_bytes,
        "state_mb": round(total_model_mb, 3),
        "byte_breakdown": qstate.byte_breakdown,
        "boundary_quant_ms": round(q_ms, 4),
        "boundary_dequant_ms": round(dq_ms, 4),
        "fused_read_ms": round(read_ms, 4),
        "window_amortized_ms": round(amort_ms, 5),
        "device": str(device),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--num-layers", type=int, default=24, help="Linear-attention layers (Qwen3.5-9B=24, 0.8B=18)")
    p.add_argument("--num-heads", type=int, default=32, help="Heads per layer (Qwen3.5-9B=32, 0.8B=16)")
    p.add_argument("--dk", type=int, default=128)
    p.add_argument("--dv", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=16, help="Primary batch size for summary table")
    p.add_argument("--batch-sweep", type=int, nargs="+", default=[1, 4, 16, 32, 64])
    p.add_argument("--window-size", type=int, default=16)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--damp-fp16-ratio", type=float, default=0.20)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    methods_all: List[Tuple[str, str, str]] = [
        ("FP32 Baseline", "full_precision", "fp32"),
        ("FP16 Baseline", "full_precision", "fp16"),
        ("Naive AbsMax (INT8)", "naive", "int8"),
        ("DAMP (INT8)", "damp", "int8"),
        ("LeapQuant (INT8)", "leapquant", "int8"),
        ("BCH-Alt / Ours (INT8)", "bch_alt", "int8"),
        ("Naive AbsMax (INT4)", "naive", "int4"),
        ("DAMP (INT4)", "damp", "int4"),
        ("LeapQuant (INT4)", "leapquant", "int4"),
        ("BCH-Alt / Ours (INT4)", "bch_alt", "int4"),
        ("BCH-Alt / Ours (NF4)", "bch_alt", "nf4"),
        ("BCH-v3 (INT4)", "bch_v3", "int4"),
        ("BCH-v3 (NF4)", "bch_v3", "nf4"),
        ("BCH-v2 1D (INT4)", "bch_v2", "int4"),
    ]

    print(
        f"[Exp4] Benchmarking on {dev_name} | L={args.num_layers}, H={args.num_heads}, "
        f"dk={args.dk}, dv={args.dv}, B={args.batch_size}, W={args.window_size}, G={args.group_size}"
    )

    rows = [
        benchmark_single(
            label,
            method,
            prec,
            batch_size=args.batch_size,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dk=args.dk,
            dv=args.dv,
            window_size=args.window_size,
            group_size=args.group_size,
            damp_fp16_ratio=args.damp_fp16_ratio,
            device=device,
            warmup=args.warmup,
            iters=args.iters,
        )
        for label, method, prec in methods_all
    ]

    print_efficiency_table(
        rows,
        title=f"Exp 4: Efficiency Comparison on {dev_name} (B={args.batch_size}, L={args.num_layers}, H={args.num_heads}, 128x128)",
    )

    # Batch-size latency scaling sweep for INT4/NF4 methods
    int4_methods = [
        ("FP32 Baseline", "full_precision", "fp32"),
        ("FP16 Baseline", "full_precision", "fp16"),
        ("Naive (INT4)", "naive", "int4"),
        ("DAMP (INT4)", "damp", "int4"),
        ("LeapQuant (INT4)", "leapquant", "int4"),
        ("BCH-Alt (INT4)", "bch_alt", "int4"),
        ("BCH-Alt (NF4)", "bch_alt", "nf4"),
    ]
    batch_scaling: List[Dict[str, Any]] = []
    for bsz in args.batch_sweep:
        for label, method, prec in int4_methods:
            batch_scaling.append(
                benchmark_single(
                    label,
                    method,
                    prec,
                    batch_size=bsz,
                    num_heads=args.num_heads,
                    num_layers=args.num_layers,
                    dk=args.dk,
                    dv=args.dv,
                    window_size=args.window_size,
                    group_size=args.group_size,
                    damp_fp16_ratio=args.damp_fp16_ratio,
                    device=device,
                    warmup=max(5, args.warmup // 2),
                    iters=max(15, args.iters // 2),
                )
            )

    save_json(
        out_dir / "exp4_efficiency.json",
        {
            "device": dev_name,
            "config": vars(args),
            "summary_rows": rows,
            "batch_scaling": batch_scaling,
        },
    )
    save_csv(out_dir / "exp4_efficiency.csv", [{k: v for k, v in r.items() if k != "byte_breakdown"} for r in rows])
    export_latex_table(
        out_dir / "exp4_efficiency.tex",
        rows,
        columns=[
            ("label", "Method", ""),
            ("effective_bits", "Eff. Bits", ".2f"),
            ("state_mb", "State Mem (MB)", ".2f"),
            ("boundary_quant_ms", "Quant (ms)", ".3f"),
            ("fused_read_ms", "Readout (ms)", ".3f"),
            ("window_amortized_ms", "Total/Tok (ms)", ".4f"),
        ],
        caption=f"Memory bandwidth and compression latency comparison on {dev_name} ($B={args.batch_size}$, $L={args.num_layers}$, $H={args.num_heads}$, $128\\times 128$, $W={args.window_size}$, $G={args.group_size}$).",
        label="tab:exp4-efficiency",
    )

    # Chart focuses on FP16 + INT4/NF4 methods for clean visual clarity
    chart_rows = [r for r in rows if r["precision"] in ("fp16", "int4", "nf4")]
    plot_efficiency_charts(chart_rows, batch_scaling, out_dir / "exp4_efficiency.png")
    print(f"[Exp4] Saved JSON, CSV, LaTeX table, and PNG/PDF charts to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
