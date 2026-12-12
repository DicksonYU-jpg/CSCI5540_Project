"""Terminal Table Printing (with Relative Multiplier Analysis), CSV/JSON & LaTeX Exporters."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from tabulate import tabulate


def print_performance_table(
    rows: Sequence[Dict[str, Any]],
    title: str = "Algorithm Performance Comparison (Window Size = 16, Group Size = 32)",
) -> str:
    """Print & return formatted terminal table with State MSE, Output MSE, PPL, and x-fold ratios."""
    # Identify reference rows for multiplier comparisons
    naive_by_prec: Dict[str, Dict[str, Any]] = {}
    leap_by_prec: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        m = str(r.get("method", "")).lower()
        p = str(r.get("precision", "")).lower()
        if m == "naive":
            naive_by_prec[p] = r
        elif m == "leapquant":
            leap_by_prec[p] = r

    table_data: List[List[Any]] = []
    for r in rows:
        prec = str(r.get("precision", "")).lower()
        ref_prec = "int4" if prec == "nf4" else prec
        s_mse = r.get("state_mse")
        ws_mse = r.get("weighted_state_mse")
        o_mse = r.get("output_mse")
        ppl = r.get("perplexity")
        ebits = r.get("effective_bits")

        # Compute x-fold Output MSE reduction vs Naive & vs LeapQuant at matched bit-width
        naive_ref = naive_by_prec.get(ref_prec)
        leap_ref = leap_by_prec.get(ref_prec)

        vs_naive = "-"
        if o_mse and o_mse > 0 and naive_ref and naive_ref.get("output_mse"):
            ratio = float(naive_ref["output_mse"]) / float(o_mse)
            vs_naive = f"{ratio:.2f}x"

        vs_leap = "-"
        if o_mse and o_mse > 0 and leap_ref and leap_ref.get("output_mse"):
            ratio = float(leap_ref["output_mse"]) / float(o_mse)
            vs_leap = f"{ratio:.2f}x"

        table_data.append(
            [
                r.get("label", f"{r.get('method')}-{r.get('precision')}"),
                f"{ebits:.2f}" if isinstance(ebits, (int, float)) else "-",
                f"{s_mse:.3e}" if isinstance(s_mse, (int, float)) else "-",
                f"{ws_mse:.3e}" if isinstance(ws_mse, (int, float)) and ws_mse > 0 else "-",
                f"{o_mse:.3e}" if isinstance(o_mse, (int, float)) else "-",
                f"{r.get('output_cosine', 0.0):.5f}" if isinstance(r.get("output_cosine"), (int, float)) else "-",
                f"{ppl:.3f}" if isinstance(ppl, (int, float)) else "-",
                vs_naive,
                vs_leap,
            ]
        )

    headers = [
        "Method",
        "Eff Bits",
        "State MSE",
        "W-State MSE",
        "Attn Output MSE",
        "Out CosSim",
        "WikiText PPL",
        "OutMSE vs Naive",
        "OutMSE vs LeapQ",
    ]
    rendered = tabulate(table_data, headers=headers, tablefmt="github")
    banner = f"\n{'=' * 96}\n  {title}\n{'=' * 96}\n{rendered}\n"
    print(banner)
    return banner


def print_efficiency_table(
    rows: Sequence[Dict[str, Any]],
    title: str = "Efficiency Comparison: Memory Bandwidth & Speed (Window=16, Group=32)",
) -> str:
    """Print & return formatted terminal table showing memory, bandwidth savings, and speedups."""
    fp16_row = next((r for r in rows if str(r.get("method", "")).lower() in ("fp16", "full_precision") and str(r.get("precision", "")).lower() == "fp16"), None)
    fp32_row = next((r for r in rows if str(r.get("precision", "")).lower() == "fp32"), None)
    leap_row = next((r for r in rows if str(r.get("method", "")).lower() == "leapquant" and str(r.get("precision", "")).lower() == "int4"), None)

    ref_bits_fp16 = float(fp16_row["effective_bits"]) if fp16_row else 16.0
    ref_bits_fp32 = float(fp32_row["effective_bits"]) if fp32_row else 32.0
    fp32_read_ms = float(fp32_row["fused_read_ms"]) if (fp32_row and fp32_row.get("fused_read_ms")) else None
    fp16_read_ms = float(fp16_row["fused_read_ms"]) if (fp16_row and fp16_row.get("fused_read_ms")) else None
    leap_quant_ms = float(leap_row["boundary_quant_ms"]) if (leap_row and leap_row.get("boundary_quant_ms")) else None

    table_data: List[List[Any]] = []
    for r in rows:
        ebits = float(r["effective_bits"])
        bw_vs_fp32 = ref_bits_fp32 / max(ebits, 1e-9)
        bw_vs_fp16 = ref_bits_fp16 / max(ebits, 1e-9)
        q_ms = r.get("boundary_quant_ms")
        rd_ms = r.get("fused_read_ms")
        read_vs_fp32 = f"{(fp32_read_ms / rd_ms):.2f}x" if (fp32_read_ms and rd_ms and rd_ms > 0) else "-"
        read_vs_fp16 = f"{(fp16_read_ms / rd_ms):.2f}x" if (fp16_read_ms and rd_ms and rd_ms > 0) else "-"
        speedup_vs_leap = f"{(leap_quant_ms / q_ms):.2f}x" if (leap_quant_ms and q_ms and q_ms > 0) else "-"

        table_data.append(
            [
                r.get("label", f"{r.get('method')}-{r.get('precision')}"),
                f"{ebits:.2f}",
                f"{r.get('state_mb', 0.0):.2f} MB",
                f"{bw_vs_fp32:.2f}x",
                f"{bw_vs_fp16:.2f}x",
                f"{q_ms:.3f} ms" if isinstance(q_ms, (int, float)) else "-",
                f"{rd_ms:.3f} ms" if isinstance(rd_ms, (int, float)) else "-",
                read_vs_fp32,
                read_vs_fp16,
                speedup_vs_leap,
            ]
        )

    headers = [
        "Method",
        "Eff Bits",
        "State Mem",
        "BW/FP32",
        "BW/FP16",
        "Quant Time",
        "Readout Time",
        "Read/FP32",
        "Read/FP16",
        "Quant/LeapQ",
    ]
    rendered = tabulate(table_data, headers=headers, tablefmt="github")
    banner = f"\n{'=' * 108}\n  {title}\n{'=' * 108}\n{rendered}\n"
    print(banner)
    return banner


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def save_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def export_latex_table(
    path: Path,
    rows: Sequence[Dict[str, Any]],
    columns: Sequence[tuple],
    caption: str,
    label: str,
) -> None:
    """Export publication-ready booktabs LaTeX table.

    Args:
        columns: list of (dict_key, header_str, fmt_str)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    col_spec = "@{}l" + "r" * (len(columns) - 1) + "@{}"
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        r"  \small",
        f"  \\begin{{tabular}}{{{col_spec}}}",
        r"    \toprule",
        "    " + " & ".join(h for _, h, _ in columns) + r" \\",
        r"    \midrule",
    ]
    for r in rows:
        cells = []
        for key, _, fmt in columns:
            val = r.get(key)
            if val is None:
                cells.append("--")
            elif isinstance(val, (int, float)) and fmt:
                cells.append(format(val, fmt))
            else:
                cells.append(str(val).replace("_", r"\_"))
        lines.append("    " + " & ".join(cells) + r" \\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
