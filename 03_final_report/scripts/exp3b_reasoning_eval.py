#!/usr/bin/env python3
"""Experiment 3B: Reasoning Benchmarks (`MathArena/aime_2026` & `fingertap/GPQA-Diamond`).

Evaluates Qwen/Qwen3.5-9B (GDN) and inclusionAI/Ling-3.0-tiny (KDA) — or local
models like Qwen3.5-0.8B / Kimi-K3-0.40B — under autoregressive windowed decode
(window_size=16, group_size=32, no persistent dense shadow):
  - Full Precision (FP16 / BF16 ceiling)
  - DAMP (INT8, INT4)
  - LeapQuant (INT8, INT4)
  - BCH-Alt / Ours (INT8, INT4, NF4)

Supports resumable JSONL logging and multi-GPU sharding (--shard-count / --shard-index).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from tabulate import tabulate
import torch
from tqdm import tqdm

from bch_report.calibration import build_layer_transforms_from_artifact
from bch_report.datasets import (
    format_aime_prompt,
    format_gpqa_prompt,
    grade_aime,
    grade_gpqa,
    load_aime_2026,
    load_gpqa_diamond,
)
from bch_report.hadamard import BilateralHadamardTransform
from bch_report.model_adapter import LinearAttentionAdapter, load_model_and_tokenizer
from bch_report.quantizers import BaseStateQuantizer, build_quantizer
from bch_report.reporting import export_latex_table, save_csv, save_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--model-label", default=None)
    p.add_argument("--calibration", default=None, help="Calibration .pt artifact (required for BCH-Alt / calibrated DAMP)")
    p.add_argument("--benchmark", required=True, choices=["aime_2026", "gpqa_diamond"])
    p.add_argument("--method", required=True, choices=["fp16", "naive", "damp", "leapquant", "bch_alt", "bch_v2"])
    p.add_argument("--precision", default="int4", choices=["fp16", "bf16", "int8", "int4", "nf4"])
    p.add_argument("--output-dir", required=True)
    p.add_argument("--window-size", type=int, default=16)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--damp-fp16-ratio", type=float, default=0.20)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--max-items", type=int, default=None, help="Optional cap for smoke testing")
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    return p.parse_args()


def _build_prompt(tokenizer, prompt_text: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [{"role": "user", "content": prompt_text}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt_text


def _load_completed_ids(jsonl_path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done[rec["id"]] = rec
    return done


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_label = args.model_label or Path(args.model).name
    prec = "fp16" if args.method == "fp16" else args.precision
    run_tag = f"{model_label}_{args.benchmark}_{args.method}_{prec}_w{args.window_size}_g{args.group_size}"
    if args.shard_count > 1:
        run_tag += f"_shard{args.shard_index}of{args.shard_count}"

    jsonl_path = out_dir / f"{run_tag}.items.jsonl"
    summary_path = out_dir / f"{run_tag}.summary.json"

    items = load_aime_2026(max_items=args.max_items) if args.benchmark == "aime_2026" else load_gpqa_diamond(max_items=args.max_items)
    sharded_items = [it for idx, it in enumerate(items) if idx % args.shard_count == args.shard_index]
    completed = _load_completed_ids(jsonl_path)

    model, tokenizer = load_model_and_tokenizer(args.model, dtype=args.dtype)
    artifact = torch.load(args.calibration, map_location="cpu", weights_only=False) if args.calibration else None
    device = next(model.parameters()).device

    probe = LinearAttentionAdapter(model)
    quantizers: Optional[Dict[int, BaseStateQuantizer]] = None
    if args.method != "fp16":
        t2d = build_layer_transforms_from_artifact(artifact, device=device, use_1d=False) if artifact else {}
        t1d = build_layer_transforms_from_artifact(artifact, device=device, use_1d=True) if artifact else {}
        quantizers = {}
        for info in probe.layer_infos:
            idx = info.layer_idx
            t = None
            damp_idx = None
            if args.method == "bch_alt":
                t = t2d.get(idx) or BilateralHadamardTransform.identity(info.num_heads, info.dk, info.dv, layer_idx=idx, device=device)
            elif args.method == "bch_v2":
                t = t1d.get(idx) or BilateralHadamardTransform.identity(info.num_heads, info.dk, info.dv, layer_idx=idx, rotate_v=False, device=device)
            elif args.method == "damp" and artifact and str(idx) in artifact["layers"]:
                rank_key = "damp_rank_int8" if prec == "int8" else "damp_rank_int4"
                damp_idx = artifact["layers"][str(idx)][rank_key]
            quantizers[idx] = build_quantizer(
                args.method, prec, args.group_size, transform=t, damp_protected_indices=damp_idx, damp_fp16_ratio=args.damp_fp16_ratio
            )

    print(f"[Exp3B] {run_tag}: {len(sharded_items)} items ({len(completed)} already completed)")

    with jsonl_path.open("a", encoding="utf-8") as fout:
        for item in tqdm(sharded_items, desc=run_tag):
            if item["id"] in completed:
                continue
            raw_prompt = format_aime_prompt(item["problem"]) if args.benchmark == "aime_2026" else format_gpqa_prompt(item["problem"])
            full_prompt = _build_prompt(tokenizer, raw_prompt)
            enc = tokenizer(full_prompt, return_tensors="pt").to(device)
            prompt_len = int(enc["input_ids"].shape[1])

            t0 = time.perf_counter()
            if quantizers is None:
                with torch.no_grad():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )
            else:
                with LinearAttentionAdapter(
                    model,
                    quantizers=quantizers,
                    window_size=args.window_size,
                    autoregressive_decode=True,
                ):
                    with torch.no_grad():
                        gen_ids = model.generate(
                            **enc,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=tokenizer.pad_token_id,
                        )
            elapsed = time.perf_counter() - t0
            new_tokens = gen_ids[0, prompt_len:]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True)

            if args.benchmark == "aime_2026":
                pred, correct = grade_aime(response, item["gold"])
            else:
                pred, correct = grade_gpqa(response, item["gold"])

            rec = {
                "id": item["id"],
                "benchmark": args.benchmark,
                "gold": item["gold"],
                "prediction": pred,
                "correct": bool(correct),
                "prompt_tokens": prompt_len,
                "generated_tokens": int(new_tokens.numel()),
                "elapsed_seconds": round(elapsed, 3),
                "tok_per_sec": round(int(new_tokens.numel()) / max(elapsed, 1e-6), 2),
                "response": response,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            completed[item["id"]] = rec

    # Aggregate results
    recs = [completed[it["id"]] for it in sharded_items if it["id"] in completed]
    n_correct = sum(1 for r in recs if r["correct"])
    n_total = len(recs)
    acc = 100.0 * n_correct / max(n_total, 1)
    tot_tok = sum(r["generated_tokens"] for r in recs)
    tot_sec = sum(r["elapsed_seconds"] for r in recs)
    summary = {
        "model": args.model,
        "model_label": model_label,
        "benchmark": args.benchmark,
        "method": args.method,
        "precision": prec,
        "window_size": args.window_size,
        "group_size": args.group_size,
        "completed": n_total,
        "correct": n_correct,
        "accuracy_pct": round(acc, 2),
        "avg_tokens_per_sec": round(tot_tok / max(tot_sec, 1e-6), 2),
        "total_generated_tokens": tot_tok,
        "total_seconds": round(tot_sec, 2),
    }
    save_json(summary_path, summary)
    print(f"\n=== Exp 3B Summary: {run_tag} ===")
    print(tabulate([[model_label, args.benchmark, f"{args.method}-{prec}", f"{n_correct}/{n_total}", f"{acc:.2f}%", f"{summary['avg_tokens_per_sec']:.1f} tok/s"]], headers=["Model", "Benchmark", "Method", "Correct", "Accuracy", "Throughput"], tablefmt="github"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
