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
from contextlib import nullcontext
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
    p.add_argument(
        "--method",
        required=True,
        choices=["fp16", "naive", "damp", "leapquant", "bch_alt", "bch_v2", "bch_v3", "bch_hybrid", "hadamard_only", "bch_no_temporal"],
    )
    p.add_argument("--precision", default="int4", choices=["fp16", "bf16", "int8", "int6", "int4", "nf4", "nvfp4"])
    p.add_argument("--output-dir", required=True)
    p.add_argument("--window-size", type=int, default=16)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--damp-fp16-ratio", type=float, default=0.20)
    p.add_argument("--hybrid-rank", type=int, default=2, help="FP16 compensator rank for bch_hybrid (default 2)")
    p.add_argument("--leap-rank", type=int, default=None, help="Optional override for LeapQuant compensator rank")
    p.add_argument("--batch-size", type=int, default=1, help="Batch size for autoregressive generation")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (>0 enables do_sample=True; Qwen3.5 Thinking recommends 0.6 or 1.0)")
    p.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling (used when --temperature > 0)")
    p.add_argument("--top-k", type=int, default=20, help="Top-k sampling (used when --temperature > 0)")
    p.add_argument("--seed", type=int, default=0, help="Random seed for sampling")
    p.add_argument("--disable-thinking", action="store_true", help="Pass enable_thinking=False in chat template for concise CoT")
    p.add_argument("--max-items", type=int, default=None, help="Optional cap for smoke testing")
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    return p.parse_args()


def _build_prompt(tokenizer, prompt_text: str, disable_thinking: bool = False) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [{"role": "user", "content": prompt_text}]
        if disable_thinking:
            try:
                return tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                pass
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
    if args.method == "bch_hybrid":
        run_tag += f"_r{args.hybrid_rank}"
    elif args.method == "leapquant" and args.leap_rank is not None:
        run_tag += f"_r{args.leap_rank}"
    if args.temperature > 0.0:
        run_tag += f"_t{args.temperature:g}"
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
        transforms = (
            build_layer_transforms_from_artifact(artifact, device=device, mode=args.method)
            if (artifact and args.method in ("bch_alt", "bch_v2", "bch_v3", "bch_hybrid", "hadamard_only", "bch_no_temporal"))
            else {}
        )
        quantizers = {}
        for info in probe.layer_infos:
            idx = info.layer_idx
            t = None
            damp_idx = None
            if args.method in ("bch_alt", "bch_v3", "bch_hybrid", "hadamard_only", "bch_no_temporal"):
                t = transforms.get(idx) or BilateralHadamardTransform.identity(info.num_heads, info.dk, info.dv, layer_idx=idx, device=device)
            elif args.method == "bch_v2":
                t = transforms.get(idx) or BilateralHadamardTransform.identity(info.num_heads, info.dk, info.dv, layer_idx=idx, rotate_v=False, device=device)
            elif args.method == "damp" and artifact and str(idx) in artifact["layers"]:
                rank_key = "damp_rank_int8" if prec == "int8" else "damp_rank_int4"
                damp_idx = artifact["layers"][str(idx)][rank_key]
            quantizers[idx] = build_quantizer(
                args.method,
                prec,
                args.group_size,
                transform=t,
                damp_protected_indices=damp_idx,
                damp_fp16_ratio=args.damp_fp16_ratio,
                leap_rank=args.leap_rank,
                hybrid_rank=args.hybrid_rank,
            )

    print(f"[Exp3B] {run_tag}: {len(sharded_items)} items ({len(completed)} already completed)")

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    pending_items = [it for it in sharded_items if it["id"] not in completed]
    batch_size = max(1, int(args.batch_size))
    adapter_ctx = (
        LinearAttentionAdapter(
            model,
            quantizers=quantizers,
            window_size=args.window_size,
            autoregressive_decode=True,
        )
        if quantizers is not None
        else nullcontext(None)
    )

    with jsonl_path.open("a", encoding="utf-8") as fout, adapter_ctx as adapter:
        for start in tqdm(range(0, len(pending_items), batch_size), desc=run_tag):
            batch = pending_items[start : start + batch_size]
            if adapter is not None:
                adapter.reset_decode_states()

            batch_prompts = [
                _build_prompt(
                    tokenizer,
                    (
                        format_aime_prompt(it["problem"])
                        if args.benchmark == "aime_2026"
                        else (
                            format_gpqa_prompt(it["problem"])
                            + ("Keep your reasoning concise (3-5 sentences) before giving Final Answer: \\boxed{X}." if args.disable_thinking else "")
                        )
                    ),
                    disable_thinking=args.disable_thinking,
                )
                for it in batch
            ]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
            padded_prompt_len = int(enc["input_ids"].shape[1])
            actual_prompt_lens = (
                enc["attention_mask"].sum(dim=1).tolist()
                if "attention_mask" in enc
                else [padded_prompt_len] * len(batch)
            )

            t0 = time.perf_counter()
            gen_kwargs = dict(
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
            if args.temperature > 0.0:
                torch.manual_seed(args.seed + start)
                gen_kwargs.update(
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                )
            else:
                gen_kwargs["do_sample"] = False
            with torch.no_grad():
                gen_ids = model.generate(**enc, **gen_kwargs)
            elapsed = time.perf_counter() - t0
            per_item_elapsed = elapsed / max(len(batch), 1)

            eos_id = tokenizer.eos_token_id
            pad_id = tokenizer.pad_token_id
            for i, item in enumerate(batch):
                new_tokens = gen_ids[i, padded_prompt_len:]
                if eos_id is not None and pad_id == eos_id:
                    eos_pos = (new_tokens == eos_id).nonzero(as_tuple=False)
                    n_gen = int(eos_pos[0].item()) + 1 if eos_pos.numel() > 0 else int(new_tokens.numel())
                elif pad_id is not None:
                    n_gen = int((new_tokens != pad_id).sum().item())
                else:
                    n_gen = int(new_tokens.numel())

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
                    "prompt_tokens": int(actual_prompt_lens[i]),
                    "generated_tokens": n_gen,
                    "elapsed_seconds": round(per_item_elapsed, 3),
                    "tok_per_sec": round(n_gen / max(per_item_elapsed, 1e-6), 2),
                    "response": response,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                completed[item["id"]] = rec
            fout.flush()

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
