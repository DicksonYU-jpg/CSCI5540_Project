#!/usr/bin/env python3
"""Offline WikiText-2 Calibration for BCH-Alt, BCH-v2, and DAMP.

Runs a single FP16/BF16 forward pass over WikiText-2 training chunks (default:
35 chunks x 2048 tokens from `Salesforce/wikitext` or `mindchain/wikitext2`),
collects E_{u,j}, Q_u, rho_u -> gamma_u, M_j, and DAMP channel risk scores,
and solves closed-form 1/4-power BCD to produce a reusable calibration `.pt` artifact.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch
from tqdm import tqdm

from bch_report.calibration import CalibrationStatsCollector
from bch_report.datasets import load_wikitext_chunks
from bch_report.model_adapter import LinearAttentionAdapter, load_model_and_tokenizer
from bch_report.reporting import save_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="HF model ID or local path (e.g. Qwen/Qwen3.5-9B)")
    p.add_argument("--output", required=True, help="Path to save calibration artifact (.pt)")
    p.add_argument("--dataset", default="Salesforce/wikitext", help="Dataset: Salesforce/wikitext or mindchain/wikitext2")
    p.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    p.add_argument("--split", default="train")
    p.add_argument("--num-chunks", type=int, default=35, help="Number of calibration chunks (default 35)")
    p.add_argument("--seq-len", type=int, default=2048, help="Tokens per calibration chunk (default 2048)")
    p.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Target inference horizon L for temporal decay gamma_u (default: --seq-len; set e.g. 32768 for 32K reasoning)",
    )
    p.add_argument("--window-size", type=int, default=16)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--w-min", type=float, default=0.05)
    p.add_argument("--w-max", type=float, default=20.0)
    p.add_argument("--v3-energy-p", type=float, default=3.0, help="L_p exponent for BCH-v3 kurtosis-aware energy (default 3.0)")
    p.add_argument("--v3-fisher-alpha", type=float, default=0.5, help="Geometric blend weight for LM Fisher gradients in BCH-v3 (0=off)")
    p.add_argument("--fisher-chunks", type=int, default=8, help="Number of chunks for lightweight zero-weight-grad Fisher pass (0=skip)")
    p.add_argument("--fisher-seq-len", type=int, default=512, help="Truncated seq_len per chunk for Fisher backward pass")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--seed", type=int, default=5540)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()

    print(f"[Calibrate] Loading model: {args.model} ({args.dtype})")
    model, tokenizer = load_model_and_tokenizer(args.model, dtype=args.dtype)
    device = next(model.parameters()).device

    print(f"[Calibrate] Loading {args.num_chunks} x {args.seq_len} chunks from {args.dataset} ({args.split})")
    chunks = load_wikitext_chunks(
        tokenizer,
        dataset_name=args.dataset,
        dataset_config=args.dataset_config,
        split=args.split,
        num_chunks=args.num_chunks,
        seq_len=args.seq_len,
    )
    print(f"[Calibrate] Loaded {len(chunks)} chunks ({len(chunks) * args.seq_len:,} tokens)")

    collector = CalibrationStatsCollector(
        group_size=args.group_size,
        sample_stride=args.window_size,
        v3_energy_p=args.v3_energy_p,
        v3_fisher_alpha=args.v3_fisher_alpha,
    )
    with LinearAttentionAdapter(model, window_size=args.window_size, collector=collector) as adapter:
        print(f"[Calibrate] Discovered {len(adapter.layer_infos)} {adapter.arch.upper()} linear-attention layers")
        with torch.no_grad():
            for chunk in tqdm(chunks, desc="Calibration forward"):
                input_ids = chunk.unsqueeze(0).to(device)
                model(input_ids=input_ids, use_cache=False)

        # Lightweight zero-weight-gradient Fisher backward pass for BCH-v3
        n_fisher = min(max(args.fisher_chunks, 0), len(chunks))
        if n_fisher > 0 and args.v3_fisher_alpha > 0.0:
            print(f"[Calibrate] Running BCH-v3 Fisher sensitivity pass ({n_fisher} chunks x {args.fisher_seq_len} tokens)...")
            orig_req = [p.requires_grad for p in model.parameters()]
            for p in model.parameters():
                p.requires_grad_(False)
            adapter.fisher_mode = True
            embed_layer = model.get_input_embeddings()
            try:
                for chunk in tqdm(chunks[:n_fisher], desc="BCH-v3 Fisher backward"):
                    ids = chunk[: args.fisher_seq_len].unsqueeze(0).to(device)
                    embeds = embed_layer(ids).detach().requires_grad_(True)
                    out_lm = model(inputs_embeds=embeds, labels=ids, use_cache=False)
                    out_lm.loss.backward()
                    del out_lm, embeds, ids
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            finally:
                adapter.fisher_mode = False
                for p, req in zip(model.parameters(), orig_req):
                    p.requires_grad_(req)

    horizon = int(args.horizon) if args.horizon is not None else int(args.seq_len)
    print(f"[Calibrate] Solving closed-form 1/4-power BCD (horizon={horizon}) + BCH-v2 + DAMP channel rankings...")
    artifact = collector.finalize(
        horizon=horizon,
        window_size=args.window_size,
        w_min=args.w_min,
        w_max=args.w_max,
        seed=args.seed,
    )
    artifact["meta"].update(
        {
            "model": args.model,
            "arch": adapter.arch,
            "dataset": args.dataset,
            "split": args.split,
            "num_chunks": len(chunks),
            "seq_len": args.seq_len,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, out_path)

    # Save human-readable JSON summary alongside .pt
    summary = {
        "meta": artifact["meta"],
        "layers": {
            k: {
                "num_heads": v["num_heads"],
                "dk": v["dk"],
                "dv": v["dv"],
                "solver": v["solver"],
                "wk_min": float(v["wk"].min()),
                "wk_max": float(v["wk"].max()),
                "wv_min": float(v["wv"].min()),
                "wv_max": float(v["wv"].max()),
            }
            for k, v in artifact["layers"].items()
        },
    }
    save_json(out_path.with_suffix(".summary.json"), summary)

    all_ok = all(v["solver"]["converged"] for v in artifact["layers"].values())
    mean_ratio = sum(v["solver"]["mean_predicted_mse_ratio"] for v in artifact["layers"].values()) / len(artifact["layers"])
    print(f"[Calibrate] Saved artifact to {out_path} ({artifact['meta']['elapsed_seconds']}s)")
    print(f"[Calibrate] All layers KKT-converged: {all_ok} | Mean GP predicted MSE ratio (vs unscaled Hadamard): {mean_ratio:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
