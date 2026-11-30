#!/usr/bin/env python3
"""Run one H100 worker for the matched 8-bit LeapQuant window sweep."""
import argparse
import importlib.metadata
import os
import signal
import traceback

import torch
from transformers import Qwen3_5ForConditionalGeneration

import run_eval as runner
from aggregate import require
from run_official import BATCH, CODE, PRESENCE, SAMPLING, checked_config, generate, lock
from state_adapter import StateAdapter
from window_protocol import BENCHMARKS, MODE, SMOKE_ROWS, WINDOWS, cell_dir, check_config, check_state, read_baseline, run_id


def measured_config(baseline, model_info, gpu, eos_ids, data, groups, job):
    common = {
        "model": model_info, "weight_dtype": "bfloat16", "thinking": True,
        "context_tokens": runner.CONTEXT, "sampling": {**SAMPLING, "presence_penalty": PRESENCE},
        "seed_base": runner.SEED, "eos_token_ids": eos_ids, "batch_size": BATCH,
        "framework": "Transformers SDPA, original recurrent-state adapter", "tf32": False, "gpu": gpu,
        "throughput_unit": "single-GPU generated tokens/s, from sum of per-batch times",
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "math-verify")},
        "implementation": {name: runner.sha256(runner.ROOT / name)
                           for name in (*CODE, "run_windows.py", "window_protocol.py")},
        "run_id": job,
    }
    configs = {}
    for bench, (manifest, _, _) in data.items():
        for window in WINDOWS:
            config = {
                **common, "benchmark": bench, "state_mode": MODE, "window": window,
                "dataset_revision": manifest["dataset_revision"], "questions_sha256": manifest["questions_sha256"],
                "prompt_instruction": runner.BENCHMARKS[bench][0],
                "batch_indices": [[row["index"] for row in group] for group in groups[bench]],
            }
            check_config(config, baseline["benchmarks"][bench][MODE]["run_config"], window, job)
            configs[bench, window] = config
    return configs


def smoke_test(model, tokenizer, eos_ids, group, config):
    # FP32 gate, key, and correction buffers all have one slot per window token.
    text = model.config.get_text_config()
    bytes_per_token = SMOKE_ROWS * 18 * text.linear_num_value_heads * (
        1 + text.linear_key_head_dim + text.linear_value_head_dim
    ) * torch.empty((), dtype=torch.float32).element_size()
    windows = {}
    for window in WINDOWS:
        with StateAdapter(model, MODE, window) as adapter:
            batch = generate(torch, model, tokenizer, eos_ids, group, adapter, runner.SEED, smoke=True)
        state = batch["state"]
        check_state(state, window, SMOKE_ROWS, bytes_per_token * window, smoke=True)
        require(len(batch["predictions"]) == SMOKE_ROWS and batch["max_new_tokens"] == window + 8,
                "Smoke input count or token budget differs from the schedule")
        windows[str(window)] = {"state": state, "examples": SMOKE_ROWS,
                                "max_new_tokens": batch["max_new_tokens"],
                                "generation_seconds": batch["generation_seconds"]}
    receipt = {"passed": True, "run_id": config["run_id"], "gpu": config["gpu"],
               "versions": config["versions"], "implementation": config["implementation"],
               "model_revision": config["model"]["model_revision"], "windows": windows}
    runner.write_json(runner.RESULTS / "smoke.json", receipt)
    print("SMOKE_PASS", receipt, flush=True)


def check_batch(batch, config, index, buffers):
    indices = config["batch_indices"][index]
    require(batch["slurm_job_id"] == config["run_id"] and batch["gpu"] == config["gpu"] and
            batch["seed"] == runner.SEED + index and [row["index"] for row in batch["predictions"]] == indices,
            "Checkpoint provenance or question order mismatch")
    require(batch["padded_prompt_tokens"] + batch["max_new_tokens"] == runner.CONTEXT,
            "Checkpoint context cap mismatch")
    window = config["window"]
    check_state(batch["state"], window, len(indices), buffers[window] * len(indices) // SMOKE_ROWS)


def finalize_if_ready(bench, window, data, groups, configs, buffers):
    dest = cell_dir(runner.RESULTS, bench, window)
    group = groups[bench]
    paths = [dest / f"batch-{index:03d}.json" for index in range(len(group))]
    summary = dest / "summary.json"
    if summary.exists() or not all(path.is_file() for path in paths):
        return
    with lock(dest / ".finalize.lock", block=True):
        if summary.exists():
            return
        config = configs[bench, window]
        checked_config(dest / "run_config.json", config)
        for index, path in enumerate(paths):
            check_batch(runner.read_json(path), config, index, buffers)
        runner.evaluate(bench, data[bench][1], group, MODE, config, cell_dir=dest)


def full_run(model, tokenizer, eos_ids, data, groups, configs, rank):
    smoke = runner.read_json(runner.RESULTS / "smoke.json")
    config = configs[BENCHMARKS[0], WINDOWS[0]]
    require(smoke["passed"] is True and smoke["model_revision"] == config["model"]["model_revision"] and
            all(smoke[key] == config[key] for key in ("run_id", "gpu", "versions", "implementation")),
            "A matching GPU smoke test must pass before the full run")
    buffers = {window: smoke["windows"][str(window)]["state"]["correction_buffer_bytes"] for window in WINDOWS}
    require(buffers[64] == 2 * buffers[32] > 0, "Smoke correction buffers are inconsistent")

    # Prior 4-row tail batches ran slowly. Claim those first while all GPUs are free.
    # Each batch keeps its original sample indices and seed regardless of claim order.
    tasks = sorted(
        ((bench, window, index) for bench in BENCHMARKS for window in WINDOWS
         for index in range(len(groups[bench]))),
        key=lambda task: (len(groups[task[0]][task[2]]), -task[2], task[1], task[0]),
    )
    failed = []
    for bench, window, index in tasks:
        dest = cell_dir(runner.RESULTS, bench, window)
        checkpoint = dest / f"batch-{index:03d}.json"
        config = configs[bench, window]
        if checkpoint.is_file():
            check_batch(runner.read_json(checkpoint), config, index, buffers)
            continue
        with lock(dest / f".batch-{index:03d}.lock") as claimed:
            if not claimed or checkpoint.is_file():
                continue
            checked_config(dest / "run_config.json", config)
            try:
                print("BATCH_START", rank, bench, window, index, flush=True)
                with StateAdapter(model, MODE, window) as adapter:
                    batch = generate(torch, model, tokenizer, eos_ids, groups[bench][index],
                                     adapter, runner.SEED + index)
                check_batch(batch, config, index, buffers)
                runner.write_json(checkpoint, batch)
                print("BATCH_DONE", rank, bench, window, index, len(batch["predictions"]),
                      f"{batch['generation_seconds']:.1f}s", flush=True)
                finalize_if_ready(bench, window, data, groups, configs, buffers)
            except (RuntimeError, AssertionError, ValueError):
                traceback.print_exc()
                failed.append(f"{bench}/w{window}/{index}")
    for bench, window in configs:
        finalize_if_ready(bench, window, data, groups, configs, buffers)
    if failed:
        raise SystemExit(f"Worker {rank} failed batches: {', '.join(failed)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    job = run_id()
    baseline = read_baseline()
    rank = os.environ["LEAP_RANK"]
    require(torch.cuda.device_count() == 1, "One visible GPU per worker is required")
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_name()
    require("H100" in gpu, f"Expected an H100, got {gpu}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    signal.signal(signal.SIGUSR1, runner.interrupted)
    signal.signal(signal.SIGTERM, runner.interrupted)
    props = torch.cuda.get_device_properties(0)
    print("WORKER_DEVICE", rank, os.environ.get("CUDA_VISIBLE_DEVICES"), getattr(props, "uuid", None), gpu, flush=True)
    info, model_dir, tokenizer, eos_ids, data = runner.offline_inputs(None)
    groups = {bench: [prompts[index:index + BATCH] for index in range(0, len(prompts), BATCH)]
              for bench, (_, _, prompts) in data.items()}
    configs = measured_config(baseline, info, gpu, eos_ids, data, groups, job)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda").eval()
    require(model.get_input_embeddings().weight.dtype == torch.bfloat16, "Expected BF16 model weights")
    print("MODEL_READY", rank, flush=True)
    with torch.inference_mode():
        if args.smoke:
            smoke_test(model, tokenizer, eos_ids, groups["tinyGSM8k"][0][:SMOKE_ROWS], configs["tinyGSM8k", 32])
        else:
            full_run(model, tokenizer, eos_ids, data, groups, configs, rank)


if __name__ == "__main__":
    main()
