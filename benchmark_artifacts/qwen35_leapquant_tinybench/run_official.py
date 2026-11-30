#!/usr/bin/env python3
"""Run matched official-sampling full benchmarks, one decoding process per GPU."""

import fcntl
import gc
import importlib.metadata
import json
import os
import signal
import time
import traceback
from contextlib import contextmanager

import torch
from transformers import LogitsProcessor, LogitsProcessorList, Qwen3_5ForConditionalGeneration

import run_eval as runner
from state_adapter import StateAdapter

BATCH = 16
PRESENCE = 1.5
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "num_beams": 1, "num_return_sequences": 1, "repetition_penalty": 1.0}
RESULTS = runner.RESULTS
CODE = ("run_official.py", "run_eval.py", "state_adapter.py",
        "compress_state.py", "metrics_gsm.py", "metrics_mmlu.py")


class OutputPresencePenalty(LogitsProcessor):
    """vLLM-style additive penalty, applied once to each seen output token."""
    def __init__(self, prompt_width, penalty):
        self.length = prompt_width
        self.penalty = penalty
        self.seen = None

    def __call__(self, input_ids, scores):
        if self.seen is None:
            if input_ids.shape[1] != self.length:
                raise RuntimeError("First presence-penalty call must receive only the padded prompt")
            self.seen = torch.zeros_like(scores, dtype=torch.bool)
            return scores
        if input_ids.shape[1] != self.length + 1:
            raise RuntimeError("Presence penalty requires single-token advancement")
        self.length += 1
        self.seen.scatter_(1, input_ids[:, -1:], True)
        return scores - self.seen.to(scores.dtype) * self.penalty


@contextmanager
def lock(path, block=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def checked_config(path, config):
    with lock(path.parent / ".config.lock", block=True):
        if path.is_file():
            if runner.read_json(path) != config:
                raise RuntimeError(f"Resume configuration changed: {path}")
        else:
            runner.write_json(path, config)


def generate(torch_module, model, tokenizer, eos_ids, group, adapter, seed, smoke=False):
    """Reuse original batching, stopping, and timing with the tested sampler only."""
    padded = tokenizer.pad({"input_ids": [row["tokens"] for row in group]},
                           padding=True, return_attention_mask=True, return_tensors="pt")
    inputs = {key: padded[key].to("cuda") for key in ("input_ids", "attention_mask")}
    width = inputs["input_ids"].shape[1]
    budget = (adapter.window + 8 if adapter.bits is not None else 24) if smoke else runner.CONTEXT - width
    assert 0 < budget and width + budget <= runner.CONTEXT
    adapter.reset()
    cache = adapter.make_cache()
    processors = LogitsProcessorList([OutputPresencePenalty(width, PRESENCE)])
    torch_module.manual_seed(seed)
    torch_module.cuda.synchronize()
    torch_module.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    outputs = model.generate(
        **inputs, **SAMPLING, max_new_tokens=budget,
        min_new_tokens=budget if smoke else 0, use_cache=True, past_key_values=cache,
        eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=False, disable_compile=True, logits_processor=processors,
    )
    torch_module.cuda.synchronize()
    seconds = time.monotonic() - started
    peak_alloc = torch_module.cuda.max_memory_allocated()
    peak_reserved = torch_module.cuda.max_memory_reserved()
    state = adapter.stats()
    assert outputs.shape[0] == len(group) and width < outputs.shape[1] <= width + budget
    if smoke:
        assert outputs.shape[1] == width + budget
    eos_set = set(eos_ids)
    predictions = []
    for item, token_ids in zip(group, outputs[:, width:].tolist()):
        stop = next((i for i, tok in enumerate(token_ids) if tok in eos_set), None)
        answer_ids = token_ids if stop is None else token_ids[:stop]
        predictions.append({
            "index": item["index"], "text": tokenizer.decode(answer_ids, skip_special_tokens=False),
            "prompt_tokens": len(item["tokens"]),
            "output_tokens": len(answer_ids) + int(stop is not None),
            "finish_reason": "stop" if stop is not None else "length",
        })
    return {"predictions": predictions, "generation_seconds": seconds, "state": state,
            "peak_gpu_allocated_bytes": peak_alloc, "peak_gpu_reserved_bytes": peak_reserved,
            "padded_prompt_tokens": width, "max_new_tokens": budget, "seed": seed,
            "slurm_job_id": os.getenv("LEAP_RUN_ID") or os.getenv("SLURM_JOB_ID"),
            "rank": os.getenv("LEAP_RANK") or os.getenv("SLURM_PROCID"),
            "gpu": torch_module.cuda.get_device_name()}


def work_order(groups):
    # Dynamic claims prevent long generations or slow bit widths concentrating
    # on one GPU. Alternate benchmarks/modes to fill every combination promptly.
    modes = ("leap8", "leap6", "leap4", "fp32", "bf16")
    for batch in range(max(map(len, groups.values()))):
        for mode in modes:
            for bench, items in groups.items():
                if batch < len(items):
                    yield bench, mode, batch


def finalize_if_ready(bench, mode, data, groups, config):
    dest = RESULTS / bench / mode
    paths = [dest / f"batch-{i:03d}.json" for i in range(len(groups[bench]))]
    if (dest / "summary.json").is_file() or not all(p.is_file() for p in paths):
        return
    with lock(dest / ".finalize.lock", block=True):
        if not (dest / "summary.json").is_file():
            # This function reaches the existing grader through saved batches
            # only. A missing checkpoint here is a bug, never a request to decode.
            runner.evaluate(bench, data[bench][1], groups[bench], mode, config)


def main():
    # Refuse accidental duplicate GPU visibility: allocation is one assigned GPU
    # per worker, visible as cuda:0 in the task step.
    assert torch.cuda.device_count() == 1, (os.getenv("CUDA_VISIBLE_DEVICES"), torch.cuda.device_count())
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_name()
    assert os.environ.get("EXPECTED_GPU", "H200") in gpu, gpu
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    signal.signal(signal.SIGUSR1, runner.interrupted)
    signal.signal(signal.SIGTERM, runner.interrupted)
    rank = int(os.getenv("SLURM_PROCID") or os.getenv("LEAP_RANK", "0"))
    props = torch.cuda.get_device_properties(0)
    print("WORKER_DEVICE", rank, os.getenv("CUDA_VISIBLE_DEVICES"), getattr(props, "uuid", None), gpu, flush=True)
    model_info, model_dir, tokenizer, eos_ids, data = runner.offline_inputs(None)
    groups = {bench: [prompts[i:i+BATCH] for i in range(0, len(prompts), BATCH)]
              for bench, (_, _, prompts) in data.items()}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda").eval()
    assert model.get_input_embeddings().weight.dtype == torch.bfloat16
    print("MODEL_READY", rank, flush=True)
    common = {
        "model": model_info, "weight_dtype": "bfloat16", "thinking": True,
        "context_tokens": runner.CONTEXT, "sampling": {**SAMPLING, "presence_penalty": PRESENCE},
        "seed_base": runner.SEED, "eos_token_ids": eos_ids, "batch_size": BATCH,
        "framework": "Transformers SDPA, original recurrent-state adapter", "tf32": False, "gpu": gpu,
        "throughput_unit": "single-GPU generated tokens/s, from sum of per-batch times",
        "sampling_source": "https://huggingface.co/Qwen/Qwen3.5-0.8B#best-practices",
        "versions": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "math-verify")},
        "implementation": {name: runner.sha256(runner.ROOT / name) for name in CODE},
    }
    configs = {(bench, mode): {
        **common, "benchmark": bench, "state_mode": mode, "dataset_revision": manifest["dataset_revision"],
        "questions_sha256": manifest["questions_sha256"], "prompt_instruction": runner.BENCHMARKS[bench][0],
        "batch_indices": [[r["index"] for r in batch] for batch in groups[bench]],
    } for bench, (manifest, _, _) in data.items() for mode in runner.MODES}
    tasks = list(work_order(groups))
    smoke_passed = set()
    failed = []
    # Single pass suffices in a healthy job: batches skipped due to locks are
    # held by other live workers. A later Slurm run can resume missing batches.
    with torch.inference_mode():
        for bench, mode, i in tasks:
            dest = RESULTS / bench / mode
            batch_file = dest / f"batch-{i:03d}.json"
            if batch_file.is_file():
                finalize_if_ready(bench, mode, data, groups, configs[bench, mode])
                continue
            with lock(dest / f".batch-{i:03d}.lock") as held:
                if not held or batch_file.is_file():
                    continue
                checked_config(dest / "run_config.json", configs[bench, mode])
                try:
                    print("BATCH_START", rank, bench, mode, i, flush=True)
                    with StateAdapter(model, mode) as adapter:
                        if mode not in smoke_passed:
                            smoke = generate(torch, model, tokenizer, eos_ids, groups["tinyGSM8k"][0][:2],
                                             adapter, runner.SEED, smoke=True)
                            runner.verify_state(smoke["state"], mode, smoke=True)
                            print("GPU_SMOKE", rank, mode, json.dumps(smoke["state"]), flush=True)
                            smoke_passed.add(mode)
                        batch = generate(torch, model, tokenizer, eos_ids, groups[bench][i],
                                         adapter, runner.SEED + i)
                        runner.verify_state(batch["state"], mode)
                    runner.write_json(batch_file, batch)
                    print("BATCH_DONE", rank, bench, mode, i, len(batch["predictions"]),
                          f"{batch['generation_seconds']:.1f}s", flush=True)
                    finalize_if_ready(bench, mode, data, groups, configs[bench, mode])
                except (RuntimeError, AssertionError, ValueError) as error:
                    traceback.print_exc()
                    failed.append(f"{bench}/{mode}/{i}: {error}")
                    if isinstance(error, torch.cuda.OutOfMemoryError):
                        gc.collect()
                        torch.cuda.empty_cache()
                    if mode not in smoke_passed:
                        raise
    for bench in data:
        for mode in runner.MODES:
            finalize_if_ready(bench, mode, data, groups, configs[bench, mode])
    if failed:
        print("WORKER_ERRORS", rank, json.dumps(failed), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
