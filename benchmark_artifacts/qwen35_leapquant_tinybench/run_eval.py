#!/usr/bin/env python3
"""Load pinned inputs and grade saved Qwen3.5 TinyBenchmarks batches."""
import hashlib
import importlib.metadata
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import metrics_gsm
import metrics_mmlu


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
RESULTS = ROOT / "results"
MODEL = "Qwen/Qwen3.5-0.8B"
CONTEXT = 16384
SEED = 20261123
MODES = ("fp32", "bf16", "leap8", "leap6", "leap4")
BENCHMARKS = {
    "tinyMMLU": (
        "The following contains examples and one unanswered multiple-choice question. "
        "Reason about the last question and give only its final option letter A, B, C or D "
        r"in \boxed{} after thinking.",
        metrics_mmlu.grade_response,
    ),
    "tinyGSM8k": (
        "The following contains worked examples and one unanswered math question. "
        r"Please reason step by step, and put your final numerical answer to the last question within \boxed{}.",
        metrics_gsm.grade_response,
    ),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def offline_inputs(model_override):
    from transformers import AutoTokenizer

    model_info = read_json(ASSETS / "model.json")
    assert model_info["model"] == MODEL
    model_dir = Path(model_override or model_info["model_dir"]).resolve(strict=True)
    assert model_dir.name == model_info["model_revision"], "Expected pinned model revision"
    config = read_json(model_dir / "config.json")
    assert config["model_type"] == "qwen3_5"
    text = config["text_config"]
    assert text["max_position_embeddings"] >= CONTEXT and text["hidden_size"] == 1024
    assert Counter(text["layer_types"]) == {"linear_attention": 18, "full_attention": 6}
    index = model_dir / "model.safetensors.index.json"
    checkpoints = ({model_dir / name for name in read_json(index)["weight_map"].values()}
                   if index.exists() else set(model_dir.glob("*.safetensors")))
    assert checkpoints and all(path.stat().st_size > 0 for path in checkpoints)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), padding_side="left", local_files_only=True, trust_remote_code=False,
    )
    generation_config = model_dir / "generation_config.json"
    generations = read_json(generation_config) if generation_config.is_file() else {}
    native_eos = generations.get("eos_token_id") or text.get("eos_token_id")
    eos_ids = [native_eos] if isinstance(native_eos, int) else list(native_eos or [])
    # The cached snapshot has no generation_config.json. Its text config ends
    # documents with endoftext, while the chat template ends turns with im_end.
    eos_ids = list(dict.fromkeys([*eos_ids, tokenizer.eos_token_id]))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    assert eos_ids and all(isinstance(token, int) for token in [*eos_ids, pad_id])
    tokenizer.pad_token_id = pad_id
    data = {}
    for bench, (instruction, _) in BENCHMARKS.items():
        bench_root = ASSETS / bench
        manifest = read_json(bench_root / "manifest.json")
        questions = bench_root / "questions.jsonl"
        assert manifest["dataset"] == f"tinyBenchmarks/{bench}"
        assert sha256(questions) == manifest["questions_sha256"]
        rows = [json.loads(line) for line in questions.read_text().splitlines()]
        assert len(rows) == 100 and [row["index"] for row in rows] == list(range(100))
        prompts = []
        for row in rows:
            messages = [{"role": "user", "content": instruction + "\n\n" + row["input_formatted"]}]
            common = {"tokenize": False, "add_generation_prompt": True}
            prompt = tokenizer.apply_chat_template(messages, enable_thinking=True, **common)
            disabled = tokenizer.apply_chat_template(messages, enable_thinking=False, **common)
            assistant_tail = prompt.rsplit("<|im_start|>assistant", 1)[-1]
            assert prompt != disabled and "<think>" in assistant_tail and "</think>" not in assistant_tail
            indices = tokenizer.encode(prompt, add_special_tokens=False)
            assert 0 < len(indices) <= CONTEXT - 24
            prompts.append({"index": row["index"], "tokens": indices})
        prompts.sort(key=lambda row: (len(row["tokens"]), row["index"]))
        data[bench] = (manifest, rows, prompts)
    return model_info, model_dir, tokenizer, eos_ids, data


def cpu_preflight(model_info, model_dir, data):
    report = {"model": model_info, "model_dir": str(model_dir), "context_tokens": CONTEXT,
              "thinking": True, "datasets": {}, "packages": {}}
    for bench, (manifest, rows, prompts) in data.items():
        grade = BENCHMARKS[bench][1]
        for row in rows:
            reference = row["answer"]
            answer = "ABCD"[int(reference)] if bench == "tinyMMLU" else str(reference)
            result = grade(r"<think>synthetic scorer check</think> \boxed{" + answer + "}", reference)
            assert result["correct"], (bench, row["index"])
        report["datasets"][bench] = {
            "dataset_revision": manifest["dataset_revision"],
            "questions_sha256": manifest["questions_sha256"],
            "questions_verified": len(rows),
            "prompt_tokens_min": len(prompts[0]["tokens"]),
            "prompt_tokens_max": len(prompts[-1]["tokens"]),
        }
    for package in ("torch", "transformers", "math-verify"):
        report["packages"][package] = importlib.metadata.version(package)
    write_json(ASSETS / "preflight.json", report)
    print(json.dumps(report), flush=True)
    print("CPU_PREFLIGHT_COMPLETE", flush=True)


def verify_state(state, mode, smoke=False):
    required_dtype = {"fp32": "float32", "bf16": "bfloat16"}.get(mode, "int8")
    assert state["mode"] == mode and state["linear_layers"] == 18, state
    assert state["recurrent_state_dtype"] == required_dtype, state
    assert state["recurrent_state_bytes"] > 0, state
    if mode.startswith("leap"):
        assert state["code_bits"] == int(mode[4:]), state
        assert state["quantization_boundaries"] >= 18, state
        assert 0 < state["logical_packed_state_bytes"] <= state["recurrent_state_bytes"], state
    else:
        assert state["code_bits"] is None and state["quantization_boundaries"] == 0, state
    if smoke:
        assert state["decode_steps"] >= 20, state
        if mode.startswith("leap"):
            # Require a decode-window flush, in addition to the prefill handoff.
            assert state["quantization_boundaries"] >= 2 * state["linear_layers"], state


def evaluate(bench, references, groups, arm, config, *, cell_dir=None):
    dest = cell_dir if cell_dir is not None else RESULTS / bench / arm
    config_path = dest / "run_config.json"
    if config_path.exists():
        assert read_json(config_path) == config, f"Resume configuration changed for {bench}/{arm}"
    else:
        write_json(config_path, config)
    grade = BENCHMARKS[bench][1]
    shards = []
    for batch_idx, group in enumerate(groups):
        path = dest / f"batch-{batch_idx:03d}.json"
        seed = SEED + batch_idx
        batch = read_json(path)
        assert batch["seed"] == seed
        assert [row["index"] for row in batch["predictions"]] == [row["index"] for row in group]
        verify_state(batch["state"], arm)
        shards.append(batch)
        progress = {"benchmark": bench, "arm": arm, "completed": sum(len(b["predictions"]) for b in shards),
                    "total": len(references), "generation_seconds": sum(b["generation_seconds"] for b in shards),
                    "updated_at": now()}
        write_json(dest / "progress.json", progress)
        print(json.dumps(progress), flush=True)
    rows = sorted((row for batch in shards for row in batch["predictions"]), key=lambda row: row["index"])
    assert [row["index"] for row in rows] == list(range(len(references)))
    rows = [{**row, "answer": gold["answer"], **grade(row["text"], gold["answer"])}
            for row, gold in zip(rows, references)]
    correct = sum(row["correct"] for row in rows)
    tokens = sum(row["output_tokens"] for row in rows)
    seconds = progress["generation_seconds"]
    summary = {"benchmark": bench, "arm": arm, "correct": correct,
               "total": len(rows), "accuracy": correct / len(rows),
               "total_output_tokens": tokens, "output_tokens_per_second": tokens / seconds,
               "generation_seconds": seconds, "length_capped": sum(r["finish_reason"] == "length" for r in rows),
               "unextracted": sum(r["unextracted"] for r in rows),
               "grading_errors": sum(r.get("grading_error") is not None for r in rows),
               "peak_gpu_allocated_bytes": max(b["peak_gpu_allocated_bytes"] for b in shards),
               "peak_gpu_reserved_bytes": max(b["peak_gpu_reserved_bytes"] for b in shards),
               "observed_state": [b["state"] for b in shards],
               "slurm_job_ids": sorted({b["slurm_job_id"] for b in shards if b["slurm_job_id"]}),
               "run_config": config}
    write_json(dest / "graded_predictions.json", rows)
    write_json(dest / "summary.json", summary)
    print(f"ARM_COMPLETE {bench}/{arm} {correct}/{len(rows)} {tokens / seconds:.1f} token/s", flush=True)
    return summary


def interrupted(signum, frame):
    raise SystemExit(f"Received signal {signum}. Completed batches remain checkpointed.")
