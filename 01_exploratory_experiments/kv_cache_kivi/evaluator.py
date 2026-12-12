"""Offline Qwen3-1.7B quality and runtime KV evaluation (batch size one).

Edit EvalConfig defaults in config.py, then run python evaluator.py.
Programmatic overrides: run(EvalConfig(model_paths=("./model/Qwen3-1.7B",))).
Prepared local checkpoints and cached HF datasets are required.
Batch size 1 is a fixed protocol invariant, not a tunable setting.

No downloads, weight conversion, remote code, fused KIVI kernels, or alternate
inference engines. Quality runs stop naturally; performance runs force a fixed
shape. Neither persistent KV bytes nor reference-cache latency imply a speedup.
Only stdlib imports here: configuration and scoring work without ML dependencies.

Quality adds plan.json (eligible coordinates/seeds), inputs.jsonl (one exact
post-template ID row per checkpoint/item, keyed by input_ref), and attempts.jsonl
(flushed starts). Existing items/settings/response paths and raw fields remain.
Responses are terminal evidence; a start without a response is in flight, with
unknown outcome and cost. Shared setup failures live in settings, not responses.
Snapshots count persistent tensor payload, including quantization metadata and
residuals, only at actual prefill/decode boundaries. Metadata scans, token clock
syncs and scalar bookkeeping add measured overhead; no tensor contents are read.
"""

from dataclasses import asdict
from collections import Counter
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import statistics
import time


from config import EvalConfig


NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def normalize_number(text):
    """Exact decimal normalization, with conventional thousands separators only."""
    text = text.strip()
    if "," in text:
        if not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
            return None
        text = text.replace(",", "")
    if not re.fullmatch(NUMBER, text):
        return None
    try:
        value = Decimal(text)
        # Avoid Decimal.normalize(), which can round under the ambient context.
        return value if value.is_finite() else None
    except InvalidOperation:
        return None


def score_answer(text, gold, task, thinking=True, budget_hit=False):
    """Parse only an unambiguous final line; budget exhaustion is independent."""
    if thinking and "</think>" not in text:
        return dict(pred=None, correct=False,
                    status="no_final", budget_hit=budget_hit)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    # Multiple final lines, trailing prose, or an answer only inside thinking fail.
    finals = re.findall(r"^Final answer:[ \t]*([^\n]+)[ \t]*$", text, re.MULTILINE)
    match = re.search(r"(?:^|\n)Final answer: ([^\n]+)\s*\Z", text)
    pred = None
    if len(finals) == 1 and match:
        answer = match.group(1).strip()
        if task == "tinyMMLU" and re.fullmatch(r"[ABCD]", answer):
            pred = answer
        elif task == "tinyGSM8k":
            value = normalize_number(answer)
            pred = str(value) if value is not None else None
    correct = (pred == gold if task == "tinyMMLU" else
               pred is not None and normalize_number(pred) == normalize_number(gold))
    return dict(pred=pred, correct=bool(correct), budget_hit=budget_hit, status=(
        "ok" if pred is not None else "no_final" if not finals else "invalid_answer"))


def adapt_item(task, row, index):
    """Native tinyBenchmarks schemas: MMLU answers are zero-based indices."""
    question = row["question"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{task}/{index}: invalid question")
    if task == "tinyMMLU":
        choices, answer, subject = row["choices"], row["answer"], row["subject"]
        if (len(choices) != 4 or not all(isinstance(c, str) for c in choices)
                or type(answer) is not int or answer not in range(4)
                or not isinstance(subject, str)):
            raise ValueError(f"{task}/{index}: expected subject/4 choices/0-based answer")
        gold = "ABCD"[answer]
        question += "\n" + "\n".join(f"{letter}. {c}" for letter, c in zip("ABCD", choices))
        instruction = "End with exactly one line: Final answer: X (X is A, B, C, or D)."
    else:
        raw = row["answer"]
        if not isinstance(raw, str) or "####" not in raw:
            raise ValueError(f"{task}/{index}: missing gold #### delimiter")
        gold = raw.rsplit("####", 1)[1].strip()
        if normalize_number(gold) is None:
            raise ValueError(f"{task}/{index}: invalid numeric gold")
        subject = None
        instruction = ("End with exactly one line: Final answer: NUMBER. "
                       "Use a plain decimal number, without units or extra text.")
    return dict(id=f"{task}/test/{index}", task=task, subject=subject, gold=gold,
                prompt=question + "\n\n" + instruction)


def checkpoint_paths(config: EvalConfig):
    paths = [Path(p).resolve() for p in config.model_paths] if config.model_paths else []
    if not paths:
        root = Path(config.models_dir).resolve()
        if not root.is_dir():
            raise ValueError(f"No local model directory: {root}")
        paths = [root] if (root / "config.json").is_file() else sorted(
            p for p in root.iterdir() if p.is_dir() and (p / "config.json").is_file())
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Select at least one distinct local checkpoint")
    # Qwen3-1.7B's text geometry; names alone cannot establish model size.
    expected = dict(model_type="qwen3", hidden_size=2048, intermediate_size=6144,
                    num_hidden_layers=28, num_attention_heads=16,
                    num_key_value_heads=8, head_dim=128, vocab_size=151936)
    for path in paths:
        checkpoint_config = json.loads((path / "config.json").read_text())
        if (any(checkpoint_config.get(k) != v for k, v in expected.items())
                or checkpoint_config.get("architectures") != ["Qwen3ForCausalLM"]
                or checkpoint_config.get("is_encoder_decoder", False)
                or checkpoint_config.get("use_sliding_window", False)):
            raise ValueError(f"{path}: requires full-attention Qwen3-1.7B text geometry")
        if checkpoint_config.get("auto_map") or checkpoint_config.get("quantization_config"):
            raise ValueError(f"{path}: remote/custom code and packed weight backends unsupported")
    return paths


def checkpoint_weights(path):
    """Select the local HF weight format and only its referenced checkpoint files."""
    path = Path(path)
    for name in ("model.safetensors", "model.safetensors.index.json",
                 "pytorch_model.bin", "pytorch_model.bin.index.json"):
        candidate = path / name
        if not candidate.is_file():
            continue
        if name.endswith(".index.json"):
            mapping = json.loads(candidate.read_text())["weight_map"]
            names = sorted(set(mapping.values()))
            if not names:
                raise ValueError(f"{candidate}: empty weight map")
        else:
            names = [name]
        files = []
        for filename in names:
            weight = (path / filename).resolve()
            if not weight.is_relative_to(path.resolve()) or not weight.is_file():
                raise ValueError(f"{candidate}: invalid weight file {filename}")
            files.append(dict(path=filename, bytes=weight.stat().st_size))
        return dict(weight_format="safetensors" if name.startswith("model.") else "bin",
                    weight_files=files, weight_bytes=sum(f["bytes"] for f in files))
    raise ValueError(f"{path}: no local safetensors/bin checkpoint weights")


def generation_token_ids(model, fixed=False):
    """Keep checkpoint generation EOS lists, with model-config fallbacks."""
    generation = getattr(model, "generation_config", None)
    eos = getattr(generation, "eos_token_id", None)
    if eos is None:
        eos = getattr(model.config, "eos_token_id", None)
    pad = getattr(generation, "pad_token_id", None)
    if pad is None:
        pad = getattr(model.config, "pad_token_id", None)
    if pad is None:
        pad = eos[0] if isinstance(eos, (list, tuple)) and eos else eos
    return dict(eos_token_id=None if fixed else eos, pad_token_id=pad)


def load_items(config: EvalConfig):
    from datasets import DownloadConfig, load_dataset, load_from_disk

    items = []
    for task in config.tasks:
        dataset_config = "all" if task == "tinyMMLU" else "main"
        if config.dataset_dir:
            data = load_from_disk(str(Path(config.dataset_dir) / task))
            data = data["test"]  # Require the native DatasetDict with a test split.
        else:
            data = load_dataset(f"tinyBenchmarks/{task}", dataset_config, split="test",
                                download_config=DownloadConfig(local_files_only=True))
        required = {"question", "answer"} | ({"subject", "choices"} if task == "tinyMMLU" else set())
        if not required.issubset(data.column_names):
            raise ValueError(f"{task}: missing native fields {required - set(data.column_names)}")
        stop = len(data) if config.limit_num_questions is None else min(len(data), config.offset + config.limit_num_questions)
        selected = [adapt_item(task, data[i], i) for i in range(config.offset, stop)]
        if not selected:
            raise ValueError(f"{task}: selection contains no test items")
        items.extend(selected)
    return items


def monitor_cache(cache, kivi, track_calls=False):
    """Instance hooks only. Count packed history decoded *inside* a later update."""
    stats = []
    for layer in cache.layers:
        stat = dict(updates=0, packed_history_updates=0, key_history_updates=0,
                    value_history_updates=0, active=False)
        if track_calls:
            stat["update_calls"] = 0
        stats.append(stat)
        original_update = layer.update
        if kivi:
            original_dequantize = layer.dequantize

            def dequantize(original=original_dequantize, layer=layer, stat=stat):
                keys, values = bool(layer.key_blocks), bool(layer.value_blocks)
                result = original()
                if stat["active"] and (keys or values):
                    stat["packed_history_updates"] += 1
                    stat["key_history_updates"] += int(keys)
                    stat["value_history_updates"] += int(values)
                return result

            layer.dequantize = dequantize

        def update(*a, original=original_update, stat=stat, **kw):
            if track_calls:
                stat["update_calls"] += 1
            stat["active"] = True
            try:
                result = original(*a, **kw)
                stat["updates"] += 1
                return result
            finally:
                stat["active"] = False

        layer.update = update
    return stats


def cache_snapshot(cache, kivi, phase, observed_tokens):
    """Read shapes/dtypes only, at selected boundaries, never tensor contents.

    Payload bytes (numel * element_size) include packed codes, FP32 scales and
    minima, and residual K/V. Exclude allocator slack, Python objects, weights,
    and transient attention/dequantization tensors, consistently with nbytes.
    """
    components = Counter()
    lengths = []
    for layer in cache.layers:
        lengths.append(int(layer.get_seq_length()))
        if kivi:
            for side in ("key", "value"):
                for block in getattr(layer, side + "_blocks"):
                    for name in ("codes", "scales", "minima"):
                        tensor = getattr(block, name)
                        components[side + "_" + name] += tensor.numel() * tensor.element_size()
                tensor = getattr(layer, side + "_residual")
                components[side + "_residual"] += (tensor.numel() * tensor.element_size()
                                                       if tensor is not None else 0)
        else:
            for name in ("keys", "values"):
                tensor = getattr(layer, name)
                components[name] += tensor.numel() * tensor.element_size() if tensor is not None else 0
    return dict(phase=phase, observed_generated_tokens=observed_tokens,
                cache_seq_length=lengths[0] if lengths and len(set(lengths)) == 1 else None,
                cache_layer_lengths=lengths, cache_layers=len(lengths),
                layer_indices=list(range(len(lengths))),
                scope="full_attention_kv_persistent_tensor_payload",
                persistent_kv_bytes=sum(components.values()), component_bytes=dict(components))


def snapshot_coverage(snapshots, milestones):
    prefill = next((s["cache_seq_length"] for s in snapshots if s["phase"] == "prefill"), None)
    return dict(prefill_captured=prefill is not None, prefill_cache_length=prefill,
                milestones=[dict(cache_seq_length=n, state=(
                    "prefill" if n == prefill else "decode" if any(
                        s["phase"] == "decode" and s["cache_seq_length"] == n for s in snapshots)
                    else "before_prefill" if prefill is not None and n < prefill else "unobserved"))
                            for n in milestones])


def thinking_delimiter(tokenizer):
    """Use only a tokenizer round-tripped closing delimiter; no hard-coded ID."""
    try:
        ids = tokenizer.encode("</think>", add_special_tokens=False)
        return list(ids) if ids and tokenizer.decode(ids, skip_special_tokens=False) == "</think>" else None
    except Exception:
        return None


def thinking_boundary(token_ids, delimiter, thinking, eos_stop):
    """Partition generated IDs; exclude closing delimiter and terminal EOS.

    All other generated IDs count, including whitespace, any opening tag, or
    interior special/EOS IDs. The template's opening tag is input, not output.
    """
    content = token_ids[:-1] if eos_stop else token_ids
    position = next((i for i in range(len(content) - len(delimiter) + 1)
                     if content[i:i + len(delimiter)] == delimiter), None) if delimiter else None
    if position is not None:
        state, thought, final, excluded = "closed", position, len(content) - position - len(delimiter), len(delimiter)
    elif thinking and delimiter is None:
        state, thought, final, excluded = "unavailable", None, None, None
    elif thinking:
        state, thought, final, excluded = "unclosed", len(content), 0, 0
    else:
        state, thought, final, excluded = "no_thinking", 0, len(content), 0
    return dict(thinking_boundary_state=state, think_delimiter_token_ids=delimiter,
                think_delimiter_start=position, generated_thinking_tokens=thought,
                generated_final_tokens=final, excluded_delimiter_tokens=excluded,
                excluded_terminal_eos_tokens=int(eos_stop))


def generate_one(model, inputs, condition, config: EvalConfig, seed, fixed=False, telemetry=None):
    if telemetry is None:
        telemetry = {}
    telemetry.update(stage="generation_setup", observed_generated_tokens=None,
                     generated_token_count_complete=False)
    import torch
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
    from transformers.cache_utils import DynamicCache, DynamicLayer
    from kv_cache import KiviCache, KiviConfig, KiviLayer

    cache = (KiviCache(model.config, KiviConfig(config.key_bits, config.value_bits,
                                               config.group_size, config.residual_length))
             if condition == "kivi" else DynamicCache(config=model.config))
    expected_type = KiviLayer if condition == "kivi" else DynamicLayer
    if (len(cache.layers) != model.config.num_hidden_layers
            or any(type(layer) is not expected_type for layer in cache.layers)):
        raise RuntimeError("Unsupported cache layout; full-attention layers required")
    device = model.device
    prompt_tokens = inputs["input_ids"].shape[1]
    snapshots = []
    milestones = set(config.cache_snapshot_lengths) if not fixed else set()
    if not fixed:
        telemetry["cache_snapshots"] = snapshots

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    class TokenClock(StoppingCriteria):
        # Called after sampling each token, so TTFT includes prefill and sampling.
        # Synchronizing here measures completed work; overhead is included in time.
        count, first, last = 0, None, None

        def __call__(self, input_ids, scores, **kwargs):
            sync()
            now = time.perf_counter()
            self.count += 1
            if not fixed:
                telemetry["observed_generated_tokens"] = self.count
            if self.first is None:
                self.first = now
            self.last = now
            # The first stop callback follows the actual prefill update. Later
            # gates are O(1); only requested boundaries scan block metadata.
            length = int(cache.layers[0].get_seq_length()) if not fixed else None
            if not fixed and (self.count == 1 or length in milestones):
                snapshot = cache_snapshot(cache, condition == "kivi",
                                          "prefill" if self.count == 1 else "decode", self.count)
                if self.count == 1 or snapshot["cache_seq_length"] in milestones:
                    snapshots.append(snapshot)
            return False

    clock = TokenClock()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        sync()
    count = config.decode_tokens if fixed else config.max_new_tokens
    # Fresh config avoids inherited checkpoint beam/stop/forced-token settings.
    generation_config = GenerationConfig(
        max_new_tokens=count, min_new_tokens=count if fixed else 0,
        do_sample=not config.greedy, temperature=config.temperature,
        top_p=config.top_p, top_k=config.top_k, min_p=config.min_p,
        num_beams=1, use_cache=True, disable_compile=True, bos_token_id=model.config.bos_token_id,
        **generation_token_ids(model, fixed),
    )
    sync()
    if device.type == "cuda":
        if not fixed:
            telemetry["pre_generation_allocated_cuda_bytes"] = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        telemetry["pre_generation_allocated_cuda_bytes"] = None
        telemetry["peak_allocated_cuda_bytes"] = None
        telemetry["peak_increment_cuda_bytes"] = None
    monitored = monitor_cache(cache, condition == "kivi", track_calls=not fixed)
    telemetry["stage"] = "generation"
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            output = model.generate(**inputs, cache=cache, generation_config=generation_config,
                                    use_model_defaults=False,
                                    stopping_criteria=StoppingCriteriaList([clock]))
        sync()
        end = time.perf_counter()
    finally:
        if not fixed:
            telemetry["snapshot_coverage"] = snapshot_coverage(snapshots, config.cache_snapshot_lengths)
            telemetry["cache_updates"] = [{k: v for k, v in s.items() if k != "active"} for s in monitored]
        if device.type == "cuda":
            try:
                telemetry["peak_allocated_cuda_bytes"] = torch.cuda.max_memory_allocated(device)
                if not fixed:
                    telemetry["peak_increment_cuda_bytes"] = (telemetry["peak_allocated_cuda_bytes"]
                                                              - telemetry["pre_generation_allocated_cuda_bytes"])
            except Exception as exc:
                telemetry["cuda_telemetry_error"] = type(exc).__name__
        # Bound-method hooks form cycles; remove them even on failure so the next
        # item cannot retain this item's tensors and inflate peak allocation.
        for layer in cache.layers:
            layer.__dict__.pop("update", None)
            layer.__dict__.pop("dequantize", None)
    telemetry["stage"] = "generation_validation"
    peak = telemetry.get("peak_allocated_cuda_bytes")
    generated = output[0, prompt_tokens:]
    n = generated.numel()
    # HF normally leaves the final sampled token outside the cache: P + N - 1.
    lengths = [int(layer.get_seq_length()) for layer in cache.layers]
    if (n < 1 or clock.count != n or any(s["updates"] != n for s in monitored)
            or any(length != prompt_tokens + n - 1 for length in lengths)):
        raise RuntimeError("Backend bypassed requested cache or unsupported generation step contract")
    if fixed and n != count:
        raise RuntimeError("Fixed-shape generation stopped before requested work completed")
    if condition == "kivi":
        # Once prior history crosses R, a subsequent update must read packed K.
        must_consume = prompt_tokens + n - 2 >= config.residual_length and n >= 2
        if must_consume and any(not s["key_history_updates"] for s in monitored):
            raise RuntimeError("KIVI packed history was stored but not consumed during update")
        payload = cache.nbytes
    else:
        payload = sum(t.numel() * t.element_size() for layer in cache.layers
                      for t in (layer.keys, layer.values) if t is not None)
    token_ids = generated.tolist()
    eos = generation_config.eos_token_id
    eos = eos if isinstance(eos, (list, tuple)) else [eos]
    eos_stop = token_ids[-1] in eos
    telemetry["generated_token_count_complete"] = True
    result = dict(prompt_tokens=prompt_tokens, generated_tokens=n, generation_steps=clock.count,
                  decode_steps=n - 1,
                  cache_seq_length=lengths[0], cache_layer_lengths=lengths,
                  persistent_kv_bytes=payload, cache_layers=len(cache.layers),
                  packed_history_consumed=(all(s["packed_history_updates"] > 0 for s in monitored)
                                           if condition == "kivi" else None),
                  cache_updates=[{k: v for k, v in s.items() if k != "active"} for s in monitored],
                  generation_seconds=end - start, ttft_seconds=clock.first - start,
                  decode_seconds=clock.last - clock.first,
                  decode_tokens_per_second=((n - 1) / (clock.last - clock.first)
                                            if n > 1 and clock.last > clock.first else None),
                  peak_allocated_cuda_bytes=peak,
                  stop_reason="fixed_length" if fixed else "eos" if eos_stop else "token_budget",
                  budget_hit=not fixed and n == count and not eos_stop)
    if not fixed:
        result.update({k: v for k, v in telemetry.items() if k != "stage"})
    return result, token_ids


def latency_distribution(values):
    values = sorted(values)
    return dict(denominator=len(values), median=statistics.median(values) if values else None,
                p95=values[math.ceil(.95 * len(values)) - 1] if values else None)


def summarize(rows, cells, planned=None, started=None):
    summaries = []
    for cell in cells:
        selected = [r for r in rows if all(r[k] == v for k, v in cell.items())]
        counts = Counter(r["status"] for r in selected)
        success = [r for r in selected if r["status"] != "runtime_failure"]
        valid = sum(r.get("pred") is not None for r in success)
        correct = sum(bool(r.get("correct")) for r in success)
        quality = cell["task"] != "fixed_shape"
        means = {}
        for metric in ("generation_seconds", "ttft_seconds", "decode_tokens_per_second",
                       "peak_allocated_cuda_bytes", "persistent_kv_bytes"):
            values = [r[metric] for r in success if r.get(metric) is not None]
            means[metric] = dict(mean=sum(values) / len(values) if values else None,
                                 denominator=len(values))
        summaries.append(dict(**cell, attempted=len(selected), runtime_completed=len(success),
                              status_counts=dict(counts), valid_answers=valid if quality else None,
                              correct=correct if quality else None,
                              accuracy=correct / len(success) if quality and success else None,
                              accuracy_denominator=len(success) if quality else None,
                              execution_coverage=len(success) / len(selected) if selected else None,
                              conservative_accuracy=correct / len(selected) if quality and selected else None,
                              conservative_accuracy_denominator=len(selected) if quality else None,
                              budget_hit_count=sum(r.get("budget_hit") is True for r in success),
                              answer_coverage=valid / len(selected) if quality and selected else None,
                              packed_history_coverage=(sum(r.get("packed_history_consumed") is True
                                                           for r in selected) / len(selected)
                                                       if cell["condition"] == "kivi" and selected else None),
                              measured_metrics=means,
                              weight_bytes=selected[0]["weight_bytes"] if selected else None,
                              loaded_weight_storage_bytes=(selected[0].get("loaded_weight_storage_bytes")
                                                           if selected else None)))
        if quality:
            matches = lambda r: all(r.get(k) == v for k, v in cell.items())
            nplanned = sum(matches(r) for r in planned) if planned is not None else None
            attempts = [r for r in started if matches(r)] if started is not None else selected
            nattempted = len(attempts)
            timed = [r for r in selected if r.get("attempt_wall_seconds") is not None]
            observed = [r for r in selected if r.get("observed_generated_tokens") is not None]
            token_complete = [r for r in observed if r.get("generated_token_count_complete") is True]
            pooled = [r for r in success if r.get("decode_steps") is not None
                      and r.get("decode_seconds") is not None]
            steps = sum(r["decode_steps"] for r in pooled)
            seconds = sum(r["decode_seconds"] for r in pooled)
            wall = sum(r["attempt_wall_seconds"] for r in timed)
            tokens = sum(r["observed_generated_tokens"] for r in observed)
            exposed = [r for r in selected if r.get("cache_updates") is not None]
            layer_updates = [s for r in exposed for s in r["cache_updates"]]
            update_calls = [s["update_calls"] for s in layer_updates if "update_calls" in s]
            summaries[-1].update(
                planned=nplanned, attempted=nattempted, terminal_results=len(selected),
                not_started=nplanned - nattempted if nplanned is not None else None,
                in_flight=nattempted - len(selected),
                attempted_coverage=nattempted / nplanned if nplanned else None,
                completed_coverage=len(success) / nplanned if nplanned else None,
                valid_final_denominator=len(success), budget_hit_denominator=len(success),
                pooled_decode=dict(decode_steps=steps, decode_seconds=seconds,
                                   tokens_per_second=steps / seconds if seconds > 0 else None,
                                   denominator=len(pooled), completed_denominator=len(success)),
                generation_latency_seconds=latency_distribution(
                    [r["generation_seconds"] for r in success if r.get("generation_seconds") is not None]),
                attempt_latency_seconds=latency_distribution([r["attempt_wall_seconds"] for r in timed]),
                cost=dict(scope="started_condition_attempts_including_failures_excluding_shared_setup",
                          correct=correct, attempt_denominator=nattempted,
                          wall_seconds_observed=wall, time_covered_attempts=len(timed),
                          observed_generated_tokens=tokens, token_observed_attempts=len(observed),
                          token_complete_attempts=len(token_complete),
                          seconds_per_correct=(wall / correct if correct and nattempted
                                              and len(timed) == nattempted else None),
                          tokens_per_correct=(tokens / correct if correct and nattempted
                                             and len(token_complete) == nattempted else None)),
                exposure=dict(telemetry_attempt_denominator=len(exposed),
                              attempt_denominator=nattempted,
                              packed_history_read_attempts=sum(any(s["packed_history_updates"] > 0
                                                                  for s in r["cache_updates"]) for r in exposed),
                              layer_update_call_denominator=(sum(update_calls)
                                                             if len(update_calls) == len(layer_updates) else None),
                              completed_layer_updates=sum(s["updates"] for s in layer_updates),
                              packed_history_layer_updates=sum(s["packed_history_updates"] for s in layer_updates)),
                snapshot_coverage=dict(
                    attempt_denominator=nattempted,
                    prefill_attempts=sum(any(s["phase"] == "prefill" for s in r.get("cache_snapshots", []))
                                         for r in selected),
                    milestones=[dict(cache_seq_length=n,
                                     **dict(Counter(entry["state"] for r in selected
                                                    for entry in r.get("snapshot_coverage", {}).get("milestones", [])
                                                    if entry["cache_seq_length"] == n)))
                                for n in sorted({entry["cache_seq_length"] for r in selected
                                                 for entry in r.get("snapshot_coverage", {}).get("milestones", [])})]))
    return summaries


def snapshot_pairs(rows):
    """Union coverage, with ratios only for identical input, length and scope.

    A failed attempt can still supply an actual earlier snapshot. Final generated
    lengths need not match; snapshots at unequal lengths are never compared.
    """
    groups = {}
    for row in rows:
        for snapshot in row.get("cache_snapshots", []):
            key = (row["model"], row["task"], row["id"], snapshot["phase"], snapshot["cache_seq_length"])
            groups.setdefault(key, {})[row["condition"]] = (row, snapshot)
    pairs = []
    for (model, task, item_id, phase, length), group in groups.items():
        native, kivi = group.get("native"), group.get("kivi")
        matched = bool(native and kivi and length is not None
                       and all(native[0].get(k) is not None and native[0].get(k) == kivi[0].get(k)
                               for k in ("input_ref", "seed", "prompt_tokens"))
                       and all(native[1][k] == kivi[1][k] for k in
                               ("cache_layer_lengths", "cache_layers", "layer_indices", "scope")))
        pairs.append(dict(model=model, task=task, id=item_id, phase=phase, cache_seq_length=length,
                          input_ref=(native or kivi)[0].get("input_ref"),
                          seed=(native or kivi)[0].get("seed"),
                          native_captured=native is not None, kivi_captured=kivi is not None,
                          matched_input_length_and_scope=matched,
                          prompt_tokens=native[0]["prompt_tokens"] if matched else None,
                          cache_layers=native[1]["cache_layers"] if matched else None,
                          cache_layer_lengths=native[1]["cache_layer_lengths"] if matched else None,
                          layer_indices=native[1]["layer_indices"] if matched else None,
                          scope=native[1]["scope"] if matched else None,
                          native_bytes=native[1]["persistent_kv_bytes"] if matched else None,
                          kivi_bytes=kivi[1]["persistent_kv_bytes"] if matched else None,
                          compression_ratio=(native[1]["persistent_kv_bytes"] / kivi[1]["persistent_kv_bytes"]
                                             if matched and kivi[1]["persistent_kv_bytes"] > 0 else None)))
    return pairs


def memory_pairs(rows):
    """Report native/KIVI payload ratios only for matched lengths and layer scopes."""
    pairs = []
    native = {(r["model"], r["task"], r["id"]): r for r in rows
              if r["condition"] == "native" and r.get("persistent_kv_bytes") is not None}
    for row in rows:
        other = native.get((row["model"], row["task"], row["id"]))
        if (row["condition"] != "kivi" or other is None or row.get("persistent_kv_bytes") is None
                or row["status"] == "runtime_failure" or other["status"] == "runtime_failure"):
            continue
        matched = all(row[k] == other[k] for k in
                      ("prompt_tokens", "generated_tokens", "cache_seq_length", "cache_layers"))
        pairs.append(dict(model=row["model"], task=row["task"], id=row["id"], matched_length_and_scope=matched,
                          compression_ratio=(other["persistent_kv_bytes"] / row["persistent_kv_bytes"]
                                             if matched and row["persistent_kv_bytes"] > 0 else None),
                          native_bytes=other["persistent_kv_bytes"] if matched else None,
                          kivi_bytes=row["persistent_kv_bytes"] if matched else None,
                          cache_seq_length=row["cache_seq_length"] if matched else None))
    return pairs


def accuracy_pairs(rows):
    """Compare correctness on completed paired items, including invalid answers."""
    groups = {}
    for row in rows:
        if row["task"] != "fixed_shape":
            groups.setdefault((row["model"], row["task"]), {}).setdefault(row["id"], {})[row["condition"]] = row
    pairs = []
    for (model, task), items in groups.items():
        completed = [pair for pair in items.values()
                     if all(c in pair and pair[c]["status"] != "runtime_failure"
                            for c in ("native", "kivi"))]
        native = sum(bool(pair["native"].get("correct")) for pair in completed)
        kivi = sum(bool(pair["kivi"].get("correct")) for pair in completed)
        flips = Counter((bool(pair["native"].get("correct")), bool(pair["kivi"].get("correct")))
                        for pair in completed)
        n = len(completed)
        pairs.append(dict(model=model, task=task, attempted_items=len(items),
                          completed_pairs=n, paired_coverage=n / len(items),
                          accuracy_denominator=n, native_accuracy=native / n if n else None,
                          kivi_accuracy=kivi / n if n else None,
                          accuracy_delta=(kivi - native) / n if n else None,
                          paired_flips=dict(both_correct=flips[True, True],
                                            both_wrong=flips[False, False],
                                            correct_to_wrong=flips[True, False],
                                            wrong_to_correct=flips[False, True])))
    return pairs


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def safe_component(value):
    """Reject unsafe labels instead of sanitizing distinct names into collisions."""
    if (not isinstance(value, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
            or value.endswith(".")):
        raise ValueError(f"Unsafe output component: {value!r}")
    return value


def output_cells(paths, config):
    """Resolve overrides > declared method > conventional name > safe basename.

    Unknown checkpoint labels remain their basename, never implicitly base.
    Same-method variants must use distinct explicit overrides or separate runs.
    """
    overrides = {}
    for checkpoint, method in config.model_methods:
        checkpoint = Path(checkpoint).resolve()
        if checkpoint in overrides or checkpoint not in paths:
            raise ValueError(f"Duplicate or unselected method override: {checkpoint}")
        overrides[checkpoint] = safe_component(method)
    cells, used = [], {}
    for path in paths:
        method = overrides.get(path)
        metadata = path / "quantization_simulation.json"
        if method is None and metadata.is_file():
            declared = json.loads(metadata.read_text())
            if not isinstance(declared, dict) or not isinstance(declared.get("method"), str):
                raise ValueError(f"{metadata}: requires a string method")
            method = declared["method"]
        if method is None:
            name = path.name
            label = re.sub(r"^Qwen3-1\.7B-", "", name, flags=re.IGNORECASE)
            known = ("base", "AWQ", "GPTQ", "SmoothQuant", "HQQ", "QuaRot",
                     "SpinQuant", "FlatQuant", "RTN", "GPTQModel", "BNB", "FP16", "BF16")
            method = "base" if name.lower() == "qwen3-1.7b" else next(
                (m for m in known if re.fullmatch(re.escape(m) + r"(?:[-_].*)?", label, re.IGNORECASE)),
                name)
        method = safe_component(method)
        # Treat case-only labels as collisions even on case-sensitive filesystems.
        if method.casefold() in used:
            raise ValueError(f"Output method collision: {path} and {used[method.casefold()]} "
                             f"resolve to {method!r}; use distinct model_methods overrides")
        used[method.casefold()] = path
        for task in (config.tasks if config.mode == "quality" else ("fixed_shape",)):
            for condition in config.conditions:
                cells.append(dict(model=str(path), method=method, task=task, condition=condition))
    return cells


def response_path(cell):
    return Path(*(safe_component(cell[k]) for k in ("method", "task", "condition"))) / "responses.jsonl"


@contextmanager
def response_streams(out, cells):
    """Exclusive per-condition streams; no root copy or append/resume behavior."""
    with ExitStack() as stack:
        streams = {}
        for cell in cells:
            path = out / response_path(cell)
            path.parent.mkdir(parents=True, exist_ok=True)
            streams[cell["model"], cell["task"], cell["condition"]] = stack.enter_context(
                path.open("x", encoding="utf-8"))
        yield streams


def write_response(streams, row):
    stream = streams[row["model"], row["task"], row["condition"]]
    write_jsonl(stream, row)


def write_jsonl(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


def quality_plan(paths, cells, items, config):
    return [dict(cell, id=item["id"], seed=config.seed + index,
                 input_ref=f"checkpoint/{model_index}/item/{index}")
            for model_index, path in enumerate(paths)
            for index, item in enumerate(items)
            for cell in cells if cell["model"] == str(path) and cell["task"] == item["task"]]


@contextmanager
def shared_setup(manifest, stage, **coordinates):
    """Shared failures never become per-condition attempts or inference costs."""
    start, utc_start = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    try:
        yield
    except Exception as exc:
        manifest.setdefault("shared_setup_failures", []).append(dict(
            coordinates, stage=stage, utc_start=utc_start,
            utc_end=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - start,
            error_class=type(exc).__name__, error=str(exc)))
        raise


def execute_attempt(model, inputs, tokenizer, delimiter, row, config, journal=None, started=None):
    """Write start before generation, terminal evidence in the response only.

    An unmatched start after process death has unknown duration/outcome/token
    cost. Flush is userspace flush, not fsync; there is no recovery or resume.
    """
    quality = config.mode == "quality"
    telemetry = dict(stage="generation_setup", observed_generated_tokens=None,
                     generated_token_count_complete=False)
    if quality:
        start = time.perf_counter()
        row["attempt_start_utc"] = datetime.now(timezone.utc).isoformat()
        row.update(thinking_boundary_state="unavailable", think_delimiter_token_ids=delimiter,
                   think_delimiter_start=None, generated_thinking_tokens=None,
                   generated_final_tokens=None, excluded_delimiter_tokens=None,
                   excluded_terminal_eos_tokens=None, error_class=None, error_stage=None,
                   pre_generation_allocated_cuda_bytes=None, peak_increment_cuda_bytes=None)
        evidence = {k: row[k] for k in ("model", "method", "task", "condition", "id", "seed", "input_ref")}
        evidence.update(event="started", stage="generation_setup", utc_start=row["attempt_start_utc"])
        write_jsonl(journal, evidence)
        started.append(evidence)
    try:
        kwargs = dict(telemetry=telemetry) if quality else {}
        metrics, token_ids = generate_one(model, inputs, row["condition"], config, row["seed"],
                                         fixed=not quality, **kwargs)
        row.update(metrics)
        row["generated_token_ids"] = token_ids
        # Preserve </think> even if special; remove only a terminal stopping EOS.
        eos_stop = metrics["stop_reason"] == "eos"
        if quality:
            telemetry["stage"] = "thinking_boundary"
            row.update(thinking_boundary(token_ids, delimiter, config.thinking, eos_stop))
        telemetry["stage"] = "output_decode"
        answer_ids = token_ids[:-1] if eos_stop else token_ids
        row["answer"] = tokenizer.decode(answer_ids, skip_special_tokens=False)
        telemetry["stage"] = "scoring"
        row.update(score_answer(row["answer"], row["gold"], row["task"], config.thinking, row["budget_hit"])
                   if quality else dict(status="ok"))
    except Exception as exc:
        row.update(status="runtime_failure", error=f"{type(exc).__name__}: {exc}")
        if quality:
            row.update(error_class=type(exc).__name__, error_stage=telemetry["stage"])
    finally:
        if quality:
            telemetry.setdefault("cache_snapshots", [])
            telemetry["snapshot_coverage"] = snapshot_coverage(telemetry["cache_snapshots"], config.cache_snapshot_lengths)
            row.update({k: v for k, v in telemetry.items() if k != "stage"})
            row.update(attempt_end_utc=datetime.now(timezone.utc).isoformat(),
                       attempt_wall_seconds=time.perf_counter() - start,
                       terminal_stage=telemetry["stage"])
    return row


def run(config: EvalConfig):
    if not isinstance(config, EvalConfig):
        raise ValueError("config must be an EvalConfig instance")
    config.validate()
    # Set before lazy imports: all model/tokenizer/dataset resolution stays local.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    paths = checkpoint_paths(config)
    cells = output_cells(paths, config)  # Reject collisions before output or ML imports.
    out = (Path(config.output) if config.output is not None else
           Path(config.output_root) / (config.mode + "-" +
               datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    settings = dict(asdict(config), models=[str(p) for p in paths], output=str(out),
                    response_files=[dict(cell, raw_file=response_path(cell).as_posix()) for cell in cells])
    environment = dict(python=sys.version, platform=platform.platform())
    manifest = dict(state="running", settings=settings, environment=environment,
                    notes=["Generation timing excludes model load, tokenization, output text decoding and scoring.",
                           "E2E is instrumented HF generate; TTFT ends after first sampling; decode tok/s excludes first token.",
                           "CUDA synchronized at token boundaries; instrumentation overhead included. CPU uses wall time.",
                           "Peak allocated CUDA includes resident weights/inputs/temporaries; CPU peak is null.",
                           "Persistent KV covers all full-attention layers, excluding weights and transient dequantization.",
                           "Final sampled token is normally outside cache. Weight bytes count selected checkpoint files; loaded weight storage counts unique parameter storage.",
                           "Quality accuracy uses runtime-completed items, including invalid/missing answers and budget hits; conservative accuracy uses all attempted items.",
                           "Paired accuracy delta is KIVI minus native on completed pairs; paired coverage uses attempted item union.",
                           "Compression ratio is native/KIVI persistent KV bytes only for matching lengths and layer scopes.",
                           "Fixed-shape mode is synthetic work, not a quality score or a fused-kernel speedup claim."])
    if config.mode == "quality":
        manifest["notes"].extend([
            "plan.json lists all eligible coordinates/seeds before checkpoint setup. input_ref keys one exact post-template input_ids row in inputs.jsonl, shared by conditions and flushed before generation.",
            "attempts.jsonl contains flushed starts; responses contain terminals. An unmatched start has unknown outcome/duration/token cost, including after hard kill. Flush is not fsync; no resume.",
            "Attempt UTC/wall time includes condition setup, journal flush, generation, output decoding and scoring, including caught failures; shared setup failures have separate stage/coordinates/time in settings.",
            "observed_generated_tokens counts stopping-hook callbacks; null means no observation. Failure counts may be partial. Token cost per correct is null unless every started attempt has a complete token count; time cost requires every started attempt to have terminal timing.",
            "Quality snapshots read only shapes/dtypes at first stop callback (actual prefill) and configured absolute decode cache lengths. No skipped milestone is inferred; unobserved includes not reached or interrupted. Final payload is still measured separately.",
            "Persistent payload includes codes, scales, minima and K/V residuals, excluding Python metadata, allocator slack and transient tensors. Snapshot/read counters retain no tensors; metadata scans and synchronization add included generation overhead.",
            "Snapshot ratios require identical input_ref/seed/prompt length, phase, real layer lengths/indices and scope. Snapshot coverage includes partial failures independently of packed-history read evidence.",
            "Thinking counts use the first tokenizer round-tripped closing delimiter; exclude its IDs and one terminal stopping EOS. Whitespace/opening tags/interior special IDs count; unclosed/no_thinking/unavailable are distinct. Scoring retains its existing final-region rules.",
            "CUDA baseline is allocated memory immediately before generate; increment is peak minus baseline. CPU/unavailable CUDA telemetry is null.",
            "Summary pooled decode uses summed decode_steps/decode_seconds on jointly measured completed rows; latency p95 is nearest rank. Costs cover started condition attempts, not shared setup or planned-but-unstarted work; coverage and raw sums are explicit."])
    write_json(out / "settings.json", manifest)
    rows, planned, started = [], None, []
    try:
        # Resolve the entire quality selection before any checkpoint/input setup.
        with shared_setup(manifest, "dataset_setup"):
            items = load_items(config) if config.mode == "quality" else [
                dict(id=f"fixed_shape/{i}", task="fixed_shape", gold=None, subject=None)
                for i in range(config.repeats)]
        write_json(out / "items.json", items)
        if config.mode == "quality":
            planned = quality_plan(paths, cells, items, config)
            write_json(out / "plan.json", dict(cells=cells, eligible_attempts=planned))
            manifest.update(plan_file="plan.json", input_file="inputs.jsonl", journal_file="attempts.jsonl")
            write_json(out / "settings.json", manifest)
        with shared_setup(manifest, "runtime_setup"):
            import torch
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer
            environment.update(torch=torch.__version__, transformers=transformers.__version__,
                               cuda_runtime=torch.version.cuda)
            device = "cuda" if config.device == "auto" and torch.cuda.is_available() else config.device
            if device == "auto":
                device = "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA requested but unavailable")
            dtype_name = config.dtype if config.dtype != "auto" else ("bfloat16" if device == "cuda" else "float32")
            dtype = getattr(torch, dtype_name)
            environment.update(device=device, dtype=dtype_name,
                               device_name=torch.cuda.get_device_name(0) if device == "cuda" else platform.processor())
            settings.update(resolved_device=device, resolved_dtype=dtype_name)
        with response_streams(out, cells) as streams, ExitStack() as stack:
            input_stream = stack.enter_context((out / "inputs.jsonl").open("x", encoding="utf-8")) if config.mode == "quality" else None
            journal = stack.enter_context((out / "attempts.jsonl").open("x", encoding="utf-8")) if config.mode == "quality" else None
            for model_index, path in enumerate(paths):
                with shared_setup(manifest, "checkpoint_setup", model=str(path)):
                    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
                    weights = checkpoint_weights(path)
                    model = AutoModelForCausalLM.from_pretrained(
                        path, local_files_only=True, trust_remote_code=False, dtype=dtype,
                        attn_implementation=config.attention,
                        use_safetensors=weights["weight_format"] == "safetensors").to(device).eval()
                    if type(model).__name__ != "Qwen3ForCausalLM" or model.config._attn_implementation != config.attention:
                        raise RuntimeError("Requested Qwen3 backend was not honored")
                    loaded_weight_storage_bytes = sum({(p.device, p.untyped_storage().data_ptr()): p.untyped_storage().nbytes()
                                        for p in model.parameters()}.values())
                    limit = int(model.config.max_position_embeddings)
                    model_info = dict(path=str(path), **weights,
                                      loaded_weight_storage_bytes=loaded_weight_storage_bytes,
                                      context_limit=limit, config=model.config.to_dict(),
                                      tokenizer_class=type(tokenizer).__name__)
                    delimiter = thinking_delimiter(tokenizer) if config.mode == "quality" else None
                    if config.mode == "quality":
                        model_info["think_delimiter_token_ids"] = delimiter
                    manifest.setdefault("models", []).append(model_info)
                    write_json(out / "settings.json", manifest)
                    method = next(cell["method"] for cell in cells if cell["model"] == str(path))
                for index, item in enumerate(items):
                    input_ref = f"checkpoint/{model_index}/item/{index}"
                    with shared_setup(manifest, "input_setup", model=str(path), id=item["id"],
                                      task=item["task"], input_ref=input_ref):
                        if config.mode == "quality":
                            prompt = tokenizer.apply_chat_template(
                                [{"role": "user", "content": item["prompt"]}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=config.thinking)
                            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
                            budget = config.max_new_tokens
                        else:
                            tokens = tokenizer.encode("Explain a simple arithmetic problem.", add_special_tokens=False)
                            if not tokens:
                                raise ValueError("Tokenizer produced an empty performance prompt")
                            tokens = (tokens * ((config.prompt_tokens + len(tokens) - 1) // len(tokens)))[:config.prompt_tokens]
                            ids = torch.tensor([tokens], device=device)
                            inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
                            budget = config.decode_tokens
                        if config.mode == "quality":
                            write_jsonl(input_stream, dict(input_ref=input_ref, model=str(path),
                                id=item["id"], task=item["task"],
                                input_ids=inputs["input_ids"][0].tolist()))
                        if inputs["input_ids"].shape[1] + budget > limit:
                            raise ValueError(f"{item['id']}: prompt + generation budget exceeds context {limit}")
                    # Seed once per paired item/condition; reuse identical tokenized prompt.
                    seed = config.seed + index
                    if config.mode == "performance" and index == 0:
                        # Warm both conditions before recording either measured cell.
                        for _ in range(config.warmup_count):
                            for condition in config.conditions:
                                generate_one(model, inputs, condition, config, seed, fixed=True)
                    for condition in config.conditions:
                        row = dict(model=str(path), method=method, condition=condition, id=item["id"], task=item["task"],
                                   subject=item["subject"], gold=item["gold"], seed=seed, weight_bytes=weights["weight_bytes"],
                                   loaded_weight_storage_bytes=loaded_weight_storage_bytes,
                                   pred=None, correct=False, answer=None,
                                   prompt_tokens=inputs["input_ids"].shape[1], generated_tokens=None,
                                   cache_seq_length=None, persistent_kv_bytes=None,
                                   generation_seconds=None, ttft_seconds=None,
                                   decode_tokens_per_second=None, peak_allocated_cuda_bytes=None)
                        if config.mode == "quality":
                            row["input_ref"] = input_ref
                        execute_attempt(model, inputs, tokenizer, delimiter, row, config, journal, started)
                        # Large raw text/IDs live only in the flushed response line.
                        write_response(streams, row)
                        rows.append({k: v for k, v in row.items() if k not in ("answer", "generated_token_ids")})
                        print(f"{path.name} {condition} {item['id']}: {row['status']}", flush=True)
                del model, tokenizer
        failed = any(r["status"] == "runtime_failure" for r in rows)
        manifest["state"] = "partial_failure" if failed else "complete"
        write_json(out / "summary.json", dict(state=manifest["state"], cells=summarize(rows, cells, planned if config.mode == "quality" else None,
                                                             started if config.mode == "quality" else None),
                                             memory_pairs=memory_pairs(rows), accuracy_pairs=accuracy_pairs(rows),
                                             snapshot_pairs=snapshot_pairs(rows)))
        return 1 if failed else 0
    except Exception as exc:
        manifest.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(out / "summary.json", dict(state="failed", error=manifest["error"],
                                             cells=summarize(rows, cells, planned if config.mode == "quality" else None,
                                                             started if config.mode == "quality" else None), memory_pairs=memory_pairs(rows), accuracy_pairs=accuracy_pairs(rows),
                                             snapshot_pairs=snapshot_pairs(rows)))
        print(manifest["error"], file=sys.stderr)
        return 1
    finally:
        write_json(out / "settings.json", manifest)
        print(f"Results: {out}")


def main():
    # Any legacy flag (including help) must fail before configuration or a run.
    if sys.argv[1:]:
        print("Command-line arguments are no longer supported; edit EvalConfig in config.py "
              "or call run(EvalConfig(...)).", file=sys.stderr)
        return 2
    try:
        return run(EvalConfig())
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
