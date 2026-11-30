#!/usr/bin/env python3
"""Validate and combine the official-sampling full benchmark run's completed cells."""
import argparse
import json
import math
import re
from pathlib import Path

from diagnostic_metrics import LOOP_RULE, loop_evidence, summarize


BENCHMARKS = ("tinyMMLU", "tinyGSM8k")
MODES = ("fp32", "bf16", "leap8", "leap6", "leap4")
N = 100
BATCH_FILE = re.compile(r"batch-\d+\.json")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    tmp = path.with_suffix(".next")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def verify_cell(cell, benchmark, arm, require_official=True):
    summary = read_json(cell / "summary.json")
    rows = read_json(cell / "graded_predictions.json")
    require(summary["benchmark"] == benchmark and summary["arm"] == arm,
            "Cell identity does not match its directory")
    require(isinstance(rows, list) and len(rows) == N and
            all(type(r["index"]) is int for r in rows) and sorted(r["index"] for r in rows) == list(range(N)),
            "Expected all 100 distinct row IDs 0–99")
    for row in rows:
        require(type(row["correct"]) is bool and type(row["unextracted"]) is bool and
                row["finish_reason"] in ("stop", "length") and isinstance(row["text"], str) and
                type(row["output_tokens"]) is int and row["output_tokens"] > 0,
                f"Invalid row {row['index']}")
        actual_loop = loop_evidence(row["text"])
        if "loop" in row:
            require(row["loop"] == actual_loop, f"Loop evidence mismatch at index {row['index']}")
        row["loop"] = actual_loop
        row["think_closed"] = "</think>" in row["text"]

    stats = summarize(rows)
    tokens = sum(r["output_tokens"] for r in rows)
    errors = sum(r.get("grading_error") is not None for r in rows)
    for key, expected in (("total", N), ("correct", stats["correct"]), ("length_capped", stats["capped"]),
                          ("unextracted", N - stats["extracted"]), ("total_output_tokens", tokens),
                          ("grading_errors", errors)):
        require(summary[key] == expected, f"Summary {key} does not agree with verified predictions")
    require(math.isclose(summary["accuracy"], stats["correct_rate"], abs_tol=1e-12),
            "Summary accuracy does not agree with verified predictions")
    seconds = summary["generation_seconds"]
    peak = summary["peak_gpu_allocated_bytes"]
    require(math.isfinite(seconds) and seconds > 0, "Nonpositive/nonfinite generation time")
    require(type(peak) is int and peak > 0, "Missing GPU peak allocation")
    require(math.isclose(summary["output_tokens_per_second"], tokens / seconds, rel_tol=1e-9),
            "Summary throughput does not match tokens / generation seconds")

    settings = summary["run_config"]
    if require_official:
        require(settings["thinking"] is True and settings["context_tokens"] == 16384 and
                settings["weight_dtype"] == "bfloat16",
                "Reasoning, context, or base model dtype differs from the agreed protocol")
        expected = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                    "min_p": 0.0, "repetition_penalty": 1.0}
        require(all(settings["sampling"].get(k) == v for k, v in expected.items()),
                "Sampling configuration is not the agreed official setting")
        presence = settings["sampling"].get("presence_penalty", settings.get("presence_penalty"))
        require(presence == 1.5, "Official presence penalty is missing")

    return {
        **stats, "total": N, "accuracy": stats["correct_rate"],
        "output_tokens_per_second": tokens / seconds, "generation_seconds": seconds,
        "total_output_tokens": tokens, "peak_gpu_allocated_bytes": peak,
        "peak_gpu_allocated_gib": peak / (2 ** 30),
        "grading_errors": errors, "observed_state": summary.get("observed_state"),
        "slurm_job_ids": summary.get("slurm_job_ids", []),
        "run_config": settings,
    }


def checkpoint_count(cell):
    """Ignore temp files; workers publish each finished batch via atomic rename."""
    done = set()
    for path in sorted(cell.glob("batch-*.json")):
        if not BATCH_FILE.fullmatch(path.name):
            continue
        rows = read_json(path)["predictions"]
        indices = [r["index"] for r in rows]
        require(all(type(i) is int and 0 <= i < N for i in indices),
                f"Invalid question index in {path.name}")
        require(len(set(indices)) == len(indices) and not done.intersection(indices),
                f"Duplicate checkpoint question IDs in {path.name}")
        done.update(indices)
    return len(done)


def collect(results):
    report = {
        "complete": False,
        "loop_rule": LOOP_RULE,
        "definitions": {
            "accuracy": "Correct answers divided by 100.",
            "output_throughput": "Generated tokens (EOS included when present) divided by the sum of full batch generation wall times.",
            "peak_gpu_allocated": "Maximum torch CUDA allocated memory during generation across batches in this cell, on its assigned GPU.",
            "truncation": "No EOS before the combined prompt plus output 16,384 token budget.",
            "extraction": "An answer extracted by the unchanged benchmark grader divided by 100; extraction does not establish correctness.",
        },
        "benchmarks": {b: {} for b in BENCHMARKS},
        "incomplete": {},
        "verification_errors": {},
    }
    for benchmark in BENCHMARKS:
        for arm in MODES:
            cell = results / benchmark / arm
            name = f"{benchmark}/{arm}"
            try:
                # summary.json is the last atomically published cell artifact.
                # During aggregation --partial can see all batches but no summary.
                if (cell / "summary.json").is_file():
                    report["benchmarks"][benchmark][arm] = verify_cell(cell, benchmark, arm)
                else:
                    report["incomplete"][name] = checkpoint_count(cell)
            except (AssertionError, KeyError, TypeError, ValueError, OSError) as exc:
                report["verification_errors"][name] = f"{type(exc).__name__}: {exc}"
    report["complete"] = not report["incomplete"] and not report["verification_errors"]
    return report


def compact(report):
    print("complete=" + str(report["complete"]))
    for benchmark, arms in report["benchmarks"].items():
        for arm, s in arms.items():
            print(f"{benchmark}/{arm}: accuracy {s['correct']}/{s['n']}, "
                  f"{s['output_tokens_per_second']:.1f} token/s, peak {s['peak_gpu_allocated_gib']:.2f} GiB, "
                  f"loop {s['loop']}/{s['n']}, capped {s['capped']}/{s['n']}, extracted {s['extracted']}/{s['n']}")
    for name, done in report["incomplete"].items():
        print(f"{name}: {done}/{N} generated; not verified complete")
    for name, error in report["verification_errors"].items():
        print(f"{name}: {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--partial", action="store_true", help="allow incomplete sets; print completed cells")
    parser.add_argument("--write", action="store_true", help="save a validated complete comparison.json")
    options = parser.parse_args()
    report = collect(options.results)
    compact(report)
    if report["complete"] and options.write:
        write_json(options.results / "comparison.json", report)
    if report["verification_errors"] or (not report["complete"] and (options.write or not options.partial)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
