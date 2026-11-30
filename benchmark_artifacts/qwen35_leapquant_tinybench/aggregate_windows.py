#!/usr/bin/env python3
"""Combine four completed window-sweep cells with the verified H100 baselines."""
import argparse
from pathlib import Path

import run_eval as runner
from aggregate import checkpoint_count, require, verify_cell, write_json
from window_protocol import BASELINE_RUN, BENCHMARKS, MODE, SMOKE_ROWS, WINDOWS, cell_dir, check_config, check_state, read_baseline, run_id


def metrics(row, source, window):
    return {
        "source": source, "window": window, "n": row["n"], "correct": row["correct"],
        "accuracy": row["accuracy"], "output_tokens_per_second": row["output_tokens_per_second"],
        "peak_gpu_allocated_gib": row["peak_gpu_allocated_gib"],
        "total_output_tokens": row["total_output_tokens"], "generation_seconds": row["generation_seconds"],
    }


def collect(results, baseline, job):
    report = {
        "run_id": job, "baseline_run_id": BASELINE_RUN, "new_examples": 400, "completed_examples": 0,
        "metrics": {key: baseline["definitions"][key]
                    for key in ("accuracy", "output_throughput", "peak_gpu_allocated")},
        "benchmarks": {}, "incomplete": {}, "verification_errors": {},
    }
    smoke_file = results / "smoke.json"
    smoke = runner.read_json(smoke_file) if smoke_file.is_file() else None
    for bench in BENCHMARKS:
        original = baseline["benchmarks"][bench]
        values = report["benchmarks"][bench] = {
            "fp32": metrics(original["fp32"], "reused", None),
            "bf16": metrics(original["bf16"], "reused", None),
            "leap8-w16": metrics(original[MODE], "reused", 16),
        }
        for window in WINDOWS:
            cell = cell_dir(results, bench, window)
            name = f"{bench}/w{window}"
            try:
                done = checkpoint_count(cell)
                report["completed_examples"] += done
                if not (cell / "summary.json").is_file():
                    report["incomplete"][name] = done
                    continue
                row = verify_cell(cell, bench, MODE)
                require(done == 100 and row["slurm_job_ids"] == [job], f"Wrong checkpoint provenance for {name}")
                config = row["run_config"]
                check_config(config, original[MODE]["run_config"], window, job)
                require(smoke is not None and smoke["passed"] is True and smoke["run_id"] == job and
                        smoke["implementation"] == config["implementation"], "Missing matching smoke receipt")
                smoke_state = smoke["windows"][str(window)]["state"]
                count = smoke_state["correction_buffer_bytes"]
                check_state(smoke_state, window, SMOKE_ROWS, count, smoke=True)
                states, batches = row["observed_state"], config["batch_indices"]
                require(len(states) == len(batches), "Incomplete state telemetry")
                for state, batch in zip(states, batches):
                    check_state(state, window, len(batch), count * len(batch) // SMOKE_ROWS)
                values[f"leap8-w{window}"] = metrics(row, "measured", window)
            except (AssertionError, KeyError, TypeError, ValueError, OSError) as error:
                report["verification_errors"][name] = f"{type(error).__name__}: {error}"
    report["complete"] = not report["incomplete"] and not report["verification_errors"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=runner.RESULTS)
    parser.add_argument("--partial", action="store_true", help="show current checkpoint counts")
    parser.add_argument("--write", action="store_true", help="save a verified complete comparison.json")
    args = parser.parse_args()
    report = collect(args.results, read_baseline(), run_id())
    print(f"CHECKPOINTS {report['completed_examples']}/{report['new_examples']}", flush=True)
    print(f"complete={report['complete']}", flush=True)
    for bench, rows in report["benchmarks"].items():
        for mode, row in rows.items():
            print(f"{bench}/{mode} {row['correct']}/{row['n']} "
                  f"{row['output_tokens_per_second']:.1f} token/s "
                  f"{row['peak_gpu_allocated_gib']:.2f} GiB ({row['source']})")
    for name, done in report["incomplete"].items():
        print(f"{name} {done}/100 checkpointed")
    for name, message in report["verification_errors"].items():
        print(f"{name} verification failed: {message}")
    if args.write and report["complete"]:
        write_json(args.results / "comparison.json", report)
    if report["verification_errors"] or (not report["complete"] and (args.write or not args.partial)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
