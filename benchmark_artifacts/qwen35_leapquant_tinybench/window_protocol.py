"""Shared provenance and validation for the H100 LeapQuant window comparison."""
import os

import run_eval as runner
from aggregate import require


BASELINE_RUN = "h100-official-20261129"
BASELINE_HASH = "7e6ece0f3e2a8f9d0fe82309aba8ff582bc1794b2c7f825b6491ceed466ec9d1"
MODE = "leap8"
WINDOWS = (32, 64)
BENCHMARKS = tuple(runner.BENCHMARKS)
SMOKE_ROWS = 2
MATCHED_SETTINGS = (
    "weight_dtype", "thinking", "context_tokens", "sampling", "seed_base", "eos_token_ids",
    "batch_size", "framework", "tf32", "gpu", "throughput_unit", "versions", "benchmark",
    "state_mode", "dataset_revision", "questions_sha256", "prompt_instruction", "batch_indices",
)


def run_id():
    value = os.environ["LEAP_RUN_ID"]
    require(bool(value) and value != BASELINE_RUN, "Set a new LEAP_RUN_ID for the window sweep")
    return value


def read_baseline():
    path = runner.ROOT / "baseline-comparison.json"
    require(runner.sha256(path) == BASELINE_HASH, "Baseline comparison digest mismatch")
    baseline = runner.read_json(path)
    require(baseline["complete"] is True, "Incomplete baseline comparison")
    for benchmark in BENCHMARKS:
        for mode in ("fp32", "bf16", MODE):
            item = baseline["benchmarks"][benchmark][mode]
            require(item["n"] == 100 and item["slurm_job_ids"] == [BASELINE_RUN],
                    f"Unexpected baseline provenance for {benchmark}/{mode}")
            if mode == MODE:
                require(len(item["observed_state"]) == 7 and
                        all(state["window"] == 16 for state in item["observed_state"]),
                        "Expected a complete window-16 baseline")
    return baseline


def check_config(config, baseline, window, job):
    require(config["window"] == window and config["run_id"] == job,
            f"Wrong window or run: {config['benchmark']}/w{window}")
    for field in ("model", "model_revision"):
        require(config["model"][field] == baseline["model"][field], f"Changed model {field}")
    for field in MATCHED_SETTINGS:
        require(config[field] == baseline[field], f"Changed protocol field {field} for {config['benchmark']}")


def check_state(state, window, rows, expected_bytes, *, smoke=False):
    runner.verify_state(state, MODE, smoke=smoke)
    require(state["window"] == window and state["batch_size"] == rows and state["compensators"] == 4,
            "Unexpected LeapQuant window, batch size, or compensator rank")
    require(state["correction_buffer_bytes"] == expected_bytes > 0,
            f"Unexpected FP32 correction buffer size for w{window}")
    expected_boundaries = state["linear_layers"] * (1 + state["decode_steps"] // window)
    require(state["quantization_boundaries"] == expected_boundaries,
            f"Unexpected number of compressed boundaries for w{window}")
    if smoke:
        require(state["decode_steps"] >= window, f"Smoke did not reach the first w{window} decode flush")


def cell_dir(results, benchmark, window):
    return results / benchmark / f"w{window}" / MODE
