#!/usr/bin/env python3
"""Stage the pinned Qwen checkpoint and byte-identical five-shot inputs."""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SHARD = "model.safetensors-00001-of-00001.safetensors"
SHARD_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
BENCHMARKS = {
    "tinyMMLU": {
        "revision": "cd6a8ee9e1e6f3f18f683535f6c096c386a85da3",
        "config": "all",
        "splits": {
            "test": "256f81ffdd6e64699df096c02afafba33626bfca08baed484c275e351993f317",
            "dev": "87629a6995d828916778a06697a0faf095065c9bd2f931a7d2d4abfe83881ee9",
        },
        "questions_sha256": "e2f48deca208695c28d27bd548159209f40fa2f0ff67e55cb24b571428840762",
    },
    "tinyGSM8k": {
        "revision": "b870449ed96ee3e308748b550908332450ec4098",
        "config": "main",
        "splits": {"test": "07c2857ce7f4f4cf123066fede0f52f2aab7458c0c9bae3293c3f656a9eac53c"},
        "questions_sha256": "3dea2e3483bb3c6b96bffbd44afbd1656dc07e85f295938965560f870ef0e979",
    },
}


def verify_file(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def write_json(path, data):
    atomic_write(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def mmlu_questions(test, dev):
    by_subject = defaultdict(list)
    for row in dev:
        by_subject[row["subject"]].append({key: row[key] for key in ("question", "choices", "answer")})
    return [
        {
            "index": index, "request_id": f"tinyMMLU:{index}",
            "subject": row["subject"], "question": row["question"],
            "choices": row["choices"], "answer": row["answer"],
            "input_formatted": row["input_formatted"], "prompt": row["input_formatted"],
            "dev_examples": by_subject[row["subject"]],
        }
        for index, row in enumerate(test)
    ]


def gsm_questions(test):
    questions = []
    for index, row in enumerate(test):
        reference = row["answer"]
        _, delimiter, tail = reference.rpartition("####")
        answer = tail.strip().replace(",", "")
        if not delimiter or not re.fullmatch(r"-?\d+(?:\.\d+)?", answer):
            raise ValueError(f"Invalid tinyGSM8k reference at index {index}")
        questions.append({
            "index": index, "request_id": f"tinyGSM8k:{index}",
            "question": row["question"], "answer": answer, "reference_answer": reference,
            "input_formatted": row["input_formatted"], "prompt": row["input_formatted"],
        })
    return questions


def stage_benchmark(name, settings, assets, parquet_dir=None):
    import pyarrow.parquet as parquet

    dataset = f"tinyBenchmarks/{name}"
    config = settings["config"]
    revision = settings["revision"]
    tables, source_files = {}, {}
    for split, expected in settings["splits"].items():
        filename = f"{config}/{split}-00000-of-00001.parquet"
        if parquet_dir is None:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(dataset, filename, repo_type="dataset", revision=revision))
        else:
            path = parquet_dir / name / filename
        verify_file(path, expected)
        tables[split] = parquet.read_table(path).to_pylist()
        source_files[split] = {"path": filename, "sha256": expected}

    test = tables["test"]
    questions = mmlu_questions(test, tables["dev"]) if name == "tinyMMLU" else gsm_questions(test)
    data = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in questions).encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    if len(questions) != 100 or digest != settings["questions_sha256"]:
        raise ValueError(f"Prepared {name} inputs do not match the measured run: {digest}")
    destination = assets / name
    atomic_write(destination / "questions.jsonl", data)
    write_json(destination / "manifest.json", {
        "dataset": dataset,
        "dataset_revision": revision,
        "dataset_config": config,
        "split": "test",
        "n_examples": len(questions),
        "num_fewshot": 5,
        "dataset_files": source_files,
        "questions_sha256": digest,
    })
    print(f"Verified {name}: {len(questions)} examples, SHA-256 {digest}")


def stage_model(assets, model_dir=None):
    if model_dir is None:
        from huggingface_hub import snapshot_download

        model_dir = Path(snapshot_download(MODEL, revision=MODEL_REVISION, allow_patterns=[
            SHARD, "model.safetensors.index.json", "config.json", "tokenizer*.json",
            "merges.txt", "vocab.json", "chat_template.jinja", "*preprocessor_config.json",
        ]))
    model_dir = model_dir.resolve(strict=True)
    if model_dir.name != MODEL_REVISION:
        raise ValueError(f"Expected a snapshot directory named {MODEL_REVISION}")
    verify_file(model_dir / SHARD, SHARD_SHA256)
    write_json(assets / "model.json", {
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "model_dir": str(model_dir),
    })
    print(f"Verified {MODEL} at {MODEL_REVISION}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="use an existing pinned snapshot instead of downloading")
    parser.add_argument("--parquet-dir", type=Path, metavar="DIR",
                        help="read offline inputs at DIR/<benchmark>/<config>/<split>-00000-of-00001.parquet")
    args = parser.parse_args()
    assets = ROOT / "assets"
    for name, settings in BENCHMARKS.items():
        stage_benchmark(name, settings, assets, args.parquet_dir)
    stage_model(assets, args.model_dir)


if __name__ == "__main__":
    main()
