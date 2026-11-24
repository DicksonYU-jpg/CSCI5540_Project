"""Dependency-free scoring/schema checks: python -B -S -m unittest discover -s tests -p test_evaluator.py."""
import json
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from config import EvalConfig
import evaluator
from evaluator import (accuracy_pairs, adapt_item, checkpoint_weights, generation_token_ids,
                       memory_pairs, normalize_number, score_answer, summarize)


class EvaluatorTests(unittest.TestCase):
    def test_config_overrides_validation_and_legacy_arguments(self):
        defaults = EvalConfig()
        self.assertEqual((defaults.model_paths, defaults.models_dir, defaults.limit_num_questions,
                          defaults.tasks, defaults.conditions, defaults.warmup_count),
                         ((), "./model", None, ("tinyMMLU", "tinyGSM8k"), ("native", "kivi"), 1))
        config = replace(defaults, model_paths=("./prepared",), output="./results",
                         dataset_dir="./datasets", mode="performance", limit_num_questions=None,
                         conditions=("kivi",), thinking=False, greedy=True,
                         device="cpu", dtype="float32", attention="sdpa",
                         key_bits=4, value_bits=4, warmup_count=0)
        settings = json.loads(json.dumps(asdict(config)))
        self.assertEqual(settings["model_paths"], ["./prepared"])
        self.assertIsNone(settings["limit_num_questions"])
        self.assertEqual(settings["warmup_count"], 0)
        self.assertIsNone(defaults.limit_num_questions)
        for overrides in (
            dict(model_paths="./model"), dict(model_paths=("",)),
            dict(model_paths=("same", "same")), dict(models_dir=""),
            dict(output=3), dict(dataset_dir=" "), dict(mode="other"),
            dict(tasks=()), dict(tasks=("tinyMMLU", "tinyMMLU")),
            dict(tasks=("unknown",)), dict(conditions=("other",)),
            dict(conditions=("native", "native")), dict(device="mps"),
            dict(dtype="float64"), dict(attention="flash"),
            dict(thinking=1), dict(greedy="false"), dict(limit_num_questions=0),
            dict(limit_num_questions=True), dict(offset=-1), dict(seed=-1),
            dict(max_new_tokens=0), dict(temperature=float("inf")),
            dict(temperature=0), dict(top_p=float("nan")), dict(top_p=1.1),
            dict(top_k=-1), dict(min_p=-.1), dict(key_bits=3),
            dict(value_bits=True), dict(group_size=0), dict(residual_length=33),
            dict(prompt_tokens=0), dict(decode_tokens=0), dict(repeats=0),
            dict(warmup_count=-1), dict(warmup_count=1.5),
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                replace(defaults, **overrides)

        # Revalidate even a corrupted object before filesystem/ML/output effects.
        invalid = replace(defaults)
        object.__setattr__(invalid, "limit_num_questions", 0)
        stdout, stderr = StringIO(), StringIO()
        with patch("evaluator.checkpoint_paths") as checkpoints, \
                patch("builtins.__import__", side_effect=AssertionError("unexpected import")), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            with self.assertRaises(ValueError):
                evaluator.run(invalid)
            checkpoints.assert_not_called()
        self.assertEqual((stdout.getvalue(), stderr.getvalue()), ("", ""))
        with patch("evaluator.run", return_value=0) as run:
            with patch("sys.argv", ["evaluator.py"]):
                self.assertEqual(evaluator.main(), 0)
            run.assert_called_once_with(defaults)
            run.reset_mock()
            for argument in ("--model", "--help", "--no-thinking", "unexpected"):
                with patch("sys.argv", ["evaluator.py", argument]), redirect_stderr(StringIO()):
                    self.assertEqual(evaluator.main(), 2)
            run.assert_not_called()

    def test_question_selection_per_benchmark(self):
        class Dataset(list):
            column_names = ("question", "answer", "subject", "choices")

        datasets = {
            "tinyMMLU": Dataset(dict(question=f"Question {i}?", answer=0,
                                     subject="math", choices=["a", "b", "c", "d"])
                                for i in range(5)),
            "tinyGSM8k": Dataset(dict(question=f"Question {i}?", answer="#### 1")
                                 for i in range(4)),
        }
        fake = SimpleNamespace(DownloadConfig=lambda **kw: None,
                               load_dataset=lambda name, *args, **kw: datasets[name.split("/")[-1]],
                               load_from_disk=lambda path: {"test": datasets[Path(path).name]})
        for dataset_dir in (None, "./datasets"):
            for count in (None, 1, 2, 10):
                with self.subTest(dataset_dir=dataset_dir, count=count), \
                        patch.dict("sys.modules", {"datasets": fake}):
                    config = EvalConfig(dataset_dir=dataset_dir, offset=1,
                                        limit_num_questions=count)
                    items = evaluator.load_items(config)
                    expected = [f"{task}/test/{i}" for task, data in datasets.items()
                                for i in range(1, len(data) if count is None
                                               else min(len(data), 1 + count))]
                    self.assertEqual([item["id"] for item in items], expected)
        with patch.dict("sys.modules", {"datasets": fake}):
            with self.assertRaisesRegex(ValueError, "selection contains no test items"):
                evaluator.load_items(EvalConfig(offset=5))

    def test_response_layout_round_trip_and_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "Qwen3-1.7B-AWQ", root / "custom-checkpoint"]
            paths[1].mkdir()
            (paths[1] / "quantization_simulation.json").write_text('{"method": "GPTQ"}')
            config = EvalConfig()
            self.assertEqual(config.output_root, "./output")
            cells = evaluator.output_cells(paths, config)
            out = root / "run"
            out.mkdir()
            locations = [dict(c, raw_file=evaluator.response_path(c).as_posix()) for c in cells]
            evaluator.write_json(out / "settings.json", dict(response_files=locations))
            items = [dict(id=task + "/0", task=task, prompt="Question?", gold="B")
                     for task in config.tasks]
            evaluator.write_json(out / "items.json", items)
            rows = []
            with evaluator.response_streams(out, cells) as streams:
                for cell, location in zip(cells, locations):
                    for failed in (False, True):
                        row = dict(cell, id=str(failed), weight_bytes=100,
                                   status="runtime_failure" if failed else "ok",
                                   answer=None if failed else "</think>\nFinal answer: B",
                                   generated_token_ids=[] if failed else [1, 2],
                                   pred=None if failed else "B", correct=not failed,
                                   generation_seconds=None if failed else 0.25,
                                   error="RuntimeError: example" if failed else None)
                        evaluator.write_response(streams, row)
                        rows.append(row)
                    # Read while streams are open to verify flushing, including failures.
                    payload = [json.loads(line) for line in
                               (out / location["raw_file"]).read_text().splitlines()]
                    self.assertEqual(payload, rows[-2:])
                    self.assertEqual(location["raw_file"],
                                     f"{cell['method']}/{cell['task']}/{cell['condition']}/responses.jsonl")
            evaluator.write_json(out / "summary.json", dict(cells=summarize(rows, cells),
                                 accuracy_pairs=accuracy_pairs(rows), memory_pairs=memory_pairs(rows)))
            self.assertEqual(len(list(out.rglob("responses.jsonl"))), 8)
            self.assertFalse((out / "items.jsonl").exists())
            self.assertFalse((out / "responses.jsonl").exists())
            self.assertEqual(json.loads((out / "items.json").read_text()), items)
            self.assertEqual(json.loads((out / "settings.json").read_text())["response_files"], locations)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(len(summary["accuracy_pairs"]), 4)
            self.assertTrue(all(c["measured_metrics"]["generation_seconds"]["mean"] == .25
                                for c in summary["cells"]))
            fixed = evaluator.output_cells(paths, replace(config, mode="performance"))
            self.assertTrue(all("/fixed_shape/" in evaluator.response_path(c).as_posix() for c in fixed))
            with self.assertRaisesRegex(ValueError, "collision"):
                evaluator.output_cells([paths[0], root / "other" / paths[0].name], config)
            with self.assertRaisesRegex(ValueError, "collision"):
                evaluator.output_cells([paths[0], root / "Qwen3-1.7B-AWQ-4bit"], config)
            for label in ("../escape", "/absolute", "a/b", "a\\b", ".", ".."):
                with self.subTest(label=label), self.assertRaises(ValueError):
                    evaluator.output_cells(paths, replace(config, model_methods=((str(paths[0]), label),)))
            override = replace(config, model_methods=((str(paths[1]), "SmoothQuant"),))
            self.assertEqual(evaluator.output_cells(paths, override)[-1]["method"], "SmoothQuant")
            self.assertEqual(evaluator.output_cells([root / "unknown"], config)[0]["method"], "unknown")
            self.assertEqual(evaluator.output_cells([root / "Qwen3-1.7B"], config)[0]["method"], "base")

    def test_choice_uses_only_closed_thinking_final_region(self):
        score = lambda text, **kw: score_answer(text, "B", "tinyMMLU", **kw)
        self.assertTrue(score("<think>Final answer: A\n</think>\nFinal answer: B")["correct"])
        self.assertEqual(score("<think>Final answer: B")["status"], "no_final")
        self.assertFalse(score("<think>B</think>\nFinal answer: B or C")["correct"])
        self.assertFalse(score("</think>\nFinal answer: A\nFinal answer: B")["correct"])
        self.assertFalse(score("</think>\nFinal answer: B\nExtra prose")["correct"])
        self.assertTrue(score("Final answer: B", thinking=False)["correct"])
        model = SimpleNamespace(config=SimpleNamespace(eos_token_id=151645, pad_token_id=None),
                                generation_config=SimpleNamespace(eos_token_id=[151645, 151643],
                                                                  pad_token_id=151643))
        self.assertEqual(generation_token_ids(model),
                         dict(eos_token_id=[151645, 151643], pad_token_id=151643))
        self.assertEqual(generation_token_ids(model, fixed=True),
                         dict(eos_token_id=None, pad_token_id=151643))
        model.generation_config.pad_token_id = None
        self.assertEqual(generation_token_ids(model)["pad_token_id"], 151645)
        model.config.pad_token_id = 0
        self.assertEqual(generation_token_ids(model)["pad_token_id"], 0)
        model.generation_config.eos_token_id = None
        self.assertEqual(generation_token_ids(model)["eos_token_id"], 151645)
        del model.generation_config
        self.assertEqual(generation_token_ids(model)["eos_token_id"], 151645)

    def test_numeric_exact_budget_and_failure_denominator(self):
        self.assertEqual(normalize_number("-1,234.500"), normalize_number("-1234.5"))
        self.assertIsNone(normalize_number("12,34"))
        self.assertTrue(score_answer("</think>\nFinal answer: 1.20e3", "1,200", "tinyGSM8k")["correct"])
        self.assertFalse(score_answer("</think>\nFinal answer: 1.0000001", "1", "tinyGSM8k")["correct"])
        self.assertFalse(score_answer("</think>\nFinal answer: 12 dollars", "12", "tinyGSM8k")["correct"])
        hit = score_answer("still thinking", "12", "tinyGSM8k", budget_hit=True)
        self.assertEqual(hit["status"], "no_final")
        self.assertTrue(hit["budget_hit"])
        parsed_hit = score_answer("</think>\nFinal answer: 12", "12", "tinyGSM8k", budget_hit=True)
        self.assertEqual(parsed_hit["status"], "ok")
        self.assertTrue(parsed_hit["correct"])
        cell = dict(model="local", task="tinyGSM8k", condition="kivi")
        rows = [dict(cell, weight_bytes=100, **scored) for scored in [
            score_answer("</think>\nFinal answer: 12", "12", "tinyGSM8k"), hit,
            dict(status="runtime_failure", correct=False, pred=None)]]
        summary = summarize(rows, [cell])[0]
        self.assertEqual(summary["accuracy_denominator"], 2)
        self.assertEqual(summary["accuracy"], 1 / 2)
        self.assertEqual(summary["answer_coverage"], 1 / 3)
        self.assertEqual(summary["runtime_completed"], 2)
        self.assertEqual(summary["execution_coverage"], 2 / 3)
        self.assertEqual(summary["conservative_accuracy"], 1 / 3)
        self.assertEqual(summary["conservative_accuracy_denominator"], 3)
        self.assertEqual(summary["budget_hit_count"], 1)
        self.assertEqual(summary["status_counts"], dict(ok=1, no_final=1, runtime_failure=1))
        failed = summarize(rows[-1:], [cell])[0]
        self.assertIsNone(failed["accuracy"])
        self.assertEqual(failed["conservative_accuracy"], 0)
        self.assertIsNone(summarize([], [cell])[0]["execution_coverage"])

        paired_rows = []
        outcomes = [(True, False), (False, True), (True, True), (False, False), (True, None)]
        for i, outcome in enumerate(outcomes):
            for condition, correct in zip(("native", "kivi"), outcome):
                paired_rows.append(dict(cell, condition=condition, id=str(i), correct=correct,
                                        status=("runtime_failure" if correct is None else
                                                "ok" if correct else "no_final"),
                                        budget_hit=correct is False,
                                        persistent_kv_bytes=100 if condition == "native" else 25,
                                        prompt_tokens=8, generated_tokens=2,
                                        cache_seq_length=9, cache_layers=28))
        paired_rows[3]["generated_tokens"] = 3  # Valid quality pair, unmatched memory work.
        memory = memory_pairs(paired_rows)
        self.assertEqual(len(memory), 4)
        self.assertEqual(memory[0]["compression_ratio"], 4)
        self.assertIsNone(memory[1]["compression_ratio"])
        self.assertIsNone(memory[1]["native_bytes"])
        pair = accuracy_pairs(paired_rows)[0]
        self.assertEqual(pair["completed_pairs"], 4)
        self.assertEqual(pair["paired_coverage"], 4 / 5)
        self.assertEqual(pair["accuracy_delta"], 0)
        self.assertEqual(pair["paired_flips"], dict(both_correct=1, both_wrong=1,
                                                   correct_to_wrong=1, wrong_to_correct=1))
        paired_rows[1]["correct"] = True
        self.assertEqual(accuracy_pairs(paired_rows)[0]["accuracy_delta"], 1 / 4)
        other = dict(paired_rows[0], model="other", task="tinyMMLU")
        unpaired = accuracy_pairs([other])[0]
        self.assertEqual(unpaired["paired_coverage"], 0)
        self.assertIsNone(unpaired["accuracy_delta"])
        other_task = dict(paired_rows[0], task="tinyMMLU")
        self.assertEqual(len(accuracy_pairs(paired_rows + [other, other_task])), 3)
        self.assertEqual(accuracy_pairs([dict(other, task="fixed_shape")]), [])

    def test_native_dataset_adapters(self):
        row = dict(question="Which?", subject="math", choices=["a", "b", "c", "d"], answer=0)
        item = adapt_item("tinyMMLU", row, 7)
        self.assertEqual((item["id"], item["gold"]), ("tinyMMLU/test/7", "A"))
        self.assertIn("D. d", item["prompt"])
        with self.assertRaises(ValueError):
            adapt_item("tinyMMLU", dict(row, answer="A"), 7)
        item = adapt_item("tinyGSM8k", dict(question="How many?", answer="reasoning 99\n#### 1,200"), 0)
        self.assertEqual(item["gold"], "1,200")
        with self.assertRaises(ValueError):
            adapt_item("tinyGSM8k", dict(question="How many?", answer="1200"), 0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "pytorch_model.bin").write_bytes(b"bin weights")
            (path / "unrelated.safetensors").write_bytes(b"unrelated")
            self.assertEqual(checkpoint_weights(path)["weight_bytes"], 11)
            (path / "pytorch_model.bin").unlink()
            (path / "pytorch_model.bin.index.json").write_text(json.dumps(
                dict(weight_map={"x": "part.bin", "y": "part.bin"})))
            (path / "part.bin").write_bytes(b"1234")
            self.assertEqual(checkpoint_weights(path)["weight_bytes"], 4)
            (path / "model.safetensors.index.json").write_text(json.dumps(
                dict(weight_map={"a": "one.safetensors", "b": "two.safetensors",
                                 "tied": "one.safetensors"})))
            (path / "one.safetensors").write_bytes(b"123")
            (path / "two.safetensors").write_bytes(b"45678")
            weights = checkpoint_weights(path)
            self.assertEqual(weights["weight_bytes"], 8)
            self.assertEqual(weights["weight_format"], "safetensors")
            self.assertEqual(len(weights["weight_files"]), 2)
            (path / "model.safetensors").write_bytes(b"single")
            self.assertEqual(checkpoint_weights(path)["weight_bytes"], 6)
            (path / "model.safetensors").unlink()
            (path / "two.safetensors").unlink()
            with self.assertRaises(ValueError):
                checkpoint_weights(path)


if __name__ == "__main__":
    unittest.main()
