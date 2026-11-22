"""CPU tests for numerical behavior and real, offline HF checkpoint round trips."""

import json

import pytest
import torch
import torch.nn as nn

from quantizer.common import (ActivationCollector, apply_blocks, fake_quantize,
                              hadamard_blocks, is_complete_simulation, quantization_scale,
                              reconstruction_loss, run_weight_only)
from quantizer.awq_core import quantize_tensor, run_awq, search_layer_scales
from quantizer.flatquant_core import quantize_flatquant, run_flatquant
from quantizer.gptq_core import quantize_gptq, run_gptq
from quantizer.quarot_core import quantize_quarot, run_quarot
from quantizer.spinquant_core import quantize_spinquant, run_spinquant


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_group_grid_zero_and_nondivisible_tails(dtype):
    weight = torch.tensor([[0, 0, 0, 0, 0, 0, 0],
                           [-1.1, 0.2, 0.8, 2.3, 10.3, -8.1, 0.4]], dtype=dtype)
    result = fake_quantize(weight, w_bit=4, q_group_size=3)
    assert result.dtype == dtype
    assert result.shape == weight.shape
    assert torch.isfinite(result).all()
    assert torch.equal(result[0], weight[0])
    for start in range(0, 7, 3):
        group = weight[:, start:start + 3].float()
        scale, lower, upper = quantization_scale(group, 4)
        expected = (group / scale).round().clamp(lower, upper) * scale
        torch.testing.assert_close(result[:, start:start + 3], expected.to(dtype))
    assert torch.count_nonzero(result[1])


def test_integer_grid_has_no_more_than_bitwidth_levels():
    weight = torch.linspace(-1, 1, 257).reshape(1, -1)
    result = fake_quantize(weight, w_bit=4, q_group_size=257)
    assert result.unique().numel() <= 16


def test_awq_uses_at_most_sixteen_levels_and_supports_row_tails():
    weight = torch.linspace(-1, 1, 257).reshape(1, -1)
    assert quantize_tensor(weight, w_bit=4, q_group_size=257).unique().numel() <= 16
    tails = torch.tensor([[-3.1, 1.5, 0.2, 0.7, 9.3], [0.1, 0.2, -0.4, 0.8, -2.1]])
    torch.testing.assert_close(quantize_tensor(tails, q_group_size=3),
                               fake_quantize(tails, q_group_size=3))
    features = torch.randn(7, 5, generator=torch.Generator().manual_seed(4))
    scales = search_layer_scales(tails.half(), features)
    assert scales.shape == (5,)
    assert torch.isfinite(scales).all() and (scales > 0).all()


@pytest.mark.parametrize("kwargs", [{"w_bit": 1}, {"q_group_size": 0}])
def test_reject_invalid_quantization_parameters(kwargs):
    with pytest.raises(ValueError):
        fake_quantize(torch.ones(2, 3), **kwargs)


def test_hadamard_inverse_preserves_linear_function_with_odd_width():
    generator = torch.Generator().manual_seed(2)
    weight = torch.randn(5, 19, generator=generator)
    features = torch.randn(11, 19, generator=generator)
    blocks = hadamard_blocks(19, block_size=8, seed=4)
    rotated_weight = apply_blocks(weight, blocks)
    rotated_features = apply_blocks(features, blocks)
    torch.testing.assert_close(rotated_features @ rotated_weight.t(), features @ weight.t())
    torch.testing.assert_close(apply_blocks(rotated_weight, blocks, inverse=True), weight)
    repeat = hadamard_blocks(19, block_size=8, seed=4)
    assert all(torch.equal(left, right) for left, right in zip(blocks, repeat))


def test_quarot_applies_rounding_between_transform_and_inverse():
    weight = torch.randn(5, 19, generator=torch.Generator().manual_seed(8))
    blocks = hadamard_blocks(19, block_size=8, seed=0)
    expected = apply_blocks(fake_quantize(apply_blocks(weight, blocks), q_group_size=7),
                            blocks, inverse=True)
    result = quantize_quarot(weight, q_group_size=7, block_size=8)
    torch.testing.assert_close(result, expected)
    assert not torch.equal(result, weight)


def test_gptq_uses_offdiagonal_curvature_and_handles_dead_columns():
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(5, 8, generator=generator)
    correlated = torch.randn(128, 8, generator=generator)
    correlated[:, 1] = correlated[:, 0] * 0.95 + correlated[:, 1] * 0.05
    diagonal = torch.diag(correlated.square().sum(dim=0).sqrt())
    first = quantize_gptq(weight, correlated, block_size=8, q_group_size=8)
    second = quantize_gptq(weight, diagonal, block_size=8, q_group_size=8)
    assert not torch.allclose(first, second)
    correlated[:, 3] = 0
    result = quantize_gptq(weight, correlated, block_size=8, q_group_size=8)
    assert torch.isfinite(result).all()
    assert torch.count_nonzero(result[:, 3]) == 0


@pytest.mark.parametrize("quantize", [quantize_spinquant, quantize_flatquant])
def test_learned_transform_actually_improves_calibration_loss(quantize):
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(5, 13, generator=generator)
    features = torch.randn(31, 13, generator=generator) * torch.linspace(0.2, 3, 13)
    initial = quantize(weight, features, steps=0)
    trained = quantize(weight, features, steps=8)
    assert torch.isfinite(trained).all()
    assert not torch.equal(trained, initial)
    assert reconstruction_loss(weight, trained, features) < reconstruction_loss(weight, initial, features)
    assert not trained.requires_grad


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("quantize", [quantize_gptq, quantize_spinquant, quantize_flatquant])
def test_calibrated_methods_restore_input_dtype_and_support_zero_weights(dtype, quantize):
    weight = torch.zeros(3, 7, dtype=dtype)
    features = torch.ones(5, 7, dtype=dtype)
    result = quantize(weight, features)
    assert result.dtype == dtype
    assert torch.equal(result, weight)


def test_collector_masks_padding_and_bounds_memory():
    module = nn.Linear(3, 2)
    features = torch.arange(18).reshape(2, 3, 3).float()
    collector = ActivationCollector(module, max_tokens=2)
    collector.attention_mask = torch.tensor([[1, 0, 1], [0, 1, 0]])
    try:
        module(features)
        module(features)
    finally:
        collector.remove()
    assert collector.count == 2
    torch.testing.assert_close(torch.cat(collector.inputs), features.reshape(-1, 3)[[0, 2]])
    assert not module._forward_pre_hooks


@pytest.fixture
def local_checkpoint(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tokenizer_backend = Tokenizer(models.WordLevel(
        {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "alpha": 3,
         "beta": 4, "gamma": 5, "delta": 6}, unk_token="[UNK]"))
    tokenizer_backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer_backend,
                                        unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    config = LlamaConfig(vocab_size=7, hidden_size=16, intermediate_size=24,
                         num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=2, max_position_embeddings=64,
                         pad_token_id=1, eos_token_id=2)
    torch.manual_seed(5)
    model = LlamaForCausalLM(config).eval()
    path = tmp_path / "base"
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path, model, tokenizer


@pytest.mark.parametrize("runner,method", [(run_awq, "AWQ"), (run_gptq, "GPTQ"), (run_quarot, "QuaRot"),
                                           (run_spinquant, "SpinQuant"), (run_flatquant, "FlatQuant")])
def test_real_hf_runner_checkpoint_round_trip(local_checkpoint, tmp_path, monkeypatch, runner, method):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base, original, _ = local_checkpoint
    output = tmp_path / method
    assert runner(str(base), str(output)) == str(output)
    restored = AutoModelForCausalLM.from_pretrained(output).eval()
    tokenizer = AutoTokenizer.from_pretrained(output)
    inputs = tokenizer("alpha beta gamma", return_tensors="pt")
    with torch.no_grad():
        logits = restored(**inputs).logits
    assert torch.isfinite(logits).all()
    target = "model.layers.0.self_attn.q_proj.weight"
    assert not torch.equal(original.state_dict()[target], restored.state_dict()[target])
    torch.testing.assert_close(original.lm_head.weight, restored.lm_head.weight, rtol=0, atol=0)
    torch.testing.assert_close(original.model.embed_tokens.weight, restored.model.embed_tokens.weight,
                               rtol=0, atol=0)
    metadata = json.loads((output / "quantization_simulation.json").read_text())
    assert metadata["method"] == method
    assert metadata["packed_integers"] is False
    assert metadata["completed"] is True
    assert is_complete_simulation(output, method)
    assert len(metadata["layers"]) == 7
    assert not any(module._forward_pre_hooks for module in restored.modules())


def test_runner_removes_hooks_when_calibration_raises(local_checkpoint, tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path, model, tokenizer = local_checkpoint
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *args, **kwargs: model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)

    def fail_forward(*args, **kwargs):
        raise RuntimeError("intentional calibration failure")

    monkeypatch.setattr(model, "forward", fail_forward)
    with pytest.raises(RuntimeError, match="intentional calibration failure"):
        run_weight_only(str(path), str(tmp_path / "failed"), "test", lambda weight, features: weight)
    assert not any(module._forward_pre_hooks for module in model.modules())
    assert not (tmp_path / "failed").exists()


def test_main_dispatches_all_methods_and_skips_existing_output(tmp_path, monkeypatch):
    import main

    names = ["AWQ", "HQQ", "GPTQ", "QuaRot", "SpinQuant", "FlatQuant"]
    assert list(main.QUANTIZATION_METHODS) == names
    (tmp_path / "model" / "Qwen3.5-0.8B-base").mkdir(parents=True)
    (tmp_path / "model" / "Qwen3.5-0.8B-HQQ").mkdir()
    calls = []
    methods = {name: (lambda *, model_path, output_dir, name=name:
                      calls.append((name, model_path, output_dir))) for name in names}
    monkeypatch.setattr(main, "QUANTIZATION_METHODS", methods)
    monkeypatch.chdir(tmp_path)
    main.main()
    assert [name for name, _, _ in calls] == [name for name in names if name != "HQQ"]
    assert all(path.endswith("Qwen3.5-0.8B-base") for _, path, _ in calls)


@pytest.mark.parametrize("cuda", [False, True])
def test_runner_requests_explicit_single_device_placement(local_checkpoint, tmp_path, monkeypatch, cuda):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path, model, tokenizer = local_checkpoint
    requests = []

    def load(*args, **kwargs):
        requests.append(kwargs)
        return model

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    run_quarot(str(path), str(tmp_path / "output"))
    assert requests[0]["device_map"] == {"": "cuda:0" if cuda else "cpu"}
    assert requests[0]["torch_dtype"] == (torch.float16 if cuda else torch.float32)


@pytest.mark.parametrize("offload", [False, True])
def test_runner_rejects_meta_or_offloaded_model_before_forward(local_checkpoint, tmp_path, monkeypatch, offload):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path, model, tokenizer = local_checkpoint
    if offload:
        from accelerate import cpu_offload
        cpu_offload(model, execution_device=torch.device("cpu"))
    else:
        model.to("meta")
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *args, **kwargs: model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)

    def fail_forward(*args, **kwargs):
        pytest.fail("Rejected model must never run calibration")

    monkeypatch.setattr(model, "forward", fail_forward)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="fully resident"):
        run_quarot(str(path), str(output))
    assert not output.exists()
    assert not list(tmp_path.glob(".output-*"))


@pytest.mark.parametrize("failure_stage", ["model", "tokenizer", "metadata"])
def test_save_failure_cleans_staging_and_allows_retry(local_checkpoint, tmp_path, monkeypatch, failure_stage):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import quantizer.common as common

    path, model, tokenizer = local_checkpoint
    output = tmp_path / "output"
    with monkeypatch.context() as patch:
        patch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *args, **kwargs: model)
        patch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)

        def fail_save(directory):
            from pathlib import Path
            (Path(directory) / "partial-file").write_text("incomplete")
            assert not output.exists()
            raise RuntimeError("intentional save failure")

        if failure_stage == "model":
            patch.setattr(model, "save_pretrained", fail_save)
        elif failure_stage == "tokenizer":
            patch.setattr(tokenizer, "save_pretrained", fail_save)
        else:
            original_dump = common.json.dump

            def fail_metadata(value, handle, **kwargs):
                if str(handle.name).endswith("quantization_simulation.json"):
                    raise RuntimeError("intentional save failure")
                return original_dump(value, handle, **kwargs)

            patch.setattr(common.json, "dump", fail_metadata)
        with pytest.raises(RuntimeError, match="intentional save failure"):
            run_quarot(str(path), str(output))
    assert not output.exists()
    assert not list(tmp_path.glob(".output-*"))
    run_quarot(str(path), str(output))
    assert is_complete_simulation(output, "QuaRot")


@pytest.mark.parametrize("existing_empty", [False, True])
def test_success_publishes_only_after_all_artifacts_finish(local_checkpoint, tmp_path, monkeypatch, existing_empty):
    import quantizer.common as common

    path, _, _ = local_checkpoint
    output = tmp_path / "output"
    if existing_empty:
        output.mkdir()
    original_replace = common.os.replace
    observed = []

    def inspect_publish(source, destination):
        assert not output.exists() or not list(output.iterdir())
        assert is_complete_simulation(source, "QuaRot")
        observed.append(source)
        return original_replace(source, destination)

    monkeypatch.setattr(common.os, "replace", inspect_publish)
    run_quarot(str(path), str(output))
    assert len(observed) == 1
    assert is_complete_simulation(output, "QuaRot")
    assert not list(tmp_path.glob(".output-*"))


def test_existing_valid_output_is_preserved_on_rejected_retry(local_checkpoint, tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM

    path, _, _ = local_checkpoint
    output = tmp_path / "output"
    run_quarot(str(path), str(output))
    before = {file.name: file.read_bytes() for file in output.iterdir()}

    def must_not_load(*args, **kwargs):
        pytest.fail("Existing nonempty output must be rejected before loading")

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", must_not_load)
    with pytest.raises(FileExistsError, match="move the existing directory aside"):
        run_quarot(str(path), str(output))
    assert before == {file.name: file.read_bytes() for file in output.iterdir()}
    assert not list(tmp_path.glob(".output-*"))


def test_completion_accepts_legacy_success_and_rejects_missing_artifacts(local_checkpoint, tmp_path):
    path, _, _ = local_checkpoint
    output = tmp_path / "output"
    run_quarot(str(path), str(output))
    metadata_file = output / "quantization_simulation.json"
    metadata = json.loads(metadata_file.read_text())
    metadata.pop("completed")
    metadata_file.write_text(json.dumps(metadata))
    assert is_complete_simulation(output, "QuaRot")
    metadata["completed"] = False
    metadata_file.write_text(json.dumps(metadata))
    assert not is_complete_simulation(output, "QuaRot")
    metadata["completed"] = True
    metadata_file.write_text(json.dumps(metadata))
    (output / "model.safetensors").unlink()
    assert not is_complete_simulation(output, "QuaRot")
    (output / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "first.weight": "model-00001-of-00002.safetensors",
        "second.weight": "model-00002-of-00002.safetensors",
    }}))
    (output / "model-00001-of-00002.safetensors").write_bytes(b"first shard")
    assert not is_complete_simulation(output, "QuaRot")
    (output / "model-00002-of-00002.safetensors").write_bytes(b"second shard")
    assert is_complete_simulation(output, "QuaRot")
    (output / "tokenizer.json").unlink()
    assert not is_complete_simulation(output, "QuaRot")
    metadata_file.write_text("not JSON")
    assert not is_complete_simulation(output, "QuaRot")


def test_main_does_not_skip_nonempty_incomplete_output(tmp_path, monkeypatch):
    import main

    (tmp_path / "model" / "Qwen3.5-0.8B-base").mkdir(parents=True)
    partial = tmp_path / "model" / "Qwen3.5-0.8B-GPTQ"
    partial.mkdir()
    (partial / "config.json").write_text("{}")
    calls = []
    monkeypatch.setattr(main, "QUANTIZATION_METHODS", {"GPTQ": lambda **kwargs: calls.append(kwargs)})
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileExistsError, match="move the existing directory aside"):
        main.main()
    assert not calls
    assert (partial / "config.json").read_text() == "{}"


def test_main_runs_empty_output_and_skips_complete_checkpoint(local_checkpoint, tmp_path, monkeypatch):
    import main

    path, _, _ = local_checkpoint
    (tmp_path / "model" / "Qwen3.5-0.8B-base").mkdir(parents=True)
    output = tmp_path / "model" / "Qwen3.5-0.8B-QuaRot"
    output.mkdir()
    calls = []

    def runner(*, model_path, output_dir):
        calls.append(output_dir)
        run_quarot(str(path), output_dir)

    monkeypatch.setattr(main, "QUANTIZATION_METHODS", {"QuaRot": runner})
    monkeypatch.chdir(tmp_path)
    main.main()
    main.main()
    assert len(calls) == 1
    assert is_complete_simulation(output, "QuaRot")
