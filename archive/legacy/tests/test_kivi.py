"""Offline numerical, packed-storage and real HF generation cache tests."""

import pytest
import torch

from kv_cache import KiviCache, KiviConfig, KiviLayer, quantize_groups


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def reference_groups(tensor, bits, size):
    result = torch.empty_like(tensor)
    for start in range(0, tensor.shape[-1], size):
        group = tensor[..., start:start + size].float()
        low, high = group.amin(-1, keepdim=True), group.amax(-1, keepdim=True)
        scale = (high - low) / (2**bits - 1)
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        result[..., start:start + size] = (((group - low) / scale).round() * scale + low).to(tensor.dtype)
    return result


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_packing_reference_tails_constants_and_payload(bits, dtype):
    source = torch.randn(2, 3, 7, dtype=dtype)
    source[0, 0] = 1.5
    packed = quantize_groups(source, bits=bits, group_size=5)
    assert packed.codes.dtype == torch.uint8
    assert packed.codes.numel() == 2 * 3 * 2 * ((5 + 8 // bits - 1) // (8 // bits))
    restored = packed.dequantize()
    assert restored.dtype == dtype
    torch.testing.assert_close(restored, reference_groups(source, bits, 5))
    torch.testing.assert_close(restored[0, 0], source[0, 0])


def test_key_and_value_use_different_axes():
    source = torch.tensor([[[[0., 100., 2., 3.], [1., 200., 4., 9.],
                             [3., 300., 6., 8.], [10., 400., 9., 7.]]]])
    layer = KiviLayer(KiviConfig(group_size=4, residual_length=4))
    first_k, first_v = layer.update(source, source)
    # Current prefill uses original K/V even though persistent K is packed.
    torch.testing.assert_close(first_k, source)
    torch.testing.assert_close(first_v, source)
    layer.update(source, source)
    expected_k = reference_groups(source.transpose(-1, -2), 2, 4).transpose(-1, -2)
    expected_v = reference_groups(source, 2, 4)
    keys, values = layer.dequantize()
    torch.testing.assert_close(keys[..., :4, :], expected_k)
    torch.testing.assert_close(values[..., :4, :], expected_v)
    assert not torch.equal(expected_k, expected_v)
    assert layer.key_residual.shape[-2] == 0
    assert layer.value_residual.shape[-2] == 4


def test_chunk_and_incremental_storage_match_with_residual_boundaries():
    generator = torch.Generator().manual_seed(27)
    keys = torch.randn(2, 2, 19, 7, generator=generator)
    values = torch.randn(2, 2, 19, 7, generator=generator)
    config = KiviConfig(key_bits=2, value_bits=4, group_size=4, residual_length=8)
    chunked, incremental = KiviLayer(config), KiviLayer(config)
    offset = 0
    for count in (3, 9, 7):
        chunked.update(keys[..., offset:offset + count, :], values[..., offset:offset + count, :])
        offset += count
    for index in range(19):
        incremental.update(keys[..., index:index + 1, :], values[..., index:index + 1, :])
        assert incremental.key_residual.shape[-2] < 8
        assert incremental.value_residual.shape[-2] <= 8
        assert incremental.get_seq_length() == index + 1
    for one, two in zip(chunked.dequantize(), incremental.dequantize()):
        torch.testing.assert_close(one, two)
    torch.testing.assert_close(chunked.key_residual, keys[..., 16:, :])
    torch.testing.assert_close(chunked.value_residual, values[..., -8:, :])
    assert chunked.key_residual.untyped_storage().nbytes() == chunked.key_residual.numel() * 4
    assert chunked.value_residual.untyped_storage().nbytes() == chunked.value_residual.numel() * 4


def test_update_attention_uses_quantized_history_and_exact_new_tokens():
    source = torch.randn(1, 1, 8, 8)
    layer = KiviLayer(KiviConfig(group_size=4, residual_length=4))
    layer.update(source, source)
    history = layer.dequantize()
    new = torch.randn(1, 1, 1, 8)
    returned = layer.update(new, new)
    for previous, current in zip(history, returned):
        torch.testing.assert_close(current[..., :-1, :], previous)
        torch.testing.assert_close(current[..., -1:, :], new)


def test_persistent_storage_compresses_and_beam_reorders_all_payloads():
    source = torch.randn(2, 2, 256, 64)
    layer = KiviLayer(KiviConfig(group_size=32, residual_length=32))
    layer.update(source, source)
    assert layer.nbytes < source.numel() * source.element_size() * 2
    before = layer.dequantize()
    indices = torch.tensor([1, 0, 1])
    layer.reorder_cache(indices)
    for original, reordered in zip(before, layer.dequantize()):
        torch.testing.assert_close(reordered, original[indices])
    layer.update(torch.ones(3, 2, 1, 64), torch.ones(3, 2, 1, 64))
    layer.reset()
    assert layer.nbytes == 0 and layer.get_seq_length() == 0
    layer.update(source[:, :, :1], source[:, :, :1])
    assert layer.get_seq_length() == 1


@pytest.mark.parametrize("options", [{"key_bits": 3}, {"value_bits": True},
                                    {"group_size": 0}, {"residual_length": 3},
                                    {"residual_length": 0}])
def test_invalid_config(options):
    with pytest.raises(ValueError):
        KiviConfig(**options)


def test_invalid_update_does_not_change_cache():
    layer = KiviLayer(KiviConfig(group_size=2, residual_length=4))
    source = torch.randn(1, 1, 2, 4)
    layer.update(source, source)
    for bad in (source.long(), source * float("nan"), source.expand(2, -1, -1, -1)):
        with pytest.raises(ValueError):
            layer.update(bad, bad)
        assert layer.get_seq_length() == 2


def test_reject_overflowing_metadata_range():
    with pytest.raises(ValueError, match="FP32"):
        quantize_groups(torch.tensor([[-3e38, 3e38]]), bits=2, group_size=2)


def test_quantizer_failure_does_not_publish_partial_blocks():
    layer = KiviLayer(KiviConfig(group_size=2, residual_length=2))
    keys = torch.ones(1, 1, 4, 2)
    values = keys * torch.tensor([-3e38, 3e38])
    with pytest.raises(ValueError, match="FP32"):
        layer.update(keys, values)
    assert layer.get_seq_length() == 0
    assert not layer.key_blocks and not layer.value_blocks


def tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=1, max_position_embeddings=64,
                         pad_token_id=0, bos_token_id=1, eos_token_id=2)
    return LlamaForCausalLM(config).eval()


def test_hf_generation_and_existing_weight_quantizer_composition(tmp_path):
    from transformers import LlamaForCausalLM
    from quantizer.common import fake_quantize
    model = tiny_llama()
    # Same existing numerical weight core used by the project's weight runners.
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and "self_attn" in name:
            with torch.no_grad():
                module.weight.copy_(fake_quantize(module.weight, w_bit=4, q_group_size=4))
    model.save_pretrained(tmp_path)
    model = LlamaForCausalLM.from_pretrained(tmp_path).eval()
    original_weights = {name: weight.clone() for name, weight in model.named_parameters()}
    cache = KiviCache(model.config, KiviConfig(group_size=2, residual_length=4))
    tokens = torch.tensor([[1, 4, 5, 6, 7, 8]])
    with torch.no_grad():
        output = model.generate(tokens, attention_mask=torch.ones_like(tokens), cache=cache,
                                max_new_tokens=4, min_new_tokens=4, do_sample=False)
    assert output.shape == (1, 10)
    assert cache.get_seq_length() == 9
    assert all(layer.key_blocks for layer in cache.layers)
    for name, weight in model.named_parameters():
        torch.testing.assert_close(weight, original_weights[name])
    cache.reset()
    assert cache.nbytes == 0 and cache.get_seq_length() == 0 and cache.batch_size == -1
    with torch.no_grad():
        output = model.generate(tokens, attention_mask=torch.ones_like(tokens), cache=cache,
                                max_new_tokens=2, min_new_tokens=2, num_beams=3, do_sample=False)
    assert output.shape == (1, 8)
    assert cache.batch_size == 3


def test_hybrid_qwen_preserves_linear_states_and_quantizes_attention():
    from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
    from transformers.cache_utils import LinearAttentionCacheLayerMixin
    config = Qwen3_5TextConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                              num_hidden_layers=4, num_attention_heads=2,
                              num_key_value_heads=1, head_dim=16,
                              linear_key_head_dim=8, linear_value_head_dim=8,
                              linear_num_key_heads=2, linear_num_value_heads=2,
                              pad_token_id=0, bos_token_id=1, eos_token_id=2)
    model = Qwen3_5ForCausalLM(config).eval()
    cache = KiviCache(config, KiviConfig(group_size=2, residual_length=4))
    assert all(isinstance(layer, LinearAttentionCacheLayerMixin) for layer in cache.layers[:3])
    assert isinstance(cache.layers[3], KiviLayer)
    tokens = torch.tensor([[1, 4, 5, 6, 7, 8]])
    with torch.no_grad():
        output = model.generate(tokens, attention_mask=torch.ones_like(tokens), cache=cache,
                                max_new_tokens=3, min_new_tokens=3, do_sample=False)
    assert output.shape == (1, 9)
    assert cache.get_seq_length() == 8
    assert cache.layers[3].key_blocks
    assert cache.has_previous_state()


def test_reject_sliding_attention_and_rollback():
    from transformers import MistralConfig
    config = MistralConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                           num_attention_heads=2, num_key_value_heads=1, sliding_window=8)
    with pytest.raises(ValueError, match="Unsupported KIVI"):
        KiviCache(config)
    with pytest.raises(NotImplementedError, match="rollback"):
        KiviCache(tiny_llama().config).crop(-1)
