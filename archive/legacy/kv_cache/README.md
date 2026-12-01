# Runtime KV cache quantization

This module is independent of the weight runners in `quantizer/`. It initially
provides KIVI's asymmetric cache policy as a portable PyTorch reference: keys
are quantized per channel over groups of tokens; values are quantized per token
over groups of head features. Stored codes are packed into `uint8` tensors at
2 or 4 bits per element, with FP32 scales/minima and a full-precision residual.

## Use with an existing weight checkpoint

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from kv_cache import KiviCache, KiviConfig

# This can be the base checkpoint or an existing AWQ/GPTQ weight checkpoint
# supported by your model loader. No weight method is selected by the cache.
model_path = "./model/Qwen3.5-0.8B-AWQ"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path).eval()
inputs = tokenizer("Explain why 17 is prime.", return_tensors="pt").to(model.device)
cache = KiviCache(model.config, KiviConfig(
    key_bits=2, value_bits=2, group_size=32, residual_length=128,
))
with torch.no_grad():
    output = model.generate(**inputs, cache=cache, max_new_tokens=128,
                            do_sample=False)
print(tokenizer.decode(output[0], skip_special_tokens=True))
print("Persistent KIVI tensor bytes:", cache.nbytes)
```

AWQ + KIVI and GPTQ + KIVI use the same cache code; a future SmoothQuant runner
can use it in exactly the same way, provided its inference implementation accepts
this Hugging Face cache interface. SmoothQuant is **not implemented by this
change**. The current project's weight runners save float simulation checkpoints;
adding KIVI does not turn their weights into packed INT4 checkpoints.

KV caches are created during inference. `model.save_pretrained()` does not save
this runtime cache or activate KIVI when reloading. Recreate `KiviCache` for each
independent generation (or call `cache.reset()`), and record the four `KiviConfig`
parameters with your experiment/uploaded usage instructions. Do not add KIVI as a
weight method in `main.py` or quantize the checkpoint's `k_proj`/`v_proj` as a
substitute for cache quantization. There are no global model patches or automatic
Hub uploads.

## API and behavior

- `KiviConfig(key_bits=2, value_bits=2, group_size=32, residual_length=128)`:
  bit widths may independently be 2 or 4. Residual length must be a positive
  multiple of group size. A partial value feature group is padded with its last
  value before quantization and unpadded on reconstruction.
- `KiviCache(model_config, config=None)`: implements the HF cache interface.
  It replaces ordinary full-attention cache layers with KIVI layers and preserves
  native hybrid linear-attention convolution/recurrent states. In Qwen3.5, KIVI
  therefore compresses **only full-attention KV layers**, not linear states.
- `KiviLayer(config=None).update(keys, values)`: tensor-level entry point using
  `[batch, kv_heads, tokens, head_dim]`. K flushes each complete residual window;
  V always retains the most recent `residual_length` tokens in full precision.
  Completed groups are not repeatedly requantized. `update` returns dequantized
  previous history plus exact new input states for the current attention call,
  including full-precision initial prefill.
- `KiviLayer.dequantize()`: reconstruct the **persistent**, possibly newly
  quantized cache for inspection. This may differ from the tensors returned by
  the preceding `update`, because those used exact new states.
- `.nbytes`: actual persistent tensor payload (codes, metadata, cloned residuals).
  Cache-level accounting excludes hybrid linear states, temporary fully
  dequantized attention tensors, model weights, allocator overhead, and Python
  objects. It is **not peak GPU memory**. Short sequences/small groups may not
  save memory due to metadata and residuals.

## Scope and compatibility

Verified with PyTorch 2.15.0 and Transformers 5.24.0. The integration uses the
layer-based `Cache`/`DynamicCache` contract; this is not an adapter for older
Transformers releases or inference engines such as vLLM. The project's moving
Transformers git dependency may change the contract. Current HF uses `cache=`;
older `past_key_values=` generation spelling is deprecated in the verified version.

This reproduces KIVI's quantization axes, min/max grids and distinct K/V residual
policies, but uses ordinary PyTorch unpack/dequantize and full-precision attention,
not the upstream fused CUDA attention/matmul kernels. It offers real compressed
persistent cache storage without a latency/peak-memory speedup claim. FP32
metadata, tail padding, chunked-prefill handling and byte packing are reference
implementation choices; this is not a bit-identical reproduction of upstream.

Only config-dispatched full attention and hybrid linear layers are supported.
Sliding-window/shared/indexed/encoder-decoder cache layouts fail explicitly.
Beam reorder/repeat/select and reset are supported. Static/compiled caches,
offloading, speculative rollback/cropping, training, and concurrent mutation of
one cache are unsupported. Actual pretrained Qwen3.5 accuracy, GPU memory, and
runtime remain to be measured; the automated integration uses tiny random models.

## Validation

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
```

`tests/test_kivi.py` checks packing against an independent quantization reference,
K/V axes, residual thresholds, chunked versus token-wise storage, constant/tail
groups, storage accounting, validation, reset/beam reorder, tiny Llama checkpoint
composition and generation, and tiny hybrid Qwen3.5 generation. No Hub download,
upload, GPU, or pretrained checkpoint is required.

Algorithm sources: [KIVI paper](https://arxiv.org/abs/2402.02750),
[official implementation](https://github.com/jy-yuan/KIVI), and
[HF cache interface](https://github.com/huggingface/transformers/blob/main/src/transformers/cache_utils.py).
