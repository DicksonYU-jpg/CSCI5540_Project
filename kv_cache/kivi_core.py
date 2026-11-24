"""Portable KIVI cache reference implementation (no fused attention kernels).

K is grouped along time, V along head features, with asymmetric min/max grids.
Persistent codes are byte-packed; attention receives dequantized tensors. This
implements the numerical/storage policy, not the upstream CUDA acceleration.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin, DynamicCache, DynamicLayer
from transformers.cache_utils import LinearAttentionCacheLayerMixin


@dataclass(frozen=True)
class KiviConfig:
    key_bits: int = 2
    value_bits: int = 2
    group_size: int = 32
    residual_length: int = 128

    def __post_init__(self):
        for bits in (self.key_bits, self.value_bits):
            if type(bits) is not int or bits not in (2, 4):
                raise ValueError("KIVI key_bits and value_bits must be 2 or 4")
        if type(self.group_size) is not int or self.group_size <= 0:
            raise ValueError("group_size must be a positive integer")
        if (type(self.residual_length) is not int or self.residual_length <= 0
                or self.residual_length % self.group_size):
            raise ValueError("residual_length must be a positive multiple of group_size")


@dataclass
class PackedGroups:
    """Independent last-axis groups with packed uint8 codes and FP32 metadata."""

    codes: torch.Tensor
    scales: torch.Tensor
    minima: torch.Tensor
    bits: int
    group_size: int
    original_length: int
    dtype: torch.dtype

    def dequantize(self):
        per_byte = 8 // self.bits
        shifts = torch.arange(per_byte, device=self.codes.device) * self.bits
        codes = ((self.codes.unsqueeze(-1).to(torch.int32) >> shifts)
                 & ((1 << self.bits) - 1)).flatten(-2)[..., :self.group_size]
        restored = codes.float() * self.scales + self.minima
        return restored.flatten(-2)[..., :self.original_length].to(self.dtype)

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.codes, self.scales, self.minima))

    def select_batch(self, indices):
        for name in ("codes", "scales", "minima"):
            tensor = getattr(self, name)
            setattr(self, name, tensor.index_select(0, indices.to(tensor.device)))


def quantize_groups(tensor, *, bits, group_size):
    """Quantize last-axis groups. A short tail is padded with its last value."""
    if type(bits) is not int or bits not in (2, 4):
        raise ValueError("bits must be 2 or 4")
    if type(group_size) is not int or group_size <= 0:
        raise ValueError("group_size must be a positive integer")
    if tensor.ndim < 2 or not tensor.is_floating_point() or not tensor.numel():
        raise ValueError("expected a nonempty floating tensor with at least two dimensions")
    if not torch.isfinite(tensor).all():
        raise ValueError("cache tensors must contain only finite values")
    data = tensor.detach().float()
    length = data.shape[-1]
    tail = (-length) % group_size
    if tail:
        data = torch.cat((data, data[..., -1:].expand(*data.shape[:-1], tail)), dim=-1)
    groups = data.reshape(*data.shape[:-1], -1, group_size)
    minima = groups.amin(-1, keepdim=True)
    scale = (groups.amax(-1, keepdim=True) - minima) / ((1 << bits) - 1)
    if not torch.isfinite(scale).all():
        raise ValueError("cache group range exceeds FP32 quantization metadata capacity")
    # A constant group reconstructs exactly through its minimum.
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    codes = ((groups - minima) / scale).round().clamp(0, (1 << bits) - 1).to(torch.int32)
    per_byte = 8 // bits
    codes = F.pad(codes, (0, (-group_size) % per_byte))
    codes = codes.reshape(*codes.shape[:-1], -1, per_byte)
    shifts = torch.arange(per_byte, device=tensor.device) * bits
    packed = (codes << shifts).sum(-1).to(torch.uint8)
    return PackedGroups(packed, scale, minima, bits, group_size, length, tensor.dtype)


class KiviLayer(CacheLayerMixin):
    """One full-attention layer; input/output layout is [batch, heads, time, dim]."""

    is_sliding = False
    is_croppable = False
    supports_early_init = False

    def __init__(self, config=None):
        super().__init__()
        self.config = config or KiviConfig()
        self.reset()

    def reset(self):
        self.key_blocks = []
        self.value_blocks = []
        self.key_residual = self.value_residual = None
        self.length = 0
        self.is_initialized = False
        for name in ("batch_size", "key_shape", "value_shape", "device", "dtype"):
            if hasattr(self, name):
                delattr(self, name)

    def lazy_initialization(self, key_states, value_states):
        self.device = key_states.device
        self.dtype = key_states.dtype
        self.batch_size = key_states.shape[0]
        self.key_shape = (key_states.shape[0], key_states.shape[1], key_states.shape[3])
        self.value_shape = (value_states.shape[0], value_states.shape[1], value_states.shape[3])
        self.key_residual = key_states[..., :0, :].clone()
        self.value_residual = value_states[..., :0, :].clone()
        self.is_initialized = True

    def _validate(self, keys, values):
        for tensor in (keys, values):
            if (tensor.ndim != 4 or not tensor.is_floating_point()
                    or any(size == 0 for size in tensor.shape)
                    or not torch.isfinite(tensor).all()):
                raise ValueError("KIVI requires finite nonempty floating [batch, heads, time, dim] tensors")
        if keys.shape[:3] != values.shape[:3] or keys.device != values.device or keys.dtype != values.dtype:
            raise ValueError("K and V must share batch, heads, time, device and dtype")
        if self.is_initialized:
            for tensor, shape in ((keys, self.key_shape), (values, self.value_shape)):
                if (tensor.shape[0], tensor.shape[1], tensor.shape[3]) != shape:
                    raise ValueError("cache batch/head dimensions cannot change between updates")
                if tensor.device != self.device or tensor.dtype != self.dtype:
                    raise ValueError("cache device/dtype cannot change between updates")

    def dequantize(self):
        if not self.is_initialized:
            raise ValueError("cache is empty")
        keys = [block.dequantize().transpose(-1, -2) for block in self.key_blocks]
        values = [block.dequantize() for block in self.value_blocks]
        return (torch.cat(keys + [self.key_residual], dim=-2),
                torch.cat(values + [self.value_residual], dim=-2))

    @torch.no_grad()
    def update(self, key_states, value_states, *args, **kwargs):
        self._validate(key_states, value_states)
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        # Return old compressed history + exact new states for current attention.
        old_keys, old_values = self.dequantize()
        attention_keys = torch.cat((old_keys, key_states), dim=-2)
        attention_values = torch.cat((old_values, value_states), dim=-2)
        pending_keys = torch.cat((self.key_residual, key_states.detach()), dim=-2)
        pending_values = torch.cat((self.value_residual, value_states.detach()), dim=-2)
        residual = self.config.residual_length
        # K flushes complete residual windows; groups never span a window.
        flush_keys = pending_keys.shape[-2] // residual * residual
        new_key_block = new_value_block = None
        if flush_keys:
            new_key_block = quantize_groups(
                pending_keys[..., :flush_keys, :].transpose(-1, -2),
                bits=self.config.key_bits, group_size=self.config.group_size)
        # V retains the most recent R tokens, quantizing oldest excess per-token.
        flush_values = max(0, pending_values.shape[-2] - residual)
        if flush_values:
            new_value_block = quantize_groups(
                pending_values[..., :flush_values, :],
                bits=self.config.value_bits, group_size=self.config.group_size)
        # Publish only after both quantizers succeed.
        if new_key_block is not None:
            self.key_blocks.append(new_key_block)
        if new_value_block is not None:
            self.value_blocks.append(new_value_block)
        # Clone: a contiguous slice may still retain the full original allocation.
        self.key_residual = pending_keys[..., flush_keys:, :].clone()
        self.value_residual = pending_values[..., flush_values:, :].clone()
        self.length += key_states.shape[-2]
        return attention_keys, attention_values

    def get_seq_length(self):
        return self.length

    def get_mask_sizes(self, query_length):
        return self.length + query_length, 0

    def get_max_length(self):
        return -1

    @property
    def nbytes(self):
        """Persistent tensor payload only; excludes temporary attention buffers."""
        blocks = sum(block.nbytes for block in self.key_blocks + self.value_blocks)
        residuals = sum(t.numel() * t.element_size() for t in
                        (self.key_residual, self.value_residual) if t is not None)
        return blocks + residuals

    def reorder_cache(self, beam_idx):
        if not self.is_initialized:
            return
        for block in self.key_blocks + self.value_blocks:
            block.select_batch(beam_idx)
        self.key_residual = self.key_residual.index_select(0, beam_idx.to(self.device))
        self.value_residual = self.value_residual.index_select(0, beam_idx.to(self.device))
        self.batch_size = beam_idx.numel()
        self.key_shape = (self.batch_size, *self.key_shape[1:])
        self.value_shape = (self.batch_size, *self.value_shape[1:])

    def batch_repeat_interleave(self, repeats):
        if self.is_initialized:
            indices = torch.arange(self.batch_size, device=self.device).repeat_interleave(repeats)
            self.reorder_cache(indices)

    def batch_select_indices(self, indices):
        self.reorder_cache(indices)

    def crop(self, *args, **kwargs):
        raise NotImplementedError("KIVI cache does not support rollback/speculative decoding")

    def offload(self):
        raise NotImplementedError("KIVI reference cache does not support offloading")

    def prefetch(self):
        raise NotImplementedError("KIVI reference cache does not support offloading")


class KiviCache(Cache):
    """HF runtime cache, independent of how the model's weights were quantized.

    Config-driven full-attention DynamicLayers are replaced with KiviLayers;
    hybrid linear-attention recurrent states are preserved, not quantized.
    """

    def __init__(self, model_config, config=None):
        self.kivi_config = config or KiviConfig()
        if getattr(model_config, "is_encoder_decoder", False):
            raise ValueError("KIVI supports decoder-only models, not encoder-decoder caches")
        native = DynamicCache(config=model_config)
        layers = []
        for layer in native.layers:
            if type(layer) is DynamicLayer:
                layers.append(KiviLayer(self.kivi_config))
            elif isinstance(layer, LinearAttentionCacheLayerMixin) and not isinstance(layer, CacheLayerMixin):
                layers.append(layer)
            else:
                raise ValueError(f"Unsupported KIVI cache layer: {type(layer).__name__}; "
                                 "sliding/shared/indexed attention needs a dedicated adapter")
        if not any(isinstance(layer, KiviLayer) for layer in layers):
            raise ValueError("model config has no supported full-attention KV layers")
        super().__init__(layers=layers)

    @property
    def nbytes(self):
        """Persistent KIVI tensor bytes, excluding preserved linear recurrent states."""
        return sum(layer.nbytes for layer in self.layers if isinstance(layer, KiviLayer))

    def crop(self, *args, **kwargs):
        # Fail before a hybrid native layer can be mutated.
        raise NotImplementedError("KIVI cache does not support rollback/speculative decoding")
