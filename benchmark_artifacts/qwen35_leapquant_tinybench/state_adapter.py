"""State-only precision controls for Transformers 5.6.2 Qwen3.5 generation.

Native batched prompt prefill is shared by all modes. The projection, convolution,
full-attention KV, and model weights are unchanged. Decode computes recurrence in
FP32; state storage is FP32, per-step BF16, or windowed LeapQuant. LeapQuant
reconstructs from the quantized boundary and pending rank-one updates without a
persistent dense shadow. Neither quantized matmul nor low-bit packing is used.
"""
import weakref

import torch

if __package__:
    from .compress_state import compress, FORMAT
else:
    from compress_state import compress, FORMAT


WINDOW = 16
RANKS = {8: 4, 6: 6, 4: 6}
MODES = ("fp32", "bf16", "leap8", "leap6", "leap4")


def tensor_bytes(t):
    return 0 if t is None else t.numel() * t.element_size()


def dense_update(state, k, v, gate, beta):
    """The native study's FP32 reference transition, also used in calibration."""
    decayed = state.float() * gate.exp()[..., None, None]
    correction = (v - (k.unsqueeze(-2) @ decayed).squeeze(-2)) * beta.unsqueeze(-1)
    return torch.baddbmm(
        decayed.flatten(0, 1), k.flatten(0, 1).unsqueeze(-1), correction.flatten(0, 1).unsqueeze(-2),
    ).view_as(decayed)


class _Window:
    def __init__(self, bits, size, rank=None, observe=None):
        self.bits = bits
        self.size = size
        self.rank = RANKS[bits] if rank is None else rank
        self.observe = observe
        self.boundary = None
        self.buffer = None
        self.pending = 0
        self.boundaries = 0

    def start(self, state):
        self.boundary = compress(state, self.bits, self.rank)
        if self.observe:
            self.observe(state, self.boundary)
        self.boundaries += 1
        self.pending = 0
        if self.buffer is None:
            batch, heads, dk, dv = state.shape
            self.buffer = (
                state.new_empty((batch, heads, self.size)),
                state.new_empty((batch, heads, dk, self.size)),
                state.new_empty((batch, heads, self.size, dv)),
            )

    @staticmethod
    def _readout(q, state):
        return (q.unsqueeze(-2) @ state).squeeze(-2)

    def materialize(self):
        if self.boundary is None:
            raise RuntimeError("Missing prefill recurrent state for LeapQuant")
        logs, keys, updates = self.buffer
        n = self.pending
        old = self.boundary.restore()
        if n:
            prefix = logs[..., :n]
            # Each saved correction is propagated only by decays AFTER its own
            # update. Summing in log space also avoids dividing by underflow.
            suffix = prefix.flip(-1).cumsum(-1).flip(-1)
            after = torch.cat((suffix[..., 1:], torch.zeros_like(suffix[..., :1])), dim=-1)
            old.mul_(suffix[..., :1, None].exp())
            old.add_((keys[..., :n] * after.exp().unsqueeze(-2)) @ updates[..., :n, :])
        return old

    def step(self, q, k, v, gate, beta):
        old = self.materialize()
        logs, keys, updates = self.buffer
        n = self.pending
        old.mul_(gate.exp()[..., None, None])
        correction = (v - self._readout(k, old)) * beta.unsqueeze(-1)
        new = torch.baddbmm(
            old.flatten(0, 1), k.flatten(0, 1).unsqueeze(-1), correction.flatten(0, 1).unsqueeze(-2),
        ).view_as(old)
        output = self._readout(q, new)
        if n + 1 == self.size:
            self.start(new)
        else:
            logs[..., n].copy_(gate)
            keys[..., n].copy_(k)
            updates[..., n, :].copy_(correction)
            self.pending += 1
        return output

    def bytes(self):
        if self.boundary is None:
            return 0, 0, 0
        buf = sum(tensor_bytes(t) for t in self.buffer)
        return self.boundary.actual_bytes + buf, self.boundary.logical_bytes + buf, buf


class StateAdapter:
    def __init__(self, model, mode, window=WINDOW, *, policies=None, rank=None, capture=None, window_factory=None):
        if mode not in MODES:
            raise ValueError(f"Unsupported state mode: {mode}")
        if type(window) is not int or window < 1:
            raise ValueError(f"Invalid window length: {window}")
        self.model, self.mode = model, mode
        self.bits = int(mode[4:]) if mode.startswith("leap") else None
        self.window = window
        if rank is not None and (type(rank) is not int or rank < 0):
            raise ValueError("Invalid compensator rank")
        self.rank, self.capture = rank, capture
        self.window_factory = window_factory
        self.policies = None if policies is None else {str(k): dict(v) for k, v in policies.items()}
        if policies is not None and len(self.policies) != len(policies):
            raise ValueError("Duplicate normalized policy layer IDs")
        if policies is not None and self.bits is None:
            raise ValueError("Per-layer policies require a LeapQuant mode")
        self.storage = torch.bfloat16 if mode == "bf16" else torch.float32
        self.originals = []
        self.reset()

    def reset(self):
        self.cache = None
        self.layers = {}
        self.windows = {}
        self.decode_steps = {}

    def __enter__(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, l2norm
        modules = [m for m in self.model.modules() if isinstance(m, Qwen3_5GatedDeltaNet)]
        config = self.model.config.get_text_config()
        expected = {i for i, kind in enumerate(config.layer_types) if kind == "linear_attention"}
        if not expected or {m.layer_idx for m in modules} != expected or len(modules) != len(expected):
            raise ValueError("Linear layer discovery differs from the model configuration")
        if self.originals:
            raise RuntimeError("Adapter is already entered")
        for m in modules:
            if (m.num_v_heads % m.num_k_heads or m.num_k_heads != config.linear_num_key_heads
                    or m.num_v_heads != config.linear_num_value_heads
                    or m.head_k_dim != config.linear_key_head_dim or m.head_v_dim != config.linear_value_head_dim):
                raise ValueError("Unsupported grouped-head geometry")
        self.geometry = {m.layer_idx: (m.num_v_heads, m.head_k_dim, m.head_v_dim) for m in modules}
        if self.policies is not None:
            if set(self.policies) != {str(i) for i in expected}:
                raise ValueError("Policy must cover exactly all linear layers")
            for entry in self.policies.values():
                if (set(entry) != {"bits", "window"} or type(entry["bits"]) is not int
                        or entry["bits"] not in (4, 6, 8) or type(entry["window"]) is not int or entry["window"] < 1):
                    raise ValueError("Invalid per-layer policy")
        # All arms use identical math for dense one-step recurrence. This also
        # avoids relying on a fused kernel supporting BF16 initial state.
        for module in modules:
            original = module.recurrent_gated_delta_rule
            self.originals.append((module, original))
            module.recurrent_gated_delta_rule = self._decoder(module.layer_idx, l2norm)
        return self

    def __exit__(self, *args):
        for module, original in self.originals:
            module.recurrent_gated_delta_rule = original
        self.originals.clear()
        self.reset()

    def make_cache(self):
        from transformers.cache_utils import DynamicCache

        if not self.originals or self.cache is not None:
            raise RuntimeError("Use an entered adapter and reset it before every batch")
        self.cache = DynamicCache(config=self.model.config.get_text_config())
        if len(self.cache.layers) != len(self.model.config.get_text_config().layer_types):
            raise ValueError("Unexpected native cache layer count")
        self.layers = {m.layer_idx: self.cache.layers[m.layer_idx] for m, _ in self.originals}
        for idx, kind in enumerate(self.model.config.get_text_config().layer_types):
            required = ('conv_states', 'recurrent_states') if kind == 'linear_attention' else ('keys', 'values')
            if any(not hasattr(self.cache.layers[idx], name) for name in required):
                raise ValueError("Unsupported native cache shape/interface")
        self.decode_steps = dict.fromkeys(self.layers, 0)
        for idx, layer in self.layers.items():
            if self.bits is not None:
                entry = self.policies[str(idx)] if self.policies else dict(bits=self.bits, window=self.window)
                window = self.windows[idx] = (self.window_factory(idx, entry) if self.window_factory else
                                             _Window(entry['bits'], entry['window'], self.rank))

                def update(state, *, window=window, idx=idx, **kwargs):
                    # The first call hands off the native prefill final state.
                    # Decode maintains the window itself and returns no dense state.
                    if state is not None:
                        if window.boundary is not None:
                            raise RuntimeError("Chunked prefill is not supported by this adapter")
                        self._validate_state(idx, state)
                        if self.capture:
                            self.capture(idx, "initial", state.float())
                        window.start(state.float())
                    return None
            else:
                target = weakref.ref(layer)
                dtype = self.storage

                def update(state, *, target=target, dtype=dtype, idx=idx, **kwargs):
                    target_layer = target()
                    self._validate_state(idx, state)
                    if self.capture and not self.decode_steps[idx]:
                        self.capture(idx, "initial", state.float())
                    target_layer.recurrent_states = state.to(dtype=dtype)
                    target_layer.is_recurrent_states_initialized = True
                    return target_layer.recurrent_states
            layer.update_recurrent_state = update
        return self.cache

    def _validate_state(self, idx, state):
        if (state is None or state.ndim != 4 or tuple(state.shape[1:]) != self.geometry[idx]
                or not state.is_floating_point() or state.shape[0] != self.layers[idx].conv_states.shape[0]):
            raise ValueError(f"Invalid recurrent state shape at layer {idx}")

    def _decoder(self, idx, l2norm):
        def decode(query, key, value, g, beta, initial_state, output_final_state,
                   use_qk_l2norm_in_kernel=False, **kwargs):
            if query.shape[1] != 1 or not output_final_state or idx not in self.layers or kwargs:
                raise RuntimeError("Expected one cached decode token using the pinned HF interface")
            if use_qk_l2norm_in_kernel:
                query = l2norm(query, dim=-1, eps=1e-6)
                key = l2norm(key, dim=-1, eps=1e-6)
            q, k, v, gate, b = [x[:, 0].float() for x in (query, key, value, g, beta)]
            q = q * (q.shape[-1] ** -0.5)
            h, dk, dv = self.geometry[idx]
            if (q.shape != k.shape or q.shape[1:] != (h, dk) or v.shape != (*q.shape[:2], dv)
                    or gate.shape != q.shape[:2] or b.shape != gate.shape):
                raise ValueError("Invalid recurrent input geometry")
            if self.capture:
                self.capture(idx, "step", (q, k, v, gate, b))
            if self.bits is not None:
                out = self.windows[idx].step(q, k, v, gate, b)
                state = None
            else:
                if initial_state is None or initial_state.dtype != self.storage:
                    raise RuntimeError("Unexpected recurrent-state storage dtype")
                state = dense_update(initial_state, k, v, gate, b)
                out = _Window._readout(q, state)
            self.decode_steps[idx] += 1
            return out[:, None].to(query.dtype), state
        return decode

    def stats(self):
        if not self.layers or len(set(self.decode_steps.values())) != 1:
            raise RuntimeError("Missing or inconsistent linear-layer decode telemetry")
        first = next(iter(self.layers.values()))
        if self.bits is None:
            states = [l.recurrent_states for l in self.layers.values()]
            dtypes = {s.dtype for s in states if s is not None}
            if dtypes != {self.storage} or any(s is None for s in states):
                raise RuntimeError(f"Unexpected recurrent cache dtypes: {dtypes}")
            actual = logical = sum(tensor_bytes(s) for s in states)
            dtype = str(states[0].dtype).split(".")[-1]
            boundaries = 0
            buffer_bytes = 0
        else:
            if any(l.recurrent_states is not None for l in self.layers.values()):
                raise RuntimeError("Unintended dense shadow state")
            ws = list(self.windows.values())
            if any(w.boundary is None or w.boundary.codes.dtype != torch.int8 for w in ws):
                raise RuntimeError("Missing int8-container LeapQuant state")
            actual, logical, buffer_bytes = map(sum, zip(*(w.bytes() for w in ws)))
            dtype = "int8"
            boundaries = sum(w.boundaries for w in ws)
        bit_values = {entry['bits'] for entry in self.policies.values()} if self.policies else {self.bits}
        window_values = {entry['window'] for entry in self.policies.values()} if self.policies else {self.window}
        return {
            "mode": self.mode, "linear_layers": len(self.layers),
            "recurrent_state_dtype": dtype, "code_bits": next(iter(bit_values)) if len(bit_values) == 1 else None,
            "state_quantized": self.bits is not None,
            "quantization_boundaries": boundaries, "decode_steps": min(self.decode_steps.values()),
            "batch_size": first.conv_states.shape[0], "recurrent_state_bytes": actual,
            "logical_packed_state_bytes": logical,
            "window": next(iter(window_values)) if self.bits and len(window_values) == 1 else None,
            "compensators": (self.rank if self.rank is not None else RANKS.get(self.bits)) if self.bits else None,
            "format": FORMAT if self.bits else "fp32" if self.storage == torch.float32 else "bf16",
            "effective_layers": self.policies,
            "correction_buffer_bytes": buffer_bytes,
        }
