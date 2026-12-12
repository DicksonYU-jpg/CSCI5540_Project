# Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
# Modifications Copyright 2026 CSCI5540_Project contributors.
# Licensed under Apache-2.0; see LICENSE and NOTICE in this directory.
"""Instance-local HF Qwen3.5 adapter, validated with Transformers 5.24.1.
Projection/convolution/readout sequence follows HF modeling_qwen3_5.py
(Copyright Qwen Team/Hugging Face, Apache-2.0); recurrent core is replaced.
Single stream, batch=1, text-only, token-at-a-time eager inference only.
"""
import types
import torch
import torch.nn.functional as F
from .core import LeapConfig, WindowState


class LeapQuantAdapter:
    def __init__(self, model, config, capture=False):
        self.model, self.config, self.capture = model, config, capture
        self.states, self.traces, self.originals = {}, {}, []
        self.cache = None

    def __enter__(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
        modules=[m for m in self.model.modules() if isinstance(m,Qwen3_5GatedDeltaNet)]
        if not modules:
            raise ValueError('No supported Qwen3.5 GatedDeltaNet layers found')
        if isinstance(self.config,dict):
            expected={m.layer_idx for m in modules}
            if set(self.config)!=expected or not all(isinstance(c,LeapConfig) for c in self.config.values()):
                raise ValueError('Per-layer config must map exactly all integer linear layer IDs to LeapConfig values')
        elif not isinstance(self.config,LeapConfig):
            raise ValueError('Expected LeapConfig or a complete per-layer config mapping')
        for module in modules:
            self.originals.append((module,module.forward))
            module.forward=types.MethodType(self._make_forward(),module)
        return self

    def __exit__(self, *args):
        for module, original in self.originals:
            module.forward = original
        self.originals.clear()

    def reset(self):
        self.states.clear()
        self.traces.clear()
        self.cache = None

    def _make_forward(self):
        owner = self
        def forward(module, hidden_states, cache=None, attention_mask=None, **kwargs):
            from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_update
            if torch.is_grad_enabled():
                raise ValueError('LeapQuant reference requires torch.no_grad/inference_mode')
            if hidden_states.shape[:2] != (1, 1) or cache is None:
                raise ValueError('Use batch=1, one token per call, and use_cache=True')
            if attention_mask is not None and not bool(attention_mask.all()):
                raise ValueError('Padding is unsupported; use an unpadded single stream')
            if owner.cache is not None and owner.cache is not cache:
                raise ValueError('New cache: call adapter.reset() before a new stream')
            owner.cache = cache
            idx = module.layer_idx
            mixed = module.in_proj_qkv(hidden_states).transpose(1, 2)
            conv_state = cache.get_conv_state(idx, state_idx=0)
            if conv_state is None:
                # Use HF initialization/bookkeeping, then perform the same one-token convolution.
                cache.update_conv_state(torch.zeros_like(mixed), idx, conv_kernel_size=module.conv_kernel_size)
                conv_state = cache.get_conv_state(idx, state_idx=0)
            mixed = causal_conv1d_update(mixed, conv_state, module.conv1d.weight.squeeze(1),
                                         module.conv1d.bias, module.activation).transpose(1, 2)
            q, k, v = torch.split(mixed, [module.key_dim, module.key_dim, module.value_dim], -1)
            q = q.reshape(1, module.num_k_heads, module.head_k_dim).float()
            k = k.reshape_as(q).float()
            v = v.reshape(1, module.num_v_heads, module.head_v_dim).float()
            if module.num_v_heads != module.num_k_heads:
                q = q.repeat_interleave(module.num_v_heads // module.num_k_heads, 1)
                k = k.repeat_interleave(module.num_v_heads // module.num_k_heads, 1)
            q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / module.head_k_dim ** 0.5
            k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
            beta = module.in_proj_b(hidden_states).sigmoid()[:, 0].float()
            g = (-module.A_log.float().exp() * F.softplus(module.in_proj_a(hidden_states).float() + module.dt_bias))[:, 0]
            state = owner.states.get(idx)
            if state is None:
                state = owner.states[idx] = WindowState(owner.config[idx] if isinstance(owner.config, dict) else owner.config, idx)
            if owner.capture:
                owner.traces.setdefault(idx, []).append(tuple(x.detach().cpu().clone() for x in (q, k, v, g, beta)))
            out = state.step(q, k, v, g, beta).to(hidden_states.dtype)
            z = module.in_proj_z(hidden_states).reshape(-1, module.head_v_dim)
            out = module.norm(out.reshape(-1, module.head_v_dim), z).reshape(1, 1, -1)
            return module.out_proj(out)
        return forward
