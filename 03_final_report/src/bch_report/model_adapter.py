"""Unified Linear-Attention Model Adapter for GDN (Qwen3.5) and KDA (Kimi-K3 / Ling-3.0-tiny).

Intercepts linear-attention recurrence cleanly at the module level without
modifying model weights or full-attention KV caches, supporting:
  1. State snapshot extraction (Exp 1 cross-head & Exp 2 cross-length)
  2. Single-pass WikiText-2 calibration statistics collection (BCH-Alt & DAMP)
  3. Per-window (W=16) quantized sequence evaluation with exact State MSE &
     Linear-Attention Block Output MSE tracking (Exp 3A)
  4. Autoregressive per-window quantized decoding without dense shadow (Exp 3B)
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .calibration import CalibrationStatsCollector
from .quantizers import BaseStateQuantizer
from .windowed_state import (
    SequenceMetrics,
    WindowedDecodeState,
    dense_delta_step,
    l2norm,
    run_windowed_sequence,
)


@dataclass
class LinearLayerInfo:
    layer_idx: int
    arch: str  # "gdn" or "kda"
    module: nn.Module
    num_heads: int
    dk: int
    dv: int
    M_j: torch.Tensor  # [H, dv] downstream projection energy ||W_O[:, j] * norm_j||_2^2
    uv: Optional[torch.Tensor] = None  # [H, dv, dv] orthonormal eigenvectors of G_O = W_O^T W_O (BCH-v3)
    eigvals: Optional[torch.Tensor] = None  # [H, dv] eigenvalues of G_O (BCH-v3)


def compute_downstream_gram(
    out_proj: nn.Linear,
    norm_module: Optional[nn.Module],
    num_heads: int,
    dv: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute diagonal M_j AND full per-head downstream Gram eigendecomposition (U_v, eigvals).

    G_O[h] = (W_O_h diag(norm_h))^T (W_O_h diag(norm_h)) = U_v[h] diag(eigvals[h]) U_v[h]^T
    """
    w = out_proj.weight.detach().float()  # [hidden_size, num_heads * dv]
    w_h = w.reshape(w.shape[0], num_heads, dv)  # [D_model, H, dv]
    if norm_module is not None and hasattr(norm_module, "weight") and norm_module.weight is not None:
        nw = norm_module.weight.detach().float()
        if nw.numel() == dv:
            w_h = w_h * nw.view(1, 1, dv)
        elif nw.numel() == num_heads * dv:
            w_h = w_h * nw.reshape(1, num_heads, dv)
    m_diag = w_h.square().sum(dim=0).cpu().double()  # [H, dv]
    # Full per-head Gram matrix [H, dv, dv]
    gram = torch.einsum("nhd,nhe->hde", w_h, w_h).cpu().double()
    gram = 0.5 * (gram + gram.transpose(-1, -2))
    eigvals, uv = torch.linalg.eigh(gram)
    eigvals = eigvals.clamp_min(1e-12)
    return m_diag, uv, eigvals


def compute_downstream_M_j(
    out_proj: nn.Linear,
    norm_module: Optional[nn.Module],
    num_heads: int,
    dv: int,
) -> torch.Tensor:
    """Compute per-head value-channel downstream output projection sensitivity M_j.

    Accounts for both `out_proj` weight columns ||W_O[:, j]||_2^2 and the
    preceding Gated RMSNorm weight (as derived in Step 4 of the BCH-Alt PDF).
    """
    w = out_proj.weight.detach().float()  # [hidden_size, num_heads * dv]
    col_energy = w.square().sum(dim=0).reshape(num_heads, dv)  # [H, dv]
    if norm_module is not None and hasattr(norm_module, "weight") and norm_module.weight is not None:
        nw = norm_module.weight.detach().float()
        if nw.numel() == dv:
            col_energy = col_energy * nw.square().unsqueeze(0)
        elif nw.numel() == num_heads * dv:
            col_energy = col_energy * nw.square().reshape(num_heads, dv)
    return col_energy.cpu().double()


def compute_kda_log_decay(
    g_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = None,
) -> torch.Tensor:
    """Compute KDA channel-wise log-decay g_{t,u} <= 0 of shape [B, T, H, dk].

    Matches fla's `fused_kda_gate`:
        g = -exp(A_log) * softplus(g_raw + dt_bias)
    with optional lower_bound scaling when `safe_gate` / `lower_bound` is set.
    """
    gf = g_raw.float()
    if dt_bias is not None:
        bias = dt_bias.float().to(gf.device)
        if bias.ndim == 1 and bias.numel() == gf.shape[-2] * gf.shape[-1]:
            bias = bias.reshape(1, 1, gf.shape[-2], gf.shape[-1])
        gf = gf + bias
    a_exp = A_log.float().to(gf.device).exp()
    while a_exp.ndim < gf.ndim:
        if a_exp.ndim == 1:
            a_exp = a_exp.reshape(1, 1, -1, 1)
        else:
            a_exp = a_exp.unsqueeze(-1)
    if lower_bound is not None:
        # Bounded sigmoid gate in [lower_bound, 0]
        g = lower_bound * torch.sigmoid(a_exp * gf)
    else:
        g = -a_exp * F.softplus(gf)
    return g


def discover_linear_attention_layers(model: nn.Module) -> List[LinearLayerInfo]:
    """Auto-discover all GDN (Qwen3.5) or KDA (Kimi-K3 / Ling-3.0-tiny) layers."""
    layers: List[LinearLayerInfo] = []
    for _, module in model.named_modules():
        cls_name = type(module).__name__
        if "GatedDeltaNet" in cls_name:
            layer_idx = int(getattr(module, "layer_idx", len(layers)))
            num_heads = int(getattr(module, "num_v_heads", getattr(module, "num_k_heads", 16)))
            dk = int(getattr(module, "head_k_dim", 128))
            dv = int(getattr(module, "head_v_dim", 128))
            M_j, uv, eigvals = compute_downstream_gram(module.out_proj, getattr(module, "norm", None), num_heads, dv)
            layers.append(LinearLayerInfo(layer_idx, "gdn", module, num_heads, dk, dv, M_j, uv=uv, eigvals=eigvals))
        elif "KimiDeltaAttention" in cls_name:
            layer_idx = int(getattr(module, "layer_idx", len(layers)))
            num_heads = int(getattr(module, "num_heads", getattr(module, "num_k_heads", 16)))
            dk = int(getattr(module, "head_k_dim", getattr(module, "head_dim", 128)))
            dv = int(getattr(module, "head_dim", dk))
            M_j, uv, eigvals = compute_downstream_gram(module.o_proj, getattr(module, "o_norm", None), num_heads, dv)
            layers.append(LinearLayerInfo(layer_idx, "kda", module, num_heads, dk, dv, M_j, uv=uv, eigvals=eigvals))
    layers.sort(key=lambda info: info.layer_idx)
    return layers


class LinearAttentionAdapter:
    """Context manager hooking GDN / KDA layers for calibration, diagnostics, or quantized inference.

    Modes:
      - `quantizers=None`: Exact FP32 recurrence (used for calibration, state snapshots, or ceiling)
      - `quantizers={layer_idx: BaseStateQuantizer}`: Per-window (`window_size=16`) quantized state
      - `collect_metrics=True`: Tracks paired State MSE and Linear-Attention Block Output MSE
      - `collector=CalibrationStatsCollector(...)`: Accumulates E, Q, rho, M, DAMP risk online
      - `snapshot_steps=[128, ...]`: Captures S_t at chosen token lengths for selected `snapshot_layers`
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        quantizers: Optional[Dict[int, BaseStateQuantizer]] = None,
        window_size: int = 16,
        collect_metrics: bool = False,
        sensitivity_weights: Optional[Dict[int, torch.Tensor]] = None,
        collector: Optional[CalibrationStatsCollector] = None,
        snapshot_steps: Optional[Sequence[int]] = None,
        snapshot_layers: Optional[Sequence[int]] = None,
        autoregressive_decode: bool = False,
        fisher_mode: bool = False,
    ) -> None:
        self.model = model
        self.layer_infos = discover_linear_attention_layers(model)
        if not self.layer_infos:
            raise RuntimeError(
                f"No GatedDeltaNet or KimiDeltaAttention layers discovered in {type(model).__name__}"
            )
        self.arch = self.layer_infos[0].arch
        self.quantizers = quantizers or {}
        self.window_size = int(window_size)
        self.collect_metrics = bool(collect_metrics)
        self.sensitivity_weights = sensitivity_weights or {}
        self.collector = collector
        self.snapshot_steps = list(snapshot_steps) if snapshot_steps else []
        self.snapshot_layers = set(int(i) for i in snapshot_layers) if snapshot_layers is not None else None
        self.autoregressive_decode = bool(autoregressive_decode)
        self.fisher_mode = bool(fisher_mode)

        self._orig_forwards: Dict[int, Any] = {}
        self.metrics: Dict[int, SequenceMetrics] = {}
        self.snapshots: Dict[int, Dict[int, torch.Tensor]] = {}
        self.decode_states: Dict[int, WindowedDecodeState] = {}

        if self.collector is not None:
            for info in self.layer_infos:
                self.collector.register_layer(
                    info.layer_idx,
                    info.num_heads,
                    info.dk,
                    info.dv,
                    info.M_j,
                    uv=info.uv,
                    eigvals=info.eigvals,
                )

    def reset_decode_states(self) -> None:
        self.decode_states.clear()
        for q in self.quantizers.values():
            if hasattr(q, "reset_state"):
                q.reset_state()

    def reset_metrics(self) -> None:
        self.metrics.clear()
        self.snapshots.clear()

    def _accumulate_metrics(self, layer_idx: int, m: SequenceMetrics) -> None:
        if layer_idx not in self.metrics:
            self.metrics[layer_idx] = SequenceMetrics()
        dst = self.metrics[layer_idx]
        dst.state_mse_sum += m.state_mse_sum
        dst.state_ref_energy_sum += m.state_ref_energy_sum
        dst.weighted_state_mse_sum += m.weighted_state_mse_sum
        dst.weighted_state_ref_sum += m.weighted_state_ref_sum
        dst.weighted_state_count += m.weighted_state_count
        dst.state_count += m.state_count
        dst.output_mse_sum += m.output_mse_sum
        dst.output_ref_energy_sum += m.output_ref_energy_sum
        dst.output_cos_sum += m.output_cos_sum
        dst.output_count += m.output_count
        dst.boundary_count += m.boundary_count
        dst.effective_bits_sum += m.effective_bits_sum

    def aggregate_metrics(self) -> Dict[str, float]:
        if not self.metrics:
            return {}
        total = SequenceMetrics()
        for m in self.metrics.values():
            total.state_mse_sum += m.state_mse_sum
            total.state_ref_energy_sum += m.state_ref_energy_sum
            total.weighted_state_mse_sum += m.weighted_state_mse_sum
            total.weighted_state_ref_sum += m.weighted_state_ref_sum
            total.weighted_state_count += m.weighted_state_count
            total.state_count += m.state_count
            total.output_mse_sum += m.output_mse_sum
            total.output_ref_energy_sum += m.output_ref_energy_sum
            total.output_cos_sum += m.output_cos_sum
            total.output_count += m.output_count
            total.boundary_count += m.boundary_count
            total.effective_bits_sum += m.effective_bits_sum
        return total.summary()

    def _run_core(
        self,
        info: LinearLayerInfo,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: Optional[torch.Tensor],
        *,
        use_qk_l2norm: bool = True,
        transpose_state_layout: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Execute recurrence (sequence or 1-token autoregressive decode) with active hooks."""
        idx = info.layer_idx
        quantizer = self.quantizers.get(idx)
        seq_len = query.shape[1]

        # Standardize initial_state layout to [B, H, dk, dv]
        init_s = initial_state
        if init_s is not None and transpose_state_layout:
            init_s = init_s.transpose(-1, -2).contiguous()

        # Autoregressive 1-token decode with compressed boundary + W-token vector buffer
        if self.autoregressive_decode and seq_len == 1 and quantizer is not None and idx in self.decode_states:
            qf = l2norm(query[:, 0].float(), dim=-1, eps=1e-6) * (info.dk ** -0.5) if use_qk_l2norm else query[:, 0].float() * (info.dk ** -0.5)
            kf = l2norm(key[:, 0].float(), dim=-1, eps=1e-6) if use_qk_l2norm else key[:, 0].float()
            vf = value[:, 0].float()
            gf = g[:, 0].float()
            bf = beta[:, 0].float()
            out_1 = self.decode_states[idx].step(qf, kf, vf, gf, bf)
            return out_1.unsqueeze(1).to(dtype=query.dtype), None

        # Calibration token-level statistics
        q_cal = None
        if self.collector is not None:
            q_cal = l2norm(query.float(), dim=-1, eps=1e-6) * (info.dk ** -0.5) if use_qk_l2norm else query.float() * (info.dk ** -0.5)
            if not self.fisher_mode:
                k_cal = l2norm(key.float(), dim=-1, eps=1e-6) if use_qk_l2norm else key.float()
                self.collector.record_tokens(idx, q_cal, k_cal, g.float().exp(), beta.float())

        want_snaps = self.snapshot_steps if (self.snapshot_layers is None or idx in self.snapshot_layers) else None

        def _on_boundary(_step: int, state_fp32: torch.Tensor) -> None:
            if self.collector is not None and not self.fisher_mode:
                self.collector.record_state(idx, state_fp32)

        # In autoregressive decode prefill, quantize after prefill to start decode window
        prefill_quantizer = None if (self.autoregressive_decode and seq_len > 1) else quantizer
        if self.fisher_mode and self.collector is not None:
            with torch.no_grad():
                out, final_state, seq_metrics, snaps = run_windowed_sequence(
                    query,
                    key,
                    value,
                    g,
                    beta,
                    initial_state=init_s,
                    quantizer=None,
                    window_size=self.window_size,
                    use_qk_l2norm=use_qk_l2norm,
                    scale_q=True,
                    collect_metrics=False,
                )
            out = out.detach().requires_grad_(True)
            q_saved = q_cal.detach()
            collector_ref = self.collector
            layer_id = idx

            def _grad_hook(grad: torch.Tensor) -> None:
                collector_ref.record_fisher(layer_id, q_saved, grad)

            out.register_hook(_grad_hook)
        else:
            out, final_state, seq_metrics, snaps = run_windowed_sequence(
                query,
                key,
                value,
                g,
                beta,
                initial_state=init_s,
                quantizer=prefill_quantizer,
                window_size=self.window_size,
                use_qk_l2norm=use_qk_l2norm,
                scale_q=True,
                collect_metrics=self.collect_metrics,
                sensitivity_weights=self.sensitivity_weights.get(idx),
                snapshot_steps=want_snaps,
                on_boundary_state=_on_boundary if self.collector is not None else None,
            )

        if seq_metrics is not None:
            self._accumulate_metrics(idx, seq_metrics)
        if snaps:
            self.snapshots[idx] = snaps

        if self.autoregressive_decode and seq_len > 1 and quantizer is not None:
            ws = WindowedDecodeState(quantizer=quantizer, window_size=self.window_size, is_kda=(info.arch == "kda"))
            ws.start(final_state)
            self.decode_states[idx] = ws
            # Return a lightweight dummy tensor or None so HF cache knows layer is initialized
            return out, None

        if transpose_state_layout and final_state is not None:
            final_state = final_state.transpose(-1, -2).contiguous()
        return out, final_state

    def _wrap_gdn_forward(self, info: LinearLayerInfo):
        module = info.module
        mod_py = sys.modules[type(module).__module__]
        apply_mask_fn = getattr(mod_py, "apply_mask_to_padding_states", None)
        causal_conv1d_fn = getattr(mod_py, "causal_conv1d_forward", None)

        def hooked_forward(
            hidden_states: torch.Tensor,
            cache: Any = None,
            attention_mask: Optional[torch.Tensor] = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            if "cache_params" in kwargs and cache is None:
                cache = kwargs.pop("cache_params")
            if apply_mask_fn is not None:
                hidden_states = apply_mask_fn(hidden_states, attention_mask)

            batch_size, seq_len, _ = hidden_states.shape
            if cache is not None:
                if hasattr(cache, "get_recurrent_state"):
                    recurrent_state = cache.get_recurrent_state(module.layer_idx, state_idx=0)
                else:
                    recurrent_state = cache.recurrent_states[module.layer_idx]
            else:
                recurrent_state = None

            mixed_qkv = module.in_proj_qkv(hidden_states).transpose(1, 2)
            z = module.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, module.head_v_dim)
            b = module.in_proj_b(hidden_states)
            a = module.in_proj_a(hidden_states)

            if causal_conv1d_fn is not None:
                mixed_qkv = causal_conv1d_fn(
                    module.conv1d, mixed_qkv, cache, module.layer_idx, activation=module.activation, **kwargs
                )
            else:
                mixed_qkv = F.silu(module.conv1d(mixed_qkv)[:, :, :seq_len])

            mixed_qkv = mixed_qkv.transpose(1, 2)
            query, key, value = torch.split(mixed_qkv, [module.key_dim, module.key_dim, module.value_dim], dim=-1)
            query = query.reshape(batch_size, seq_len, -1, module.head_k_dim)
            key = key.reshape(batch_size, seq_len, -1, module.head_k_dim)
            value = value.reshape(batch_size, seq_len, -1, module.head_v_dim)

            # GQA / repeat_interleave if num_v_heads > num_k_heads (e.g., Qwen3.5-9B!)
            if query.shape[2] != value.shape[2]:
                rep = value.shape[2] // query.shape[2]
                query = query.repeat_interleave(rep, dim=2)
                key = key.repeat_interleave(rep, dim=2)

            beta = b.sigmoid()
            g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)

            core_attn_out, last_recurrent_state = self._run_core(
                info, query, key, value, g, beta, recurrent_state, use_qk_l2norm=True, transpose_state_layout=False
            )

            if cache is not None:
                if last_recurrent_state is None:
                    # Keep cache marked as initialized with a 1-element sentinel if decode_states owns the state
                    sentinel = torch.zeros((batch_size, 1, 1, 1), dtype=torch.float32, device=hidden_states.device)
                else:
                    sentinel = last_recurrent_state
                if hasattr(cache, "update_recurrent_state"):
                    cache.update_recurrent_state(sentinel, module.layer_idx)
                elif hasattr(cache, "recurrent_states"):
                    cache.recurrent_states[module.layer_idx] = sentinel

            core_attn_out = core_attn_out.reshape(-1, module.head_v_dim)
            z = z.reshape(-1, module.head_v_dim)
            core_attn_out = module.norm(core_attn_out, z)
            core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
            return module.out_proj(core_attn_out)

        return hooked_forward

    def _wrap_kda_forward(self, info: LinearLayerInfo):
        module = info.module
        is_kimi_k3 = hasattr(module, "gate_lower_bound") or hasattr(module, "use_full_rank_gate")

        def hooked_forward(
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            cache_params: Any = None,
            past_key_value: Any = None,
            **kwargs: Any,
        ):
            cache = cache_params if cache_params is not None else past_key_value
            use_cache = cache is not None
            batch_size, q_len, _ = hidden_states.shape
            if attention_mask is not None and attention_mask.ndim == 2 and q_len > 1:
                hidden_states = hidden_states * attention_mask[:, -q_len:].unsqueeze(-1).to(hidden_states.dtype)

            conv_state_q = conv_state_k = conv_state_v = None
            recurrent_state = None

            if use_cache:
                if hasattr(cache, "conv_states") and cache.conv_states[module.layer_idx] is not None:
                    conv_state_q, conv_state_k, conv_state_v = cache.conv_states[module.layer_idx]
                    recurrent_state = cache.recurrent_states[module.layer_idx]
                elif hasattr(cache, "layers"):
                    while len(cache.layers) <= module.layer_idx:
                        from transformers.cache_utils import DynamicLayer
                        cache.layers.append(DynamicLayer())
                    if cache.layers[module.layer_idx].keys is not None:
                        recurrent_state = cache.layers[module.layer_idx].keys.to(hidden_states.device)
                    if cache.layers[module.layer_idx].values is not None:
                        conv_state_q, conv_state_k, conv_state_v = cache.layers[module.layer_idx].values

            q, conv_state_q = module.q_conv1d(x=module.q_proj(hidden_states), cache=conv_state_q, output_final_state=use_cache)
            k, conv_state_k = module.k_conv1d(x=module.k_proj(hidden_states), cache=conv_state_k, output_final_state=use_cache)
            v, conv_state_v = module.v_conv1d(x=module.v_proj(hidden_states), cache=conv_state_v, output_final_state=use_cache)

            if getattr(module, "no_kda_lora", False):
                g_raw = module.f_proj(hidden_states)
            else:
                g_raw = module.f_b_proj(module.f_a_proj(hidden_states))

            q = q.reshape(batch_size, q_len, info.num_heads, info.dk)
            k = k.reshape(batch_size, q_len, info.num_heads, info.dk)
            v = v.reshape(batch_size, q_len, info.num_heads, info.dv)
            g_raw = g_raw.reshape(batch_size, q_len, info.num_heads, info.dk)

            beta = module.b_proj(hidden_states).float().sigmoid()
            lower_bound = getattr(module, "gate_lower_bound", getattr(module, "lower_bound", None))
            g = compute_kda_log_decay(g_raw, module.A_log, getattr(module, "dt_bias", None), lower_bound=lower_bound)

            o, new_state = self._run_core(
                info,
                q,
                k,
                v,
                g,
                beta,
                recurrent_state,
                use_qk_l2norm=True,
                transpose_state_layout=is_kimi_k3,
            )

            if use_cache:
                sentinel = new_state if new_state is not None else torch.zeros((batch_size, 1, 1, 1), dtype=torch.float32, device=hidden_states.device)
                if hasattr(cache, "recurrent_states"):
                    cache.recurrent_states[module.layer_idx] = sentinel
                    cache.conv_states[module.layer_idx] = (conv_state_q, conv_state_k, conv_state_v)
                elif hasattr(cache, "layers"):
                    cache.layers[module.layer_idx].keys = sentinel
                    cache.layers[module.layer_idx].values = (conv_state_q, conv_state_k, conv_state_v)

            # Output gated RMSNorm + projection
            if getattr(module, "use_full_rank_gate", False):
                out_gate = module.g_proj(hidden_states)
            else:
                out_gate = module.g_b_proj(module.g_a_proj(hidden_states))
            out_gate = out_gate.reshape(batch_size, q_len, info.num_heads, info.dv)
            o = module.o_norm(o, out_gate)
            o = o.reshape(batch_size, q_len, info.num_heads * info.dv)
            o = module.o_proj(o)
            if is_kimi_k3:
                return o
            return o, None, cache

        return hooked_forward

    def __enter__(self) -> "LinearAttentionAdapter":
        for info in self.layer_infos:
            self._orig_forwards[info.layer_idx] = info.module.forward
            if info.arch == "gdn":
                info.module.forward = self._wrap_gdn_forward(info)
            else:
                info.module.forward = self._wrap_kda_forward(info)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for info in self.layer_infos:
            if info.layer_idx in self._orig_forwards:
                info.module.forward = self._orig_forwards[info.layer_idx]
        self._orig_forwards.clear()


def load_model_and_tokenizer(
    model_name_or_path: str,
    *,
    dtype: str = "bf16",
    device_map: str = "auto",
    trust_remote_code: bool = True,
):
    """Load any supported GDN (Qwen3.5) or KDA (Kimi-K3 / Ling-3.0-tiny) model + tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = dtype_map.get(dtype.lower(), torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = dict(
        dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        use_kernels=False,
    )

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)
    except ValueError:
        # Some multimodal-wrapped models (e.g., KimiK3ForConditionalGeneration) use AutoModel
        from transformers import AutoModel
        model = AutoModel.from_pretrained(model_name_or_path, **load_kwargs)
    model.eval()
    return model, tokenizer
