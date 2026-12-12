"""Unified Per-Window (W=16) Linear-Attention Recurrent State Engine (GDN & KDA).

Supports both:
  - Gated DeltaNet (GDN): scalar per-head log-decay g_t in R^{B x H}
  - Kimi Delta Attention (KDA): channel-wise key log-decay g_{t,u} in R^{B x H x dk}

Delta-rule update at token t:
    alpha_t = exp(g_t)                              # scalar [B,H,1,1] or vector [B,H,dk,1]
    S_decayed = alpha_t * S_{t-1}                   # [B, H, dk, dv]
    pred_v    = (k_t^T S_decayed)                   # [B, H, dv]
    delta_v   = beta_t * (v_t - pred_v)             # [B, H, dv]
    S_t       = S_decayed + k_t outer delta_v       # [B, H, dk, dv]
    o_t       = q_t^T S_t                           # [B, H, dv]

Per-Window Quantization (window_size = 16):
  - Within each window of W tokens, recurrent updates execute in full FP32
    precision (equivalent to storing the quantized boundary state S_{mW}^{(q)}
    plus the W-token vector update buffer without a persistent dense shadow).
  - Only at window boundaries t = W, 2W, 3W, ... is the state compressed via
    the selected `BaseStateQuantizer` (FP16, Naive, DAMP, LeapQuant, BCH-Alt).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .quantizers import BaseStateQuantizer, QuantizedState


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def dense_delta_step(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-token exact FP32 GDN/KDA delta-rule recurrence step.

    Args:
        state: [B, H, dk, dv] float32
        q:     [B, H, dk]     float32 (already L2-normalized and scaled by dk^{-0.5})
        k:     [B, H, dk]     float32 (already L2-normalized)
        v:     [B, H, dv]     float32
        g:     [B, H] (GDN) or [B, H, dk] (KDA) log-decay (<= 0)
        beta:  [B, H]         float32 in (0, 1)

    Returns:
        (out [B, H, dv], next_state [B, H, dk, dv])
    """
    decay = g.exp()
    if decay.ndim == 2:
        decay = decay.unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
    elif decay.ndim == 3:
        decay = decay.unsqueeze(-1)  # [B, H, dk, 1]
    else:
        raise ValueError(f"Unsupported decay tensor ndim={decay.ndim}")

    decayed = state * decay
    # pred_v = k^T S_decayed: [B, H, 1, dk] @ [B, H, dk, dv] -> [B, H, dv]
    pred_v = (k.unsqueeze(-2) @ decayed).squeeze(-2)
    delta_v = (v - pred_v) * beta.unsqueeze(-1)
    next_state = decayed + k.unsqueeze(-1) * delta_v.unsqueeze(-2)
    out = (q.unsqueeze(-2) @ next_state).squeeze(-2)
    return out, next_state


@dataclass
class SequenceMetrics:
    """Aggregated state MSE and linear-attention block output MSE over a sequence."""

    state_mse_sum: float = 0.0
    state_ref_energy_sum: float = 0.0
    state_count: int = 0
    output_mse_sum: float = 0.0
    output_ref_energy_sum: float = 0.0
    output_cos_sum: float = 0.0
    output_count: int = 0
    boundary_count: int = 0
    effective_bits_sum: float = 0.0

    def update_state(self, s_quant: torch.Tensor, s_ref: torch.Tensor) -> None:
        diff = (s_quant.float() - s_ref.float())
        self.state_mse_sum += float(diff.square().mean().item())
        self.state_ref_energy_sum += float(s_ref.float().square().mean().item())
        self.state_count += 1

    def update_output(self, o_quant: torch.Tensor, o_ref: torch.Tensor) -> None:
        oq = o_quant.float()
        or_ = o_ref.float()
        self.output_mse_sum += float((oq - or_).square().mean().item())
        self.output_ref_energy_sum += float(or_.square().mean().item())
        cos = F.cosine_similarity(oq.reshape(-1, oq.shape[-1]), or_.reshape(-1, or_.shape[-1]), dim=-1)
        self.output_cos_sum += float(cos.mean().item())
        self.output_count += 1

    def summary(self) -> Dict[str, float]:
        s_mse = self.state_mse_sum / max(self.state_count, 1)
        s_rel = self.state_mse_sum / max(self.state_ref_energy_sum, 1e-30)
        o_mse = self.output_mse_sum / max(self.output_count, 1)
        o_rel = self.output_mse_sum / max(self.output_ref_energy_sum, 1e-30)
        o_cos = self.output_cos_sum / max(self.output_count, 1)
        ebits = self.effective_bits_sum / max(self.boundary_count, 1)
        return {
            "state_mse": s_mse,
            "state_rel_mse": s_rel,
            "output_mse": o_mse,
            "output_rel_mse": o_rel,
            "output_cosine": o_cos,
            "effective_bits": ebits,
            "boundaries": float(self.boundary_count),
        }


@torch.no_grad()
def run_windowed_sequence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: Optional[torch.Tensor] = None,
    quantizer: Optional[BaseStateQuantizer] = None,
    window_size: int = 16,
    use_qk_l2norm: bool = True,
    scale_q: bool = True,
    collect_metrics: bool = False,
    snapshot_steps: Optional[Sequence[int]] = None,
    on_boundary_state: Optional[Callable[[int, torch.Tensor], None]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[SequenceMetrics], Dict[int, torch.Tensor]]:
    """Run GDN or KDA recurrence over sequence length T with per-window quantization.

    Args:
        q, k:  [B, T, H, dk]
        v:     [B, T, H, dv]
        g:     [B, T, H] (GDN) or [B, T, H, dk] (KDA)
        beta:  [B, T, H]
        initial_state: Optional [B, H, dk, dv]
        quantizer: If provided, quantizes state every `window_size` tokens.
        window_size: Window size W (default 16).
        collect_metrics: When True and quantizer is given, runs a paired FP32
            reference trajectory to compute exact State MSE & Output MSE.
        snapshot_steps: 1-based token positions at which to clone and return S_t.
        on_boundary_state: Callback(step_1based, state_fp32) invoked at window boundaries.

    Returns:
        (outputs [B, T, H, dv], final_state [B, H, dk, dv], metrics, snapshots)
    """
    bsz, seq_len, num_heads, dk = q.shape
    dv = v.shape[-1]
    device = q.device

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()

    if use_qk_l2norm:
        qf = l2norm(qf, dim=-1, eps=1e-6)
        kf = l2norm(kf, dim=-1, eps=1e-6)
    if scale_q:
        qf = qf * (dk ** -0.5)

    state = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros((bsz, num_heads, dk, dv), dtype=torch.float32, device=device)
    )
    ref_state = state.clone() if collect_metrics else None

    outputs = torch.empty((bsz, seq_len, num_heads, dv), dtype=torch.float32, device=device)
    metrics = SequenceMetrics() if collect_metrics else None
    snap_set = set(int(s) for s in (snapshot_steps or ()))
    snapshots: Dict[int, torch.Tensor] = {}

    for t in range(seq_len):
        qt = qf[:, t]
        kt = kf[:, t]
        vt = vf[:, t]
        gt = gf[:, t]
        bt = bf[:, t]

        out_t, state = dense_delta_step(state, qt, kt, vt, gt, bt)
        outputs[:, t] = out_t

        if collect_metrics and ref_state is not None and metrics is not None:
            ref_out_t, ref_state = dense_delta_step(ref_state, qt, kt, vt, gt, bt)
            metrics.update_output(out_t, ref_out_t)

        step_1b = t + 1
        if step_1b in snap_set:
            snapshots[step_1b] = state.detach().cpu().clone()

        if window_size > 0 and (step_1b % window_size == 0):
            if on_boundary_state is not None:
                on_boundary_state(step_1b, state)
            if quantizer is not None:
                qstate = quantizer.quantize(state)
                state = qstate.dequantize()
                if metrics is not None:
                    metrics.boundary_count += 1
                    metrics.effective_bits_sum += qstate.effective_bits
            if collect_metrics and ref_state is not None and metrics is not None:
                metrics.update_state(state, ref_state)

    # Also record final state MSE if seq_len is not a multiple of window_size
    if collect_metrics and ref_state is not None and metrics is not None and (window_size <= 0 or seq_len % window_size != 0):
        metrics.update_state(state, ref_state)

    return outputs.to(dtype=q.dtype), state, metrics, snapshots


class WindowedDecodeState:
    """Autoregressive per-window (W=16) state cache with NO persistent dense shadow.

    Stores ONLY:
      - `boundary`: Compressed `QuantizedState` at the start of the current window
      - `log_decays`, `keys`, `updates`: compact W-token vector buffer (FP32)

    Supports both GDN (scalar log-decay [B, H]) and KDA (vector log-decay [B, H, dk]).
    Exact algebraic equivalence to FP32 within-window recurrence!
    """

    def __init__(
        self,
        quantizer: BaseStateQuantizer,
        window_size: int = 16,
        is_kda: bool = False,
    ) -> None:
        self.quantizer = quantizer
        self.window_size = int(window_size)
        self.is_kda = bool(is_kda)
        self.boundary: Optional[QuantizedState] = None
        self.log_decays: Optional[torch.Tensor] = None
        self.keys: Optional[torch.Tensor] = None
        self.updates: Optional[torch.Tensor] = None
        self.pending: int = 0
        self.boundaries: int = 0

    def start(self, state: torch.Tensor) -> None:
        self.boundary = self.quantizer.quantize(state)
        self.boundaries += 1
        self.pending = 0
        if self.keys is None:
            b, h, dk, dv = state.shape
            dev = state.device
            if self.is_kda:
                self.log_decays = torch.empty((b, h, dk, self.window_size), dtype=torch.float32, device=dev)
            else:
                self.log_decays = torch.empty((b, h, self.window_size), dtype=torch.float32, device=dev)
            self.keys = torch.empty((b, h, dk, self.window_size), dtype=torch.float32, device=dev)
            self.updates = torch.empty((b, h, self.window_size, dv), dtype=torch.float32, device=dev)

    def _suffix_decays(self) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.log_decays is not None
        logs = self.log_decays[..., : self.pending]
        suffix = logs.flip(-1).cumsum(-1).flip(-1)
        after = torch.cat((suffix[..., 1:], torch.zeros_like(suffix[..., :1])), dim=-1)
        return suffix, after

    def _read_decayed_before_current(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Compute x^T (exp(g) * S_{t-1}) from compressed boundary + W-token vector buffer."""
        assert self.boundary is not None
        n = self.pending
        if not self.is_kda:
            # GDN: g has shape [B, H]
            if n == 0:
                return self.boundary.read(x) * g.exp().unsqueeze(-1)
            suffix, after = self._suffix_decays()
            assert self.keys is not None and self.updates is not None
            total_log = suffix[..., 0] + g  # [B, H]
            out = self.boundary.read(x) * total_log.exp().unsqueeze(-1)
            weights = (x.unsqueeze(-1) * self.keys[..., :n]).sum(dim=-2) * (after + g.unsqueeze(-1)).exp()
            return out + (weights.unsqueeze(-2) @ self.updates[..., :n, :]).squeeze(-2)

        # KDA: g has shape [B, H, dk] -> absorb channel-wise decay directly into x!
        if n == 0:
            x_scaled = x * g.exp()
            return self.boundary.read(x_scaled)
        suffix, after = self._suffix_decays()  # [B, H, dk, n]
        assert self.keys is not None and self.updates is not None
        x_boundary = x * (suffix[..., 0] + g).exp()  # [B, H, dk]
        out = self.boundary.read(x_boundary)
        # weights_m = sum_u x_u * exp(after_{u,m} + g_u) * k_{u,m}
        decayed_k = self.keys[..., :n] * (after + g.unsqueeze(-1)).exp()
        weights = (x.unsqueeze(-1) * decayed_k).sum(dim=-2)  # [B, H, n]
        return out + (weights.unsqueeze(-2) @ self.updates[..., :n, :]).squeeze(-2)

    def materialize(self) -> torch.Tensor:
        """Reconstruct dense FP32 state S at end of window for re-quantization."""
        assert self.boundary is not None
        state = self.boundary.dequantize()
        n = self.pending
        if n == 0:
            return state
        suffix, after = self._suffix_decays()
        assert self.keys is not None and self.updates is not None
        if not self.is_kda:
            state = state * suffix[..., :1, None].exp()
            scaled_k = self.keys[..., :n] * after.exp().unsqueeze(-2)
        else:
            state = state * suffix[..., :1].exp()
            scaled_k = self.keys[..., :n] * after.exp()
        return state + (scaled_k @ self.updates[..., :n, :])

    def step(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        """Execute one autoregressive decode token step."""
        pred_v = self._read_decayed_before_current(k, g)
        delta_v = (v - pred_v) * beta.unsqueeze(-1)
        out = self._read_decayed_before_current(q, g) + delta_v * (q * k).sum(dim=-1, keepdim=True)

        assert self.log_decays is not None and self.keys is not None and self.updates is not None
        n = self.pending
        if self.is_kda:
            self.log_decays[..., n].copy_(g)
        else:
            self.log_decays[..., n].copy_(g)
        self.keys[..., n].copy_(k)
        self.updates[..., n, :].copy_(delta_v)
        self.pending += 1

        if self.pending == self.window_size:
            self.start(self.materialize())
        return out

    def memory_bytes(self) -> Dict[str, int]:
        bd = dict(self.boundary.byte_breakdown) if self.boundary is not None else {}
        buf_bytes = 0
        for t in (self.log_decays, self.keys, self.updates):
            if t is not None:
                buf_bytes += int(t.numel() * t.element_size())
        bd["window_vector_buffer"] = buf_bytes
        return bd
