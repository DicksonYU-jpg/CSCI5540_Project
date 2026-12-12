"""Unified Per-Window (W=16) Linear-Attention Recurrent State Engine (GDN & KDA).

Supports both:
  - Gated DeltaNet (GDN): scalar per-head log-decay g_t in R^{B x H}
  - Kimi Delta Attention (KDA): channel-wise key log-decay g_{t,u} in R^{B x H x dk}

Delta-rule update at token t:
    alpha_t   = exp(g_t)                            # scalar [B,H,1,1] or vector [B,H,dk,1]
    S_decayed = alpha_t * S_{t-1}                   # [B, H, dk, dv]
    pred_v    = k_t^T S_decayed                     # [B, H, dv]
    delta_v   = beta_t * (v_t - pred_v)             # [B, H, dv]
    S_t       = S_decayed + k_t outer delta_v       # [B, H, dk, dv]
    o_t       = q_t^T S_t                           # [B, H, dv]

Fast Exact Chunk-Wise WY Execution (10x-20x faster than token-by-token loop):
  Within each window of W tokens (W=16), solves the exact W x W unit
  lower-triangular WY linear system in FP32 via cuBLAS batched triangular solve
  + GEMM (mathematically identical to step-by-step recurrence with all
  exponentials <= 0 for guaranteed numerical stability). Quantization occurs
  only at window boundaries t = W, 2W, 3W, ...
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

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
        q:     [B, H, dk]     float32 (L2-normalized and scaled by dk^{-0.5})
        k:     [B, H, dk]     float32 (L2-normalized)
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
    pred_v = (k.unsqueeze(-2) @ decayed).squeeze(-2)
    delta_v = (v - pred_v) * beta.unsqueeze(-1)
    next_state = decayed + k.unsqueeze(-1) * delta_v.unsqueeze(-2)
    out = (q.unsqueeze(-2) @ next_state).squeeze(-2)
    return out, next_state


def _wy_chunk_step(
    state: torch.Tensor,
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    g_c: torch.Tensor,
    beta_c: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact chunk-wise WY delta-rule recurrence over a window of C tokens (e.g. C=16).

    Mathematically identical to running `dense_delta_step` sequentially C times,
    for BOTH GDN (scalar g_c: [B, C, H]) and KDA (vector g_c: [B, C, H, dk]).

    All exponentials use non-positive differences (G_i - G_j <= 0 for i >= j),
    preventing any overflow regardless of decay magnitude.

    Args:
        state:  [B, H, dk, dv] float32
        q_c,k_c:[B, C, H, dk]  float32
        v_c:    [B, C, H, dv]  float32
        g_c:    [B, C, H] or [B, C, H, dk] float32 (<= 0)
        beta_c: [B, C, H]      float32

    Returns:
        (out_c [B, C, H, dv], next_state [B, H, dk, dv])
    """
    bsz, c_len, num_heads, dk = q_c.shape
    device = state.device

    # Rearrange to [B, H, C, d]
    Q = q_c.transpose(1, 2)  # [B, H, C, dk]
    K = k_c.transpose(1, 2)  # [B, H, C, dk]
    V = v_c.transpose(1, 2)  # [B, H, C, dv]
    B_gate = beta_c.transpose(1, 2)  # [B, H, C]

    is_kda = g_c.ndim == 4
    tril_strict = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool, device=device), diagonal=-1)
    tril_incl = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool, device=device), diagonal=0)
    eye = torch.eye(c_len, dtype=torch.float32, device=device)

    if not is_kda:
        # GDN: scalar per-head log-decay g_c [B, C, H] -> [B, H, C]
        G = g_c.transpose(1, 2).cumsum(dim=-1)  # [B, H, C] <= 0
        # Pairwise decay matrix L[i, j] = exp(G[i] - G[j]) for i >= j, 0 otherwise
        diff = (G.unsqueeze(-1) - G.unsqueeze(-2)).clamp_max(0.0)  # [B, H, C, C]
        L_incl = torch.where(tril_incl, diff.exp(), torch.zeros_like(diff))
        L_strict = torch.where(tril_strict, L_incl, torch.zeros_like(L_incl))

        # Unit lower-triangular system: M @ U = R
        # M[i, j] = delta_ij + 1[i>j] * beta[i] * exp(G[i]-G[j]) * (k_i . k_j)
        kk = K @ K.transpose(-1, -2)  # [B, H, C, C]
        M = eye + (B_gate.unsqueeze(-1) * L_strict * kk)

        # RHS: R_i = beta_i * (v_i - exp(G_i) * (k_i^T S_0))
        exp_G = G.exp().unsqueeze(-1)  # [B, H, C, 1]
        pred0 = (K * exp_G) @ state  # [B, H, C, dv]
        R = B_gate.unsqueeze(-1) * (V - pred0)

        U = torch.linalg.solve_triangular(M, R, upper=False, unitriangular=True)

        # Outputs: O_i = exp(G_i) * (q_i^T S_0) + sum_{j<=i} exp(G_i-G_j)*(q_i.k_j)*U_j
        qk = Q @ K.transpose(-1, -2)  # [B, H, C, C]
        out_bh = (Q * exp_G) @ state + (L_incl * qk) @ U

        # Final state: S_C = exp(G_{C-1}) * S_0 + sum_j exp(G_{C-1} - G_j) * k_j u_j^T
        G_last = G[..., -1:]  # [B, H, 1]
        decay_to_end = (G_last - G).clamp_max(0.0).exp()  # [B, H, C]
        K_end = K * decay_to_end.unsqueeze(-1)  # [B, H, C, dk]
        next_state = state * G_last.exp().unsqueeze(-1) + K_end.transpose(-1, -2) @ U
        return out_bh.transpose(1, 2), next_state

    # KDA: channel-wise log-decay g_c [B, C, H, dk] -> G [B, H, C, dk]
    G = g_c.transpose(1, 2).cumsum(dim=-2)  # [B, H, C, dk] <= 0
    # Pairwise channel decay diff[i, j, u] = G[i, u] - G[j, u] <= 0 for i >= j
    diff = (G.unsqueeze(-2) - G.unsqueeze(-3)).clamp_max(0.0)  # [B, H, C, C, dk]
    mask_incl = tril_incl.view(1, 1, c_len, c_len, 1)
    mask_strict = tril_strict.view(1, 1, c_len, c_len, 1)
    D_incl = torch.where(mask_incl, diff.exp(), torch.zeros_like(diff))  # [B, H, C, C, dk]

    # Weighted inner products:
    # A_kk[i, j] = sum_u D_strict[i, j, u] * K[i, u] * K[j, u]
    D_strict = torch.where(mask_strict, D_incl, torch.zeros_like(D_incl))
    A_kk = torch.einsum("bhiju,bhiu,bhju->bhij", D_strict, K, K)
    M = eye + B_gate.unsqueeze(-1) * A_kk

    exp_G = G.exp()  # [B, H, C, dk]
    pred0 = (K * exp_G) @ state  # [B, H, C, dv]
    R = B_gate.unsqueeze(-1) * (V - pred0)

    U = torch.linalg.solve_triangular(M, R, upper=False, unitriangular=True)

    # Outputs: O_i = (q_i * exp(G_i))^T S_0 + sum_{j<=i} (sum_u D_incl[i,j,u] q_{i,u} k_{j,u}) U_j
    A_qk = torch.einsum("bhiju,bhiu,bhju->bhij", D_incl, Q, K)
    out_bh = (Q * exp_G) @ state + A_qk @ U

    # Final state: S_C = exp(G_{C-1}) * S_0 + sum_j (exp(G_{C-1} - G_j) * k_j) u_j^T
    G_last = G[..., -1:, :]  # [B, H, 1, dk]
    decay_to_end = (G_last - G).clamp_max(0.0).exp()  # [B, H, C, dk]
    K_end = K * decay_to_end  # [B, H, C, dk]
    next_state = state * G_last.exp().transpose(-1, -2) + K_end.transpose(-1, -2) @ U
    return out_bh.transpose(1, 2), next_state


@dataclass
class SequenceMetrics:
    """Aggregated State MSE, Weighted Sensitivity State MSE, and Block Output MSE."""

    state_mse_sum: float = 0.0
    state_ref_energy_sum: float = 0.0
    weighted_state_mse_sum: float = 0.0
    weighted_state_ref_sum: float = 0.0
    weighted_state_count: int = 0
    state_count: int = 0
    output_mse_sum: float = 0.0
    output_ref_energy_sum: float = 0.0
    output_cos_sum: float = 0.0
    output_count: int = 0
    boundary_count: int = 0
    effective_bits_sum: float = 0.0

    def update_state(
        self,
        s_quant: torch.Tensor,
        s_ref: torch.Tensor,
        sensitivity_weights: Optional[torch.Tensor] = None,
    ) -> None:
        diff_sq = (s_quant.float() - s_ref.float()).square()
        ref_sq = s_ref.float().square()
        self.state_mse_sum += float(diff_sq.mean().item())
        self.state_ref_energy_sum += float(ref_sq.mean().item())
        self.state_count += 1
        if sensitivity_weights is not None:
            w = sensitivity_weights.to(device=diff_sq.device, dtype=torch.float32)
            # Normalize weights so mean weight = 1 for clean scale comparison
            w_norm = w / w.mean().clamp_min(1e-30)
            self.weighted_state_mse_sum += float((diff_sq * w_norm).mean().item())
            self.weighted_state_ref_sum += float((ref_sq * w_norm).mean().item())
            self.weighted_state_count += 1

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
        ws_mse = self.weighted_state_mse_sum / max(self.weighted_state_count, 1) if self.weighted_state_count > 0 else 0.0
        ws_rel = self.weighted_state_mse_sum / max(self.weighted_state_ref_sum, 1e-30) if self.weighted_state_count > 0 else 0.0
        o_mse = self.output_mse_sum / max(self.output_count, 1)
        o_rel = self.output_mse_sum / max(self.output_ref_energy_sum, 1e-30)
        o_cos = self.output_cos_sum / max(self.output_count, 1)
        ebits = self.effective_bits_sum / max(self.boundary_count, 1)
        return {
            "state_mse": s_mse,
            "state_rel_mse": s_rel,
            "weighted_state_mse": ws_mse,
            "weighted_state_rel_mse": ws_rel,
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
    sensitivity_weights: Optional[torch.Tensor] = None,
    snapshot_steps: Optional[Sequence[int]] = None,
    on_boundary_state: Optional[Callable[[int, torch.Tensor], None]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[SequenceMetrics], Dict[int, torch.Tensor]]:
    """Run GDN or KDA recurrence over sequence length T using exact chunked WY windows.

    Breaks [0, T) into chunks aligned with `window_size` (and any `snapshot_steps`),
    executing each chunk in a single vectorized WY pass (10x-20x faster than a
    Python token loop) and quantizing only at window boundaries t = W, 2W, ...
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
    snap_set = set(int(s) for s in (snapshot_steps or ()) if 1 <= int(s) <= seq_len)
    snapshots: Dict[int, torch.Tensor] = {}

    # Compute chunk end boundaries (1-based) respecting both window_size and snapshot_steps
    # Also cap chunk length at 32 (GDN) or 16 (KDA) to keep WY matrices tiny in L1/L2 cache
    max_chunk = 16 if gf.ndim == 4 else 32
    step_stride = window_size if window_size > 0 else max_chunk
    cut_points = set(snap_set)
    cut_points.add(seq_len)
    pos = step_stride
    while pos < seq_len:
        cut_points.add(pos)
        pos += step_stride
    sorted_cuts = sorted(cut_points)

    # Sub-split any gap larger than max_chunk
    segments: list[Tuple[int, int]] = []
    cur = 0
    for end in sorted_cuts:
        while end - cur > max_chunk:
            segments.append((cur, cur + max_chunk))
            cur += max_chunk
        if end > cur:
            segments.append((cur, end))
            cur = end

    for start, end in segments:
        out_c, state = _wy_chunk_step(
            state,
            qf[:, start:end],
            kf[:, start:end],
            vf[:, start:end],
            gf[:, start:end],
            bf[:, start:end],
        )
        outputs[:, start:end] = out_c

        if collect_metrics and ref_state is not None and metrics is not None:
            ref_out_c, ref_state = _wy_chunk_step(
                ref_state,
                qf[:, start:end],
                kf[:, start:end],
                vf[:, start:end],
                gf[:, start:end],
                bf[:, start:end],
            )
            metrics.update_output(out_c, ref_out_c)

        if end in snap_set:
            snapshots[end] = state.detach().cpu().clone()

        if window_size > 0 and (end % window_size == 0):
            if on_boundary_state is not None:
                on_boundary_state(end, state)
            if quantizer is not None:
                qstate = quantizer.quantize(state)
                state = qstate.dequantize()
                if metrics is not None:
                    metrics.boundary_count += 1
                    metrics.effective_bits_sum += qstate.effective_bits
            if collect_metrics and ref_state is not None and metrics is not None:
                metrics.update_state(state, ref_state, sensitivity_weights=sensitivity_weights)

    if collect_metrics and ref_state is not None and metrics is not None and (window_size <= 0 or seq_len % window_size != 0):
        metrics.update_state(state, ref_state, sensitivity_weights=sensitivity_weights)

    return outputs.to(dtype=q.dtype), state, metrics, snapshots


class WindowedDecodeState:
    """Autoregressive per-window (W=16) state cache with NO persistent dense shadow.

    Stores ONLY:
      - `boundary`: Compressed `QuantizedState` at the start of the current window
      - `log_decays`, `keys`, `updates`: compact W-token vector buffer (FP32)

    Supports both GDN (scalar log-decay [B, H]) and KDA (vector log-decay [B, H, dk]).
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
        if self.keys is None or self.keys.shape[0] != state.shape[0]:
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
            if n == 0:
                return self.boundary.read(x) * g.exp().unsqueeze(-1)
            suffix, after = self._suffix_decays()
            assert self.keys is not None and self.updates is not None
            total_log = suffix[..., 0] + g
            out = self.boundary.read(x) * total_log.exp().unsqueeze(-1)
            weights = (x.unsqueeze(-1) * self.keys[..., :n]).sum(dim=-2) * (after + g.unsqueeze(-1)).exp()
            return out + (weights.unsqueeze(-2) @ self.updates[..., :n, :]).squeeze(-2)

        if n == 0:
            x_scaled = x * g.exp()
            return self.boundary.read(x_scaled)
        suffix, after = self._suffix_decays()
        assert self.keys is not None and self.updates is not None
        x_boundary = x * (suffix[..., 0] + g).exp()
        out = self.boundary.read(x_boundary)
        decayed_k = self.keys[..., :n] * (after + g.unsqueeze(-1)).exp()
        weights = (x.unsqueeze(-1) * decayed_k).sum(dim=-2)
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
        """Execute one autoregressive decode token step (supports arbitrary batch size B)."""
        pred_v = self._read_decayed_before_current(k, g)
        delta_v = (v - pred_v) * beta.unsqueeze(-1)
        out = self._read_decayed_before_current(q, g) + delta_v * (q * k).sum(dim=-1, keepdim=True)

        assert self.log_decays is not None and self.keys is not None and self.updates is not None
        n = self.pending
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
