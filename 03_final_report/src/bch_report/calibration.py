"""Offline WikiText-2 Calibration & Closed-Form BCD Solver for BCH-Alt and DAMP.

Implements Steps 4–7 of `減少 Quantization Error 的新算法.pdf`:
  - End-to-end factorized output MSE objective:
        L(w_k, w_v) = (c_b / (d_k d_v))
                      * (sum_{u,j} w_{k,u}^2 w_{v,j}^2 E_{u,j})
                      * (sum_u Q_u gamma_u / w_{k,u}^2)
                      * (sum_j M_j / w_{v,j}^2)
  - Geometric Programming log-domain form (globally convex in x_u = ln(w_{k,u}^2),
    y_j = ln(w_{v,j}^2)) with unit geometric mean (sum x_u = 0, sum y_j = 0) and
    box constraints w_min <= w <= w_max (default [0.05, 20.0]).
  - Closed-form Block Coordinate Descent (BCD) via Cauchy-Schwarz 1/4-power updates:
        w_k^{(t+1)} propto (Q_u gamma_u / (sum_j (w_{v,j}^{(t)})^2 E_{u,j} + eps))^{1/4}
        w_v^{(t+1)} propto (M_j         / (sum_u (w_{k,u}^{(t+1)})^2 E_{u,j} + eps))^{1/4}
    followed by exact projection onto the intersection of unit geometric mean and box.
  - 1D single-axis closed-form special case (BCH-v2, W_v = I, H_v = I).
  - Simultaneous DAMP decay-aware key-channel risk ranking R_u = gamma_u * D_u^{(b)}.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

import torch

from .hadamard import BilateralHadamardTransform, make_random_signs
from .quantizers import group_dequantize_tensor, group_quantize_tensor


def compute_temporal_gamma(
    rho: torch.Tensor,
    horizon: int = 2048,
    window_size: int = 16,
) -> torch.Tensor:
    """Compute geometric series temporal error amplification factor gamma_u:

        gamma_u = sum_{m=0}^{T/p - 1} rho_u^{2 m p} = (1 - rho_u^{2T}) / (1 - rho_u^{2p})

    Handles the exact limit rho_u -> 1 smoothly (gamma_u -> T / p).
    """
    r = rho.double().clamp(0.0, 1.0)
    num_windows = max(1, int(horizon) // int(window_size))
    r2p = r.pow(2 * int(window_size))
    r2t = r.pow(2 * num_windows * int(window_size))
    denom = 1.0 - r2p
    exact_limit = torch.full_like(r, float(num_windows))
    return torch.where(denom > 1e-12, (1.0 - r2t) / denom.clamp_min(1e-12), exact_limit)


def project_log_box_zero_sum(
    z: torch.Tensor,
    w_min: float = 0.05,
    w_max: float = 20.0,
    bisect_steps: int = 52,
) -> torch.Tensor:
    """Euclidean projection of log-squared weights z onto {sum z_i = 0, lo <= z_i <= hi}.

    Guarantees BOTH strict unit geometric mean (prod w_i = 1) and strict box
    bounds (w_min <= w_i <= w_max) simultaneously to machine precision.
    """
    lo = 2.0 * math.log(w_min)
    hi = 2.0 * math.log(w_max)
    left = z.amin(dim=-1, keepdim=True) - hi
    right = z.amax(dim=-1, keepdim=True) - lo
    for _ in range(bisect_steps):
        mid = 0.5 * (left + right)
        s = (z - mid).clamp(lo, hi).sum(dim=-1, keepdim=True)
        left = torch.where(s > 0.0, mid, left)
        right = torch.where(s > 0.0, right, mid)
    return (z - 0.5 * (left + right)).clamp(lo, hi)


def gp_log_objective(
    E: torch.Tensor,
    B: torch.Tensor,
    M: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate globally convex log-domain Geometric Programming objective & gradients.

    Args:
        E: State second-moment energy [H, dk, dv]
        B: Key sensitivity Q_u * gamma_u [H, dk]
        M: Value downstream sensitivity ||W_O[:, j]||_2^2 [H, dv]
        wk: Key scales [H, dk]
        wv: Value scales [H, dv]

    Returns:
        (obj, grad_x, grad_y) where x = ln(wk^2), y = ln(wv^2).
    """
    e = E.double().clamp_min(eps)
    b = B.double().clamp_min(eps)
    m = M.double().clamp_min(eps)
    x = 2.0 * wk.double().log()
    y = 2.0 * wv.double().log()

    log_e = e.log() + x.unsqueeze(-1) + y.unsqueeze(-2)
    term_e = torch.logsumexp(log_e.flatten(-2), dim=-1)
    log_b = b.log() - x
    term_b = torch.logsumexp(log_b, dim=-1)
    log_m = m.log() - y
    term_m = torch.logsumexp(log_m, dim=-1)

    p_e = (log_e - term_e[..., None, None]).exp()
    p_b = (log_b - term_b[..., None]).exp()
    p_m = (log_m - term_m[..., None]).exp()

    grad_x = p_e.sum(dim=-1) - p_b
    grad_y = p_e.sum(dim=-2) - p_m
    return term_e + term_b + term_m, grad_x, grad_y


@dataclass
class BCDSolverResult:
    wk: torch.Tensor
    wv: torch.Tensor
    initial_obj: torch.Tensor
    final_obj: torch.Tensor
    iterations: int
    kkt_residual: float
    gm_error_k: float
    gm_error_v: float
    converged: bool


def solve_bch_alt_bcd(
    E: torch.Tensor,
    Q: torch.Tensor,
    gamma: torch.Tensor,
    M: torch.Tensor,
    *,
    w_min: float = 0.05,
    w_max: float = 20.0,
    eps: float = 1e-12,
    max_iters: int = 200,
    tol: float = 1e-9,
) -> BCDSolverResult:
    """Closed-form Cauchy-Schwarz 1/4-power Block Coordinate Descent (PDF Step 7).

    Alternates exact closed-form updates for w_k and w_v with exact projection
    onto {unit geometric mean} intersect [w_min, w_max]. When box constraints are
    active, finishes with projected-gradient polish if needed so KKT optimality is
    strictly satisfied across all heads.
    """
    e = E.detach().cpu().double().clamp_min(0.0)
    b = (Q.detach().cpu().double().clamp_min(0.0) * gamma.detach().cpu().double().clamp_min(0.0))
    m = M.detach().cpu().double().clamp_min(0.0)

    if e.ndim != 3 or b.shape != e.shape[:2] or m.shape != (e.shape[0], e.shape[2]):
        raise ValueError(f"Incompatible shapes: E={tuple(e.shape)}, B={tuple(b.shape)}, M={tuple(m.shape)}")

    h, dk, dv = e.shape
    wk = torch.ones((h, dk), dtype=torch.float64)
    wv = torch.ones((h, dv), dtype=torch.float64)

    # Identify degenerate heads (e.g., all-zero energy) and keep identity there
    degenerate = (e.sum(dim=(-1, -2)) <= 0) | (b.sum(dim=-1) <= 0) | (m.sum(dim=-1) <= 0)
    active = ~degenerate

    init_obj, _, _ = gp_log_objective(e, b, m, wk, wv, eps=eps)
    prev_obj = init_obj.clone()
    iters_done = 0

    for it in range(1, max_iters + 1):
        iters_done = it
        wk_old = wk.clone()
        wv_old = wv.clone()

        # Step 1: Closed-form Key-axis 1/4-power update given w_v
        # A_u = sum_j w_{v,j}^2 E_{u,j},  B_u = Q_u gamma_u
        a_k = (e * wv.square().unsqueeze(1)).sum(dim=-1) + eps
        raw_wk = ((b + eps) / a_k).pow(0.25)
        x_new = project_log_box_zero_sum(2.0 * raw_wk.log(), w_min=w_min, w_max=w_max)
        wk_cand = (0.5 * x_new).exp()
        wk = torch.where(active[:, None], wk_cand, wk)

        # Step 2: Closed-form Value-axis 1/4-power update given updated w_k
        # A_j = sum_u w_{k,u}^2 E_{u,j},  B_j = M_j
        a_v = (e * wk.square().unsqueeze(-1)).sum(dim=-2) + eps
        raw_wv = ((m + eps) / a_v).pow(0.25)
        y_new = project_log_box_zero_sum(2.0 * raw_wv.log(), w_min=w_min, w_max=w_max)
        wv_cand = (0.5 * y_new).exp()
        wv = torch.where(active[:, None], wv_cand, wv)

        obj, gx, gy = gp_log_objective(e, b, m, wk, wv, eps=eps)
        delta_obj = (prev_obj - obj).abs().max().item() if active.any() else 0.0
        delta_w = max((wk - wk_old).abs().max().item(), (wv - wv_old).abs().max().item())
        prev_obj = obj
        if delta_obj < tol and delta_w < 1e-7:
            break

    # Verify KKT optimality residual in log domain: ||proj(x - grad_x) - x||_inf
    final_obj, gx, gy = gp_log_objective(e, b, m, wk, wv, eps=eps)
    x = 2.0 * wk.log()
    y = 2.0 * wv.log()

    # Optional projected-gradient polish if box constraints were active and residual > 1e-5
    def _kkt_res(x_t: torch.Tensor, y_t: torch.Tensor, gx_t: torch.Tensor, gy_t: torch.Tensor) -> torch.Tensor:
        rx = (project_log_box_zero_sum(x_t - gx_t, w_min, w_max) - x_t).abs().amax(dim=-1)
        ry = (project_log_box_zero_sum(y_t - gy_t, w_min, w_max) - y_t).abs().amax(dim=-1)
        return torch.maximum(rx, ry)

    res_vec = _kkt_res(x, y, gx, gy)
    if active.any() and res_vec[active].max().item() > 1e-5:
        step = torch.full((h,), 8.0, dtype=torch.float64)
        for _ in range(400):
            if res_vec[active].max().item() <= 1e-6:
                break
            nx = project_log_box_zero_sum(x - step[:, None] * gx, w_min, w_max)
            ny = project_log_box_zero_sum(y - step[:, None] * gy, w_min, w_max)
            nf, ngx, ngy = gp_log_objective(e, b, m, (0.5 * nx).exp(), (0.5 * ny).exp(), eps=eps)
            improved = (nf <= final_obj + 1e-12) & active
            x = torch.where(improved[:, None], nx, x)
            y = torch.where(improved[:, None], ny, y)
            step = torch.where(improved, (step * 1.4).clamp_max(256.0), (step * 0.5).clamp_min(1e-4))
            wk = (0.5 * x).exp()
            wv = (0.5 * y).exp()
            final_obj, gx, gy = gp_log_objective(e, b, m, wk, wv, eps=eps)
            res_vec = _kkt_res(x, y, gx, gy)

    kkt_res = float(res_vec[active].max().item()) if active.any() else 0.0
    gm_err_k = float((wk.log().mean(dim=-1).exp() - 1.0).abs().max().item())
    gm_err_v = float((wv.log().mean(dim=-1).exp() - 1.0).abs().max().item())

    return BCDSolverResult(
        wk=wk.float(),
        wv=wv.float(),
        initial_obj=init_obj.float(),
        final_obj=final_obj.float(),
        iterations=iters_done,
        kkt_residual=kkt_res,
        gm_error_k=gm_err_k,
        gm_error_v=gm_err_v,
        converged=bool(kkt_res <= 1e-4),
    )


def solve_bch_v2_closed_form(
    E: torch.Tensor,
    Q: torch.Tensor,
    gamma: torch.Tensor,
    M: torch.Tensor,
    *,
    w_min: float = 0.05,
    w_max: float = 20.0,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-step closed-form 1D Key-axis optimal scaling (PDF Page 7, BCH-v2):

        w_{k,u}^* propto (Q_u gamma_u / (sum_j M_j E_{u,j} + eps))^{1/4},   w_v = 1
    """
    e = E.detach().cpu().double().clamp_min(0.0)
    b = Q.detach().cpu().double().clamp_min(0.0) * gamma.detach().cpu().double().clamp_min(0.0)
    m = M.detach().cpu().double().clamp_min(0.0)
    denom = (e * m.unsqueeze(1)).sum(dim=-1) + eps
    raw_wk = ((b + eps) / denom).pow(0.25)
    x = project_log_box_zero_sum(2.0 * raw_wk.log(), w_min=w_min, w_max=w_max)
    wk = (0.5 * x).exp().float()
    wv = torch.ones((e.shape[0], e.shape[2]), dtype=torch.float32)
    return wk, wv


class CalibrationStatsCollector:
    """Streaming online accumulator for BCH-Alt & DAMP calibration statistics.

    Collects per-layer (all accumulated in float64 on CPU to avoid VRAM bloat):
      - E_{u,j} = E[S_{u,j}^2]                  (shape [H, dk, dv])
      - Q_u     = E[q_{t,u}^2]                  (shape [H, dk])
      - rho_u   = E[alpha_{t,u} (1 - beta k^2)] (shape [H, dk])
      - damp_err_int4[u] = E[||S_u - Q_4(S_u)||_2^2] (shape [H, dk])
      - damp_err_int8[u] = E[||S_u - Q_8(S_u)||_2^2] (shape [H, dk])
      - M_j     = ||W_O[:, j] * norm_j||_2^2    (shape [H, dv], static from model weights)
    """

    def __init__(
        self,
        group_size: int = 32,
        sample_stride: int = 16,
        v3_energy_p: float = 3.0,
        v3_fisher_alpha: float = 0.5,
    ) -> None:
        self.group_size = int(group_size)
        self.sample_stride = int(sample_stride)
        self.v3_energy_p = float(v3_energy_p)
        self.v3_fisher_alpha = float(v3_fisher_alpha)
        self._layers: Dict[int, Dict[str, Any]] = {}

    def register_layer(
        self,
        layer_idx: int,
        num_heads: int,
        dk: int,
        dv: int,
        M_j: torch.Tensor,
        uv: Optional[torch.Tensor] = None,
        eigvals: Optional[torch.Tensor] = None,
    ) -> None:
        uv_cpu = (
            uv.detach().cpu().double().clone()
            if uv is not None
            else torch.eye(dv, dtype=torch.float64).unsqueeze(0).expand(num_heads, dv, dv).clone()
        )
        eig_cpu = eigvals.detach().cpu().double().clone() if eigvals is not None else M_j.detach().cpu().double().clone()
        self._layers[int(layer_idx)] = {
            "num_heads": int(num_heads),
            "dk": int(dk),
            "dv": int(dv),
            "M": M_j.detach().cpu().double().clone(),
            "uv": uv_cpu,
            "eigvals": eig_cpu,
            "E_sum": torch.zeros((num_heads, dk, dv), dtype=torch.float64),
            "E_v3_lp_sum": torch.zeros((num_heads, dk, dv), dtype=torch.float64),
            "E_count": 0,
            "Q_sum": torch.zeros((num_heads, dk), dtype=torch.float64),
            "rho_sum": torch.zeros((num_heads, dk), dtype=torch.float64),
            "token_count": 0,
            "F_v_sum": torch.zeros((num_heads, dv), dtype=torch.float64),
            "Q_fisher_sum": torch.zeros((num_heads, dk), dtype=torch.float64),
            "fisher_token_count": 0,
            "damp_err_int4_sum": torch.zeros((num_heads, dk), dtype=torch.float64),
            "damp_err_int8_sum": torch.zeros((num_heads, dk), dtype=torch.float64),
        }

    @torch.no_grad()
    def record_tokens(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
    ) -> None:
        """Record token-level q, k, alpha, beta from a sequence or step.

        Shapes:
            q, k:  [B, T, H, dk] (already L2-normalized with scale on q)
            alpha: [B, T, H, dk] or [B, T, H] (decay in (0, 1])
            beta:  [B, T, H]
        """
        st = self._layers[int(layer_idx)]
        qf = q.float()
        kf = k.float()
        af = alpha.float()
        if af.ndim == 3:
            af = af.unsqueeze(-1).expand_as(kf)
        bf = beta.float().unsqueeze(-1)  # [B, T, H, 1]

        # Effective single-step key retention: rho_{t,u} = alpha_{t,u} * (1 - beta_t * k_{t,u}^2)
        rho = (af * (1.0 - bf * kf.square())).clamp(0.0, 1.0)
        n_tok = int(qf.shape[0] * qf.shape[1])

        st["Q_sum"] += qf.square().sum(dim=(0, 1)).cpu().double()
        st["rho_sum"] += rho.sum(dim=(0, 1)).cpu().double()
        st["token_count"] += n_tok

    @torch.no_grad()
    def record_state(self, layer_idx: int, state: torch.Tensor) -> None:
        """Record a recurrent state matrix S of shape [B, H, dk, dv] at a window boundary."""
        st = self._layers[int(layer_idx)]
        sf = state.float()
        bsz = int(sf.shape[0])
        st["E_sum"] += sf.square().sum(dim=0).cpu().double()

        # BCH-v3: project state into U_v eigenbasis and accumulate L_p kurtosis-aware energy
        uv = st["uv"].to(device=sf.device, dtype=torch.float32)
        s_rot = sf @ uv
        st["E_v3_lp_sum"] += s_rot.abs().pow(self.v3_energy_p).sum(dim=0).cpu().double()

        # Accumulate per-key-channel naive INT4 & INT8 quantization error energy for DAMP
        for prec, key in (("int4", "damp_err_int4_sum"), ("int8", "damp_err_int8_sum")):
            codes, scales = group_quantize_tensor(sf, prec, self.group_size)
            sq = group_dequantize_tensor(codes, scales, prec, self.group_size)
            row_err = (sf - sq).square().sum(dim=-1)  # [B, H, dk]
            st[key] += row_err.sum(dim=0).cpu().double()

        st["E_count"] += bsz

    @torch.no_grad()
    def record_fisher(self, layer_idx: int, q: torch.Tensor, grad_o: torch.Tensor) -> None:
        """Accumulate end-to-end LM Fisher gradient sensitivity for BCH-v3.

        Args:
            q:      Normalized scaled query [B, T, H, dk]
            grad_o: Gradient dL_LM / d(o)   [B, T, H, dv]
        """
        st = self._layers[int(layer_idx)]
        gf = grad_o.detach().float()
        qf = q.detach().float()
        uv = st["uv"].to(device=gf.device, dtype=torch.float32)
        # Value Fisher energy in U_v eigenbasis: E[(grad_o @ U_v)_j^2]
        g_rot = torch.einsum("bthd,hdk->bthk", gf, uv)
        st["F_v_sum"] += g_rot.square().sum(dim=(0, 1)).cpu().double()
        # Exact Key Fisher energy via chain rule: E[q_{t,u}^2 * ||grad_o_t||_2^2]
        tok_w = gf.square().sum(dim=-1, keepdim=True)  # [B, T, H, 1]
        st["Q_fisher_sum"] += (qf.square() * tok_w).sum(dim=(0, 1)).cpu().double()
        st["fisher_token_count"] += int(gf.shape[0] * gf.shape[1])

    def finalize(
        self,
        *,
        horizon: int = 2048,
        window_size: int = 16,
        w_min: float = 0.05,
        w_max: float = 20.0,
        seed: int = 5540,
    ) -> Dict[str, Any]:
        """Solve BCH-Alt (BCD), BCH-v2 (1D), and DAMP channel rankings for all layers."""
        layers_out: Dict[str, Any] = {}
        for layer_idx, st in sorted(self._layers.items()):
            e_cnt = max(st["E_count"], 1)
            t_cnt = max(st["token_count"], 1)
            E = st["E_sum"] / e_cnt
            Q = st["Q_sum"] / t_cnt
            rho = (st["rho_sum"] / t_cnt).clamp(0.0, 1.0)
            gamma = compute_temporal_gamma(rho, horizon=horizon, window_size=window_size)
            M = st["M"]

            bcd = solve_bch_alt_bcd(E, Q, gamma, M, w_min=w_min, w_max=w_max)
            bcd_no_temp = solve_bch_alt_bcd(E, Q, torch.ones_like(gamma), M, w_min=w_min, w_max=w_max)
            wk_1d, wv_1d = solve_bch_v2_closed_form(E, Q, gamma, M, w_min=w_min, w_max=w_max)
            sk, sv = make_random_signs(layer_idx, st["num_heads"], st["dk"], st["dv"], seed=seed)

            # BCH-v3: L_p kurtosis-aware energy in U_v eigenbasis + Fisher-blended sensitivity
            E_v3 = (st["E_v3_lp_sum"] / e_cnt).clamp_min(1e-24).pow(2.0 / self.v3_energy_p)
            M_v3 = st["eigvals"].clamp_min(1e-12)
            Q_v3 = Q.clamp_min(1e-12)
            alpha_f = float(max(0.0, min(1.0, self.v3_fisher_alpha)))
            if st["fisher_token_count"] > 0 and alpha_f > 0.0:
                f_cnt = max(st["fisher_token_count"], 1)
                F_v = (st["F_v_sum"] / f_cnt).clamp_min(1e-24)
                Q_f = (st["Q_fisher_sum"] / f_cnt).clamp_min(1e-24)
                # Normalize per-head means before geometric blend so scale is preserved
                F_v_norm = F_v * (M_v3.mean(dim=-1, keepdim=True) / F_v.mean(dim=-1, keepdim=True).clamp_min(1e-24))
                Q_f_norm = Q_f * (Q_v3.mean(dim=-1, keepdim=True) / Q_f.mean(dim=-1, keepdim=True).clamp_min(1e-24))
                M_v3 = M_v3.pow(1.0 - alpha_f) * F_v_norm.pow(alpha_f)
                Q_v3 = Q_v3.pow(1.0 - alpha_f) * Q_f_norm.pow(alpha_f)
            bcd_v3 = solve_bch_alt_bcd(E_v3, Q_v3, gamma, M_v3, w_min=w_min, w_max=w_max)
            pred_ratio_v3 = (bcd_v3.final_obj - bcd_v3.initial_obj).exp()

            # DAMP risk ranking: R_u = gamma_u * E[||Delta S_u||^2]
            risk_int4 = (gamma * (st["damp_err_int4_sum"] / e_cnt)).float()
            risk_int8 = (gamma * (st["damp_err_int8_sum"] / e_cnt)).float()
            damp_rank_int4 = torch.argsort(risk_int4, dim=-1, descending=True)
            damp_rank_int8 = torch.argsort(risk_int8, dim=-1, descending=True)

            # Theoretical MSE reduction ratio predicted by the GP objective: exp(final - initial)
            pred_ratio = (bcd.final_obj - bcd.initial_obj).exp()

            layers_out[str(layer_idx)] = {
                "layer_idx": layer_idx,
                "num_heads": st["num_heads"],
                "dk": st["dk"],
                "dv": st["dv"],
                "wk": bcd.wk,
                "wv": bcd.wv,
                "wk_no_temporal": bcd_no_temp.wk,
                "wv_no_temporal": bcd_no_temp.wv,
                "wk_1d": wk_1d,
                "wv_1d": wv_1d,
                "wk_v3": bcd_v3.wk,
                "wv_v3": bcd_v3.wv,
                "uv_v3": st["uv"].float(),
                "sk": sk,
                "sv": sv,
                "E": E.float(),
                "E_v3": E_v3.float(),
                "Q": Q.float(),
                "Q_v3": Q_v3.float(),
                "rho": rho.float(),
                "gamma": gamma.float(),
                "M": M.float(),
                "M_v3": M_v3.float(),
                "v3_solver": {
                    "iterations": bcd_v3.iterations,
                    "kkt_residual": bcd_v3.kkt_residual,
                    "converged": bcd_v3.converged,
                    "mean_predicted_mse_ratio": float(pred_ratio_v3.mean().item()),
                    "used_fisher": bool(st["fisher_token_count"] > 0 and alpha_f > 0.0),
                    "energy_p": self.v3_energy_p,
                    "fisher_alpha": alpha_f,
                },
                "damp_risk_int4": risk_int4,
                "damp_risk_int8": risk_int8,
                "damp_rank_int4": damp_rank_int4,
                "damp_rank_int8": damp_rank_int8,
                "solver": {
                    "iterations": bcd.iterations,
                    "kkt_residual": bcd.kkt_residual,
                    "gm_error_k": bcd.gm_error_k,
                    "gm_error_v": bcd.gm_error_v,
                    "converged": bcd.converged,
                    "mean_predicted_mse_ratio": float(pred_ratio.mean().item()),
                    "min_predicted_mse_ratio": float(pred_ratio.min().item()),
                },
            }

        return {
            "meta": {
                "horizon": int(horizon),
                "window_size": int(window_size),
                "group_size": self.group_size,
                "w_min": float(w_min),
                "w_max": float(w_max),
                "seed": int(seed),
                "num_layers": len(layers_out),
            },
            "layers": layers_out,
        }


def build_layer_transforms_from_artifact(
    artifact: Dict[str, Any],
    device: torch.device | str = "cpu",
    use_1d: bool = False,
    mode: str = "bch_alt",
) -> Dict[int, BilateralHadamardTransform]:
    """Reconstruct per-layer BilateralHadamardTransform objects from a saved calibration artifact."""
    eff_mode = "bch_v2" if use_1d else mode.lower()
    transforms: Dict[int, BilateralHadamardTransform] = {}
    for k, entry in artifact["layers"].items():
        idx = int(k)
        uv = None
        if eff_mode in ("bch_alt", "bch", "ours"):
            wk = entry["wk"]
            wv = entry["wv"]
            rotate_k, rotate_v = True, True
        elif eff_mode in ("bch_v2", "bch1d"):
            wk = entry["wk_1d"]
            wv = entry["wv_1d"]
            rotate_k, rotate_v = True, False
        elif eff_mode == "hadamard_only":
            wk = torch.ones_like(entry["wk"])
            wv = torch.ones_like(entry["wv"])
            rotate_k, rotate_v = True, True
        elif eff_mode == "bch_no_temporal":
            if "wk_no_temporal" in entry and "wv_no_temporal" in entry:
                wk = entry["wk_no_temporal"]
                wv = entry["wv_no_temporal"]
            else:
                bcd_nt = solve_bch_alt_bcd(entry["E"], entry["Q"], torch.ones_like(entry["Q"]), entry["M"])
                wk, wv = bcd_nt.wk, bcd_nt.wv
            rotate_k, rotate_v = True, True
            uv = None
        elif eff_mode == "bch_v3":
            wk = entry["wk_v3"]
            wv = entry["wv_v3"]
            uv = entry.get("uv_v3")
            rotate_k, rotate_v = True, True
        else:
            raise ValueError(f"Unknown transform mode: {mode!r}")

        transforms[idx] = BilateralHadamardTransform(
            wk=wk.to(device=device, dtype=torch.float32),
            wv=wv.to(device=device, dtype=torch.float32),
            sk=entry["sk"].to(device=device, dtype=torch.float32),
            sv=entry["sv"].to(device=device, dtype=torch.float32),
            rotate_k=rotate_k,
            rotate_v=rotate_v,
            uv=uv.to(device=device, dtype=torch.float32) if uv is not None else None,
        )
    return transforms
