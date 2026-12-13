"""Recurrent-State Quantizers for Linear Attention (GDN & KDA).

Implements all five methods required by the CSCI5540 Final Report under a
unified group-32 quantization interface (compatible with window_size=16):

1. FullPrecisionQuantizer (FP16 / FP32 ceiling)
2. NaiveAbsMaxQuantizer   (Group-32 symmetric AbsMax INT8 / INT4 / NF4)
3. DAMPQuantizer          (arXiv:2608.27513 — Decay-Aware Mixed Precision:
                           top-kappa high-risk key channels in FP16, rest INT8/INT4)
4. LeapQuantQuantizer     (arXiv:2609.38166 — Low-rank Compensator Tokens +
                           Row Residual Smoothing + Group-32 INT8/INT4)
5. BCHAltQuantizer        (Ours — Bilateral Channel-Scaled 2D Hadamard Rotation +
                           Group-32 INT8 / packed INT4 / packed NF4)
6. BCHv2Quantizer         (Ours 1D ablation — Key-axis scaling + 1D Hadamard)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Optional, Tuple

import torch

from .hadamard import BilateralHadamardTransform, _get_hadamard_matrix, fwht
from .triton_kernels import (
    HAS_TRITON,
    can_use_triton_bch_quantize,
    can_use_triton_readout,
    fused_bch_quantize,
    fused_bch_readout_128,
    fused_damp_readout,
    fused_int4_group_quantize,
    fused_int4_state_readout,
    fused_int8_group_quantize,
    fused_int8_state_readout,
    fused_leapquant_readout,
    fused_nf4_group_quantize,
    fused_nf4_state_readout,
    fused_nvfp4_group_quantize,
    fused_nvfp4_state_readout,
)


# Exact 16-level NormalFloat4 (NF4) quantiles from Dettmers et al. (QLoRA, 2023)
NF4_LEVELS_LIST = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]
NF4_LEVELS = torch.tensor(NF4_LEVELS_LIST, dtype=torch.float32)
NF4_MIDPOINTS = 0.5 * (NF4_LEVELS[:-1] + NF4_LEVELS[1:])

# Exact 16-level IEEE/NVIDIA FP4 (E2M1) codebook normalized by 6.0:
# {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6} / 6.0 (with -0.0 and +0.0 at idx 7, 8)
NVFP4_LEVELS_LIST = [
    -1.0,
    -2.0 / 3.0,
    -0.5,
    -1.0 / 3.0,
    -0.25,
    -1.0 / 6.0,
    -1.0 / 12.0,
    0.0,
    0.0,
    1.0 / 12.0,
    1.0 / 6.0,
    0.25,
    1.0 / 3.0,
    0.5,
    2.0 / 3.0,
    1.0,
]
NVFP4_LEVELS = torch.tensor(NVFP4_LEVELS_LIST, dtype=torch.float32)
NVFP4_MIDPOINTS = 0.5 * (NVFP4_LEVELS[:-1] + NVFP4_LEVELS[1:])


def _tensor_bytes(t: Optional[torch.Tensor]) -> int:
    return 0 if t is None else int(t.numel() * t.element_size())


def _code_bytes(codes: Optional[torch.Tensor], precision: str) -> int:
    """Exact packed storage bytes for quantized codes (accounts for logical 6-bit packing for int6)."""
    if codes is None:
        return 0
    if precision == "int6":
        return int((codes.numel() * 6 + 7) // 8)
    return _tensor_bytes(codes)


def pack_int4(codes: torch.Tensor) -> torch.Tensor:
    """Pack signed 4-bit integers in [-8, 7] two-per-byte along the last dim."""
    if codes.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for INT4 packing, got {codes.shape[-1]}")
    c = codes.to(torch.int16) & 0x0F
    return (c[..., 0::2] | (c[..., 1::2] << 4)).to(torch.uint8)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack two signed 4-bit integers per byte into float32."""
    lo = (packed & 0x0F).to(torch.int16)
    hi = ((packed >> 4) & 0x0F).to(torch.int16)
    c = torch.stack((lo, hi), dim=-1).flatten(-2)
    return torch.where(c >= 8, c - 16, c).float()


def pack_uint4(indices: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 4-bit indices in [0, 15] two-per-byte along the last dim."""
    if indices.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for UINT4 packing, got {indices.shape[-1]}")
    c = indices.to(torch.uint8) & 0x0F
    return (c[..., 0::2] | (c[..., 1::2] << 4)).contiguous()


def unpack_uint4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack unsigned 4-bit indices in [0, 15] into int64 lookup indices."""
    lo = (packed & 0x0F).to(torch.long)
    hi = ((packed >> 4) & 0x0F).to(torch.long)
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def group_quantize_tensor(
    x: torch.Tensor,
    precision: str,
    group_size: int = 32,
    scale_dtype: torch.dtype = torch.float16,
    nf4_clip_search: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Group-wise quantization along the last axis.

    Args:
        x: Tensor of shape [..., N] where N % group_size == 0.
        precision: One of 'int8', 'int4', 'nf4'.
        group_size: Elements per quantization group (default 32).
        scale_dtype: Storage dtype for group scales (default float16).
        nf4_clip_search: For NF4, search candidate clip ratios against maxabs
            to minimize per-group quantized reconstruction MSE (default True).

    Returns:
        (packed_codes, scales)
    """
    xf = x.float()
    if xf.shape[-1] % group_size != 0:
        raise ValueError(f"Last dim {xf.shape[-1]} must be divisible by group_size={group_size}")
    blocks = xf.unflatten(-1, (-1, group_size))
    maxabs = blocks.abs().amax(dim=-1, keepdim=True)

    if precision in ("int8", "int6"):
        qmax = 127 if precision == "int8" else 31
        if (
            HAS_TRITON
            and xf.is_cuda
            and scale_dtype == torch.float16
            and group_size >= 1
            and (group_size & (group_size - 1)) == 0
            and xf.numel() > 0
        ):
            return fused_int8_group_quantize(xf, group_size=group_size, qmax=qmax)
        scale = torch.where(maxabs == 0, torch.ones_like(maxabs), maxabs / float(qmax))
        scale_stored = scale.to(scale_dtype)
        scale_eff = scale_stored.float().clamp_min(1e-12)
        codes = (blocks / scale_eff).round().clamp(-qmax, qmax).to(torch.int8).flatten(-2)
        return codes, scale_stored

    if precision == "int4":
        if (
            HAS_TRITON
            and xf.is_cuda
            and scale_dtype == torch.float16
            and group_size >= 2
            and (group_size & (group_size - 1)) == 0
            and xf.numel() > 0
        ):
            return fused_int4_group_quantize(xf, group_size=group_size)
        scale = torch.where(maxabs == 0, torch.ones_like(maxabs), maxabs / 7.0)
        scale_stored = scale.to(scale_dtype)
        scale_eff = scale_stored.float().clamp_min(1e-12)
        q = (blocks / scale_eff).round().clamp(-7, 7).flatten(-2)
        return pack_int4(q), scale_stored

    if precision in ("nf4", "nvfp4"):
        is_nvfp4 = precision == "nvfp4"
        if (
            HAS_TRITON
            and xf.is_cuda
            and scale_dtype == torch.float16
            and group_size >= 2
            and (group_size & (group_size - 1)) == 0
            and xf.numel() > 0
        ):
            if is_nvfp4:
                return fused_nvfp4_group_quantize(xf, group_size=group_size, clip_search=nf4_clip_search)
            return fused_nf4_group_quantize(xf, group_size=group_size, clip_search=nf4_clip_search)
        midpoints = (NVFP4_MIDPOINTS if is_nvfp4 else NF4_MIDPOINTS).to(device=xf.device, dtype=torch.float32)
        lut = (NVFP4_LEVELS if is_nvfp4 else NF4_LEVELS).to(device=xf.device, dtype=torch.float32)
        if nf4_clip_search:
            ratios = torch.tensor((0.78, 0.85, 0.92, 0.96, 1.00), device=xf.device, dtype=torch.float32)
            ratio_view = ratios.view((len(ratios),) + (1,) * maxabs.ndim)
            cand_scales = maxabs.unsqueeze(0) * ratio_view
            cand_scales = torch.where(cand_scales == 0, torch.ones_like(cand_scales), cand_scales)
            cand_stored = cand_scales.to(scale_dtype)
            cand_eff = cand_stored.float().clamp_min(1e-12)
            normed = (blocks.unsqueeze(0) / cand_eff).clamp(-1.0, 1.0)
            idx_all = torch.bucketize(normed.contiguous(), midpoints)
            recon_all = lut[idx_all] * cand_eff
            mse_all = (recon_all - blocks.unsqueeze(0)).square().mean(dim=-1)
            best_r = mse_all.argmin(dim=0)
            scale_stored = torch.gather(cand_stored, 0, best_r.unsqueeze(0).unsqueeze(-1)).squeeze(0)
            best_idx_gather = best_r.unsqueeze(0).unsqueeze(-1).expand((1,) + blocks.shape)
            idx = torch.gather(idx_all, 0, best_idx_gather).squeeze(0).flatten(-2)
            return pack_uint4(idx), scale_stored

        scale = torch.where(maxabs == 0, torch.ones_like(maxabs), maxabs)
        scale_stored = scale.to(scale_dtype)
        scale_eff = scale_stored.float().clamp_min(1e-12)
        normed = (blocks / scale_eff).clamp(-1.0, 1.0)
        idx = torch.bucketize(normed.contiguous(), midpoints).flatten(-2)
        return pack_uint4(idx), scale_stored

    raise ValueError(f"Unsupported group precision: {precision!r}")


def group_dequantize_tensor(
    codes: torch.Tensor,
    scales: torch.Tensor,
    precision: str,
    group_size: int = 32,
) -> torch.Tensor:
    """Inverse of `group_quantize_tensor`, returning float32 tensor."""
    if precision in ("int8", "int6"):
        vals = codes.float()
    elif precision == "int4":
        vals = unpack_int4(codes)
    elif precision == "nf4":
        idx = unpack_uint4(codes)
        lut = NF4_LEVELS.to(device=codes.device, dtype=torch.float32)
        vals = lut[idx]
    elif precision == "nvfp4":
        idx = unpack_uint4(codes)
        lut = NVFP4_LEVELS.to(device=codes.device, dtype=torch.float32)
        vals = lut[idx]
    else:
        raise ValueError(f"Unsupported group precision: {precision!r}")
    return (vals.unflatten(-1, (-1, group_size)) * scales.float()).flatten(-2)


@dataclass
class QuantizedState:
    """Container holding a compressed recurrent state and its exact byte breakdown."""

    method: str
    precision: str
    shape: Tuple[int, ...]
    dequantize_fn: object
    byte_breakdown: Dict[str, int] = field(default_factory=dict)
    read_fn: Optional[object] = None

    def dequantize(self) -> torch.Tensor:
        return self.dequantize_fn()

    def read(self, q: torch.Tensor) -> torch.Tensor:
        """Compute S_q^T q; uses fast rotated readout when available."""
        if self.read_fn is not None:
            return self.read_fn(q)
        s = self.dequantize()
        return (q.float().unsqueeze(-2) @ s.float()).squeeze(-2)

    @property
    def num_elements(self) -> int:
        return int(math.prod(self.shape))

    @property
    def total_bytes(self) -> int:
        return int(sum(self.byte_breakdown.values()))

    @property
    def effective_bits(self) -> float:
        return 8.0 * self.total_bytes / max(self.num_elements, 1)


class BaseStateQuantizer:
    """Common interface for all recurrent-state quantization algorithms."""

    name: str = "base"

    def __init__(self, precision: str = "int4", group_size: int = 32) -> None:
        self.precision = precision.lower()
        self.group_size = int(group_size)

    def quantize(self, state: torch.Tensor) -> QuantizedState:
        raise NotImplementedError

    def quantize_dequantize(self, state: torch.Tensor) -> torch.Tensor:
        return self.quantize(state).dequantize()


class FullPrecisionQuantizer(BaseStateQuantizer):
    """Unquantized ceiling baseline (FP16 / BF16 / FP32)."""

    name = "full_precision"

    def __init__(self, precision: str = "fp16", group_size: int = 32) -> None:
        super().__init__(precision=precision, group_size=group_size)
        dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
        if self.precision not in dtype_map:
            raise ValueError(f"FullPrecisionQuantizer expects fp16/bf16/fp32, got {precision}")
        self.storage_dtype = dtype_map[self.precision]

    def quantize(self, state: torch.Tensor) -> QuantizedState:
        stored = state.to(dtype=self.storage_dtype).contiguous()
        sdtype = self.storage_dtype

        def _read(q: torch.Tensor) -> torch.Tensor:
            return (q.to(dtype=sdtype).unsqueeze(-2) @ stored).squeeze(-2).float()

        return QuantizedState(
            method=self.name,
            precision=self.precision,
            shape=tuple(state.shape),
            dequantize_fn=lambda: stored.float(),
            read_fn=_read,
            byte_breakdown={"state_raw": _tensor_bytes(stored)},
        )


class NaiveAbsMaxQuantizer(BaseStateQuantizer):
    """Naive group-32 symmetric AbsMax quantization (INT8 / INT4 / NF4)."""

    name = "naive"

    def __init__(self, precision: str = "int4", group_size: int = 32) -> None:
        super().__init__(precision=precision, group_size=group_size)
        if self.precision not in ("int8", "int6", "int4", "nf4", "nvfp4"):
            raise ValueError(f"NaiveAbsMaxQuantizer expects int8/int6/int4/nf4/nvfp4, got {precision}")

    def quantize(self, state: torch.Tensor) -> QuantizedState:
        codes, scales = group_quantize_tensor(state, self.precision, self.group_size)
        prec = self.precision
        grp = self.group_size

        def _read(q: torch.Tensor) -> torch.Tensor:
            if prec in ("int8", "int6") and can_use_triton_readout(q, codes, scales, grp):
                return fused_int8_state_readout(q, codes, scales, group_size=grp)
            if prec == "int4" and can_use_triton_readout(q, codes, scales, grp):
                return fused_int4_state_readout(q, codes, scales, group_size=grp)
            if prec == "nf4" and can_use_triton_readout(q, codes, scales, grp):
                return fused_nf4_state_readout(q, codes, scales, group_size=grp)
            if prec == "nvfp4" and can_use_triton_readout(q, codes, scales, grp):
                return fused_nvfp4_state_readout(q, codes, scales, group_size=grp)
            s = group_dequantize_tensor(codes, scales, prec, grp)
            return (q.float().unsqueeze(-2) @ s).squeeze(-2)

        return QuantizedState(
            method=self.name,
            precision=self.precision,
            shape=tuple(state.shape),
            dequantize_fn=lambda: group_dequantize_tensor(codes, scales, self.precision, self.group_size),
            read_fn=_read,
            byte_breakdown={
                "codes": _code_bytes(codes, self.precision),
                "group_scales": _tensor_bytes(scales),
            },
        )


class DAMPQuantizer(BaseStateQuantizer):
    """DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization (arXiv:2608.27513).

    Protects the top-kappa highest-risk key channels per head (selected offline by
    decay-weighted quantization risk R_u = gamma_u * E[||Delta S_u||^2]) in FP16,
    while quantizing the remaining (1 - kappa) key channels with group-32 INT8/INT4.
    """

    name = "damp"

    def __init__(
        self,
        precision: str = "int4",
        group_size: int = 32,
        fp16_ratio: float = 0.20,
        protected_indices: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(precision=precision, group_size=group_size)
        if self.precision not in ("int8", "int4"):
            raise ValueError(f"DAMPQuantizer expects int8/int4, got {precision}")
        if not 0.0 <= fp16_ratio <= 1.0:
            raise ValueError("fp16_ratio must be in [0, 1]")
        self.fp16_ratio = float(fp16_ratio)
        # protected_indices: optional LongTensor of shape [H, k_fp16] from offline calibration
        self.protected_indices = protected_indices

    def _split_indices(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (fp16_idx, quant_idx) each of shape [H, k_*]."""
        h, dk, _ = state.shape[-3], state.shape[-2], state.shape[-1]
        k_fp16 = int(round(dk * self.fp16_ratio))
        device = state.device

        if self.protected_indices is not None:
            idx = self.protected_indices.to(device=device, dtype=torch.long)
            if idx.shape[0] != h:
                raise ValueError(f"DAMP protected_indices head mismatch: {idx.shape[0]} vs {h}")
            k_fp16 = min(k_fp16, idx.shape[1])
            fp16_idx = idx[:, :k_fp16]
        else:
            # Online fallback when uncalibrated: protect rows with highest L2 energy
            row_energy = state.float().square().mean(dim=-1)  # [..., H, dk]
            while row_energy.ndim > 2:
                row_energy = row_energy.mean(dim=0)
            fp16_idx = torch.topk(row_energy, k=k_fp16, dim=-1).indices if k_fp16 > 0 else torch.empty((h, 0), dtype=torch.long, device=device)

        # Build complementary index list per head
        mask = torch.ones((h, dk), dtype=torch.bool, device=device)
        if k_fp16 > 0:
            mask.scatter_(1, fp16_idx, False)
        quant_idx = torch.nonzero(mask, as_tuple=False)[:, 1].reshape(h, dk - k_fp16)
        return fp16_idx, quant_idx

    def quantize(self, state: torch.Tensor) -> QuantizedState:
        orig_shape = tuple(state.shape)
        xf = state.float()
        has_batch = xf.ndim == 4
        if not has_batch:
            xf = xf.unsqueeze(0)
        bsz, h, dk, dv = xf.shape

        fp16_idx, quant_idx = self._split_indices(xf)
        k_fp16 = fp16_idx.shape[1]
        k_quant = quant_idx.shape[1]

        # Gather FP16 protected key channels: [B, H, k_fp16, dv]
        if k_fp16 > 0:
            idx_hi = fp16_idx.unsqueeze(0).unsqueeze(-1).expand(bsz, h, k_fp16, dv)
            hi_vals = torch.gather(xf, dim=2, index=idx_hi).to(torch.float16).contiguous()
        else:
            idx_hi = None
            hi_vals = torch.empty((bsz, h, 0, dv), dtype=torch.float16, device=xf.device)

        # Gather and group-quantize remaining key channels: [B, H, k_quant, dv]
        if k_quant > 0:
            idx_lo = quant_idx.unsqueeze(0).unsqueeze(-1).expand(bsz, h, k_quant, dv)
            lo_raw = torch.gather(xf, dim=2, index=idx_lo)
            lo_codes, lo_scales = group_quantize_tensor(lo_raw, self.precision, self.group_size)
        else:
            idx_lo = None
            lo_codes = torch.empty((bsz, h, 0, dv // (2 if self.precision == "int4" else 1)), dtype=torch.uint8, device=xf.device)
            lo_scales = torch.empty((bsz, h, 0, dv // self.group_size, 1), dtype=torch.float16, device=xf.device)

        # Index bitmap metadata (1 bit per key channel per head, shared across batch)
        mask_bytes = math.ceil((h * dk) / 8)

        def _dequant() -> torch.Tensor:
            out = torch.empty((bsz, h, dk, dv), dtype=torch.float32, device=xf.device)
            if k_fp16 > 0 and idx_hi is not None:
                out.scatter_(2, idx_hi, hi_vals.float())
            if k_quant > 0 and idx_lo is not None:
                lo_deq = group_dequantize_tensor(lo_codes, lo_scales, self.precision, self.group_size)
                out.scatter_(2, idx_lo, lo_deq)
            return out if has_batch else out.squeeze(0)

        def _read(q: torch.Tensor) -> torch.Tensor:
            if self.precision in ("int8", "int4") and k_quant > 0 and can_use_triton_readout(q, lo_codes, lo_scales, self.group_size):
                return fused_damp_readout(
                    q,
                    lo_codes,
                    lo_scales,
                    quant_idx,
                    hi_vals,
                    fp16_idx,
                    precision=self.precision,
                    group_size=self.group_size,
                )
            s = _dequant()
            return (q.float().unsqueeze(-2) @ s).squeeze(-2)

        return QuantizedState(
            method=self.name,
            precision=self.precision,
            shape=orig_shape,
            dequantize_fn=_dequant,
            read_fn=_read,
            byte_breakdown={
                "codes": _tensor_bytes(lo_codes),
                "group_scales": _tensor_bytes(lo_scales),
                "fp16_protected_channels": _tensor_bytes(hi_vals),
                "channel_mask": mask_bytes,
            },
        )


class LeapQuantQuantizer(BaseStateQuantizer):
    """LeapQuant: Compensator Tokens + Residual Smoothing + Group-32 Quantization (arXiv:2609.38166).

    Decomposes state S into:
      1. Low-rank compensator tokens L @ R (rank r, stored in FP16) capturing dominant outliers
      2. Residual E = S - L @ R
      3. Row-wise smoothing factor s_u = sqrt(mean_j |E_{u,j}|) (stored in FP16)
      4. Balanced residual E_hat = E / s_u quantized via symmetric group-32 INT8 / INT4.
    """

    name = "leapquant"

    def __init__(
        self,
        precision: str = "int4",
        group_size: int = 32,
        rank: Optional[int] = None,
        power_iters: int = 2,
        exact_svd: bool = False,
        compensator_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__(precision=precision, group_size=group_size)
        if self.precision not in ("int8", "int6", "int4", "nf4", "nvfp4"):
            raise ValueError(f"LeapQuantQuantizer expects int8/int6/int4/nf4/nvfp4, got {precision}")
        # Default ranks matching paper / project: r=4 for INT8/INT6, r=6 for 4-bit
        self.rank = int(rank) if rank is not None else (4 if self.precision in ("int8", "int6") else 6)
        self.power_iters = int(power_iters)
        self.exact_svd = bool(exact_svd)
        self.compensator_dtype = compensator_dtype
        self._probe_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}

    def _get_probe(self, dv: int, rank: int, device: torch.device) -> torch.Tensor:
        key = (dv, rank, str(device))
        if key not in self._probe_cache:
            gen = torch.Generator(device="cpu").manual_seed(0x4C5154)
            probe = torch.randn((dv, rank), generator=gen, dtype=torch.float32).to(device)
            self._probe_cache[key] = probe
        return self._probe_cache[key]

    @staticmethod
    def _col_norm(x: torch.Tensor) -> torch.Tensor:
        return x / torch.linalg.vector_norm(x, dim=-2, keepdim=True).clamp_min(1e-20)

    def _fit_compensators(self, state: torch.Tensor, rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if rank <= 0:
            return (
                state.new_empty((*state.shape[:-1], 0)),
                state.new_empty((*state.shape[:-2], 0, state.shape[-1])),
            )
        r = min(rank, state.shape[-2], state.shape[-1])
        if self.exact_svd:
            u, s, vh = torch.linalg.svd(state, full_matrices=False)
            left = u[..., :, :r] * s[..., None, :r]
            right = vh[..., :r, :]
            return left, right

        transposed = state.transpose(-1, -2)
        projected = self._col_norm(state @ self._get_probe(state.shape[-1], r, state.device))
        for _ in range(self.power_iters):
            projected = self._col_norm(state @ self._col_norm(transposed @ projected))

        # Twice-orthogonalized modified Gram-Schmidt for rank stability
        basis = torch.empty_like(projected)
        for col in range(r):
            d = projected[..., col : col + 1]
            if col > 0:
                prev = basis[..., :col]
                prev_t = prev.transpose(-1, -2)
                d = d - prev @ (prev_t @ d)
                d = d - prev @ (prev_t @ d)
            norm = torch.linalg.vector_norm(d, dim=-2, keepdim=True)
            basis[..., col : col + 1] = (d / norm.clamp_min(1e-8)) * (norm > 1e-8)
        right = basis.transpose(-1, -2) @ state
        return basis, right

    def quantize(self, state: torch.Tensor) -> QuantizedState:
        xf = state.float()
        left_f, right_f = self._fit_compensators(xf, self.rank)
        left = left_f.to(self.compensator_dtype).contiguous()
        right = right_f.to(self.compensator_dtype).contiguous()

        residual = xf - (left.float() @ right.float())
        smoothing = residual.abs().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt().to(self.compensator_dtype)
        balanced = residual / smoothing.float().clamp_min(1e-12)
        codes, scales = group_quantize_tensor(balanced, self.precision, self.group_size)

        def _dequant() -> torch.Tensor:
            res_q = group_dequantize_tensor(codes, scales, self.precision, self.group_size)
            return res_q * smoothing.float() + (left.float() @ right.float())

        def _read(q: torch.Tensor) -> torch.Tensor:
            if self.precision in ("int8", "int6", "int4", "nf4", "nvfp4") and can_use_triton_readout(q, codes, scales, self.group_size):
                return fused_leapquant_readout(
                    q,
                    codes,
                    scales,
                    smoothing,
                    left,
                    right,
                    precision=self.precision,
                    group_size=self.group_size,
                )
            s = _dequant()
            return (q.float().unsqueeze(-2) @ s).squeeze(-2)

        return QuantizedState(
            method=self.name,
            precision=self.precision,
            shape=tuple(state.shape),
            dequantize_fn=_dequant,
            read_fn=_read,
            byte_breakdown={
                "codes": _code_bytes(codes, self.precision),
                "group_scales": _tensor_bytes(scales),
                "row_smoothing": _tensor_bytes(smoothing),
                "compensators_lr": _tensor_bytes(left) + _tensor_bytes(right),
            },
        )


class BCHAltQuantizer(BaseStateQuantizer):
    """BCH-Alt (Ours): Bilateral Channel-Scaled 2D Hadamard Quantization.

    S_q = W_k^{-1} H_k^T Q_b(H_k W_k S W_v H_v) H_v^T W_v^{-1}

    Supports pure INT8, packed INT4, and packed NF4 (NormalFloat4 matches the
    post-Hadamard i.i.d. Gaussian coordinate distribution).
    """

    name = "bch_alt"

    def __init__(
        self,
        transform: BilateralHadamardTransform,
        precision: str = "int4",
        group_size: int = 32,
    ) -> None:
        super().__init__(precision=precision, group_size=group_size)
        if self.precision not in ("int8", "int6", "int4", "nf4", "nvfp4"):
            raise ValueError(f"BCHAltQuantizer expects int8/int6/int4/nf4/nvfp4, got {precision}")
        self.transform = transform

    def quantize(self, state: torch.Tensor) -> QuantizedState:
        tr = self.transform
        if can_use_triton_bch_quantize(state, self.precision, self.group_size, tr.rotate_k, tr.uv):
            h0 = _get_hadamard_matrix(state.shape[-1], state.device, torch.float32)
            codes, scales = fused_bch_quantize(
                state,
                h0,
                tr.wk,
                tr.wv,
                tr.sk,
                tr.sv,
                precision=self.precision,
                group_size=self.group_size,
                rotate_v=tr.rotate_v,
                clip_search=True,
            )
        else:
            z = tr.forward(state)
            codes, scales = group_quantize_tensor(z, self.precision, self.group_size)

        def _dequant_rotated() -> torch.Tensor:
            return group_dequantize_tensor(codes, scales, self.precision, self.group_size)

        def _dequant() -> torch.Tensor:
            return self.transform.inverse(_dequant_rotated())

        ik_dev = tr.ik.to(device=state.device, dtype=torch.float32).contiguous()
        sk_dev = tr.sk.to(device=state.device, dtype=torch.float32).contiguous()
        sv_dev = tr.sv.to(device=state.device, dtype=torch.float32).contiguous()
        iv_dev = tr.iv.to(device=state.device, dtype=torch.float32).contiguous()

        def _read(q: torch.Tensor) -> torch.Tensor:
            if self.precision in ("int8", "int6", "int4", "nf4", "nvfp4") and can_use_triton_readout(q, codes, scales, self.group_size):
                if tr.uv is None and q.shape[-1] == 128 and state.shape[-1] == 128:
                    return fused_bch_readout_128(
                        q,
                        codes,
                        scales,
                        ik_dev,
                        sk_dev,
                        sv_dev,
                        iv_dev,
                        precision=self.precision,
                        group_size=self.group_size,
                        rotate_k=tr.rotate_k,
                        rotate_v=tr.rotate_v,
                    )
                qf = q.float() * ik_dev
                if tr.rotate_k:
                    qf = fwht(qf, axis=-1) * sk_dev
                if self.precision in ("int8", "int6"):
                    out = fused_int8_state_readout(qf, codes, scales, group_size=self.group_size)
                elif self.precision == "int4":
                    out = fused_int4_state_readout(qf, codes, scales, group_size=self.group_size)
                elif self.precision == "nvfp4":
                    out = fused_nvfp4_state_readout(qf, codes, scales, group_size=self.group_size)
                else:
                    out = fused_nf4_state_readout(qf, codes, scales, group_size=self.group_size)
                if tr.uv is not None:
                    _, rv_inv = tr._ensure_v3_mats(out.device)
                    return (out.unsqueeze(-2) @ rv_inv).squeeze(-2)
                if tr.rotate_v:
                    out = fwht(out, axis=-1) * sv_dev
                return out * iv_dev
            return self.transform.read(_dequant_rotated(), q)

        return QuantizedState(
            method=self.name,
            precision=self.precision,
            shape=tuple(state.shape),
            dequantize_fn=_dequant,
            read_fn=_read,
            byte_breakdown={
                "codes": _code_bytes(codes, self.precision),
                "group_scales": _tensor_bytes(scales),
                "transform_vectors": self.transform.metadata_bytes(torch.float16),
            },
        )


class BCHv2Quantizer(BCHAltQuantizer):
    """BCH-v2 (1D single-axis ablation): Key-axis scaling + 1D Key Hadamard (W_v=I, H_v=I)."""

    name = "bch_v2"

    def __init__(
        self,
        transform: BilateralHadamardTransform,
        precision: str = "int4",
        group_size: int = 32,
    ) -> None:
        if transform.rotate_v:
            transform = BilateralHadamardTransform(
                wk=transform.wk,
                wv=torch.ones_like(transform.wv),
                sk=transform.sk,
                sv=transform.sv,
                rotate_k=True,
                rotate_v=False,
            )
        super().__init__(transform=transform, precision=precision, group_size=group_size)


class BCHv3Quantizer(BCHAltQuantizer):
    """BCH-v3: W_O^T W_O eigenbasis alignment + L_p kurtosis energy + Fisher-weighted BCD."""

    name = "bch_v3"


class BCHHybridQuantizer(BaseStateQuantizer):
    """BCH-Hybrid: Lightweight FP16 Low-Rank Compensator + BCH-Alt Residual Quantization.

    S_q = L @ R + W_k^{-1} H_k^T Q_b(H_k W_k (S - L @ R) W_v H_v) H_v^T W_v^{-1}

    Extracts a compact rank-r FP16 low-rank compensator (default r=2, adding only
    0.50 bits/elem for D=128) to absorb extreme singular outlier modes, then applies
    BCH-Alt's calibrated 2D bilateral Hadamard rotation + INT4/NF4/NVFP4 quantization
    to the residual with single-kernel Triton fused readout.
    """

    name = "bch_hybrid"

    def __init__(
        self,
        transform: BilateralHadamardTransform,
        precision: str = "nf4",
        group_size: int = 32,
        rank: int = 2,
        power_iters: int = 3,
        exact_svd: bool = False,
        compensator_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__(precision=precision, group_size=group_size)
        if self.precision not in ("int8", "int6", "int4", "nf4", "nvfp4"):
            raise ValueError(f"BCHHybridQuantizer expects int8/int6/int4/nf4/nvfp4, got {precision}")
        self.transform = transform
        self.rank = int(rank)
        self.power_iters = int(power_iters)
        self.exact_svd = bool(exact_svd)
        self.compensator_dtype = compensator_dtype
        self._bch = BCHAltQuantizer(transform=transform, precision=self.precision, group_size=group_size)
        self._comp = LeapQuantQuantizer(
            precision="int4",
            group_size=group_size,
            rank=self.rank,
            power_iters=self.power_iters,
            exact_svd=self.exact_svd,
            compensator_dtype=compensator_dtype,
        )
        self._prev_basis: Optional[torch.Tensor] = None

    def reset_state(self) -> None:
        self._prev_basis = None

    def _fit_persistent_compensators(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Warm-started persistent subspace tracking across windows (near-exact SVD without cuSOLVER cost)."""
        r = min(self.rank, state.shape[-2], state.shape[-1])
        if r <= 0:
            return (
                state.new_empty((*state.shape[:-1], 0)),
                state.new_empty((*state.shape[:-2], 0, state.shape[-1])),
            )
        if self.exact_svd:
            return self._comp._fit_compensators(state, r)

        transposed = state.transpose(-1, -2)
        if (
            self._prev_basis is not None
            and self._prev_basis.shape == (*state.shape[:-1], r)
            and self._prev_basis.device == state.device
        ):
            # Warm-start from previous window's orthonormal basis + tiny probe for newly emerging modes
            probe = self._comp._col_norm(state @ self._comp._get_probe(state.shape[-1], r, state.device))
            projected = self._comp._col_norm(self._prev_basis + 1e-3 * probe)
        else:
            projected = self._comp._col_norm(state @ self._comp._get_probe(state.shape[-1], r, state.device))

        for _ in range(self.power_iters):
            projected = self._comp._col_norm(state @ self._comp._col_norm(transposed @ projected))

        # Twice-orthogonalized modified Gram-Schmidt for machine-precision rank stability
        basis = torch.empty_like(projected)
        for col in range(r):
            d = projected[..., col : col + 1]
            if col > 0:
                prev = basis[..., :col]
                prev_t = prev.transpose(-1, -2)
                d = d - prev @ (prev_t @ d)
                d = d - prev @ (prev_t @ d)
            norm = torch.linalg.vector_norm(d, dim=-2, keepdim=True)
            basis[..., col : col + 1] = (d / norm.clamp_min(1e-8)) * (norm > 1e-8)

        self._prev_basis = basis.detach()
        right = basis.transpose(-1, -2) @ state
        return basis, right

    def quantize(self, state: torch.Tensor) -> QuantizedState:
        xf = state.float()
        if self.rank > 0:
            left_f, right_f = self._fit_persistent_compensators(xf)
            left = left_f.to(self.compensator_dtype).contiguous()
            right = right_f.to(self.compensator_dtype).contiguous()
            residual = xf - (left.float() @ right.float())
        else:
            left = xf.new_empty((*xf.shape[:-1], 0), dtype=self.compensator_dtype)
            right = xf.new_empty((*xf.shape[:-2], 0, xf.shape[-1]), dtype=self.compensator_dtype)
            residual = xf

        res_qstate = self._bch.quantize(residual)
        rank = self.rank

        def _dequant() -> torch.Tensor:
            out = res_qstate.dequantize()
            if rank > 0:
                out = out + (left.float() @ right.float())
            return out

        def _read(q: torch.Tensor) -> torch.Tensor:
            out = res_qstate.read(q)
            if rank > 0:
                qf = q.float()
                out = out + ((qf.unsqueeze(-2) @ left.float()) @ right.float()).squeeze(-2)
            return out

        bd = dict(res_qstate.byte_breakdown)
        bd["compensators_lr"] = _tensor_bytes(left) + _tensor_bytes(right)

        return QuantizedState(
            method=self.name,
            precision=self.precision,
            shape=tuple(state.shape),
            dequantize_fn=_dequant,
            read_fn=_read,
            byte_breakdown=bd,
        )


def build_quantizer(
    method: str,
    precision: str,
    group_size: int = 32,
    *,
    transform: Optional[BilateralHadamardTransform] = None,
    damp_protected_indices: Optional[torch.Tensor] = None,
    damp_fp16_ratio: float = 0.20,
    leap_rank: Optional[int] = None,
    leap_exact_svd: bool = False,
    hybrid_rank: Optional[int] = None,
) -> BaseStateQuantizer:
    """Factory creating any configured report quantizer."""
    m = method.lower()
    p = precision.lower()
    if m in ("fp16", "fp32", "bf16", "full_precision", "full"):
        prec = m if m in ("fp16", "fp32", "bf16") else p
        return FullPrecisionQuantizer(precision=prec, group_size=group_size)
    if m in ("naive", "absmax", "naive_absmax"):
        return NaiveAbsMaxQuantizer(precision=p, group_size=group_size)
    if m == "damp":
        return DAMPQuantizer(
            precision=p,
            group_size=group_size,
            fp16_ratio=damp_fp16_ratio,
            protected_indices=damp_protected_indices,
        )
    if m in ("leapquant", "leap"):
        return LeapQuantQuantizer(
            precision=p,
            group_size=group_size,
            rank=leap_rank,
            exact_svd=leap_exact_svd,
        )
    if m in ("bch_alt", "bch", "ours"):
        if transform is None:
            raise ValueError("BCH-Alt quantizer requires a BilateralHadamardTransform")
        return BCHAltQuantizer(transform=transform, precision=p, group_size=group_size)
    if m == "hadamard_only":
        if transform is None:
            raise ValueError("hadamard_only quantizer requires a BilateralHadamardTransform")
        id_transform = BilateralHadamardTransform(
            wk=torch.ones_like(transform.wk),
            wv=torch.ones_like(transform.wv),
            sk=transform.sk,
            sv=transform.sv,
            rotate_k=True,
            rotate_v=True,
        )
        return BCHAltQuantizer(transform=id_transform, precision=p, group_size=group_size)
    if m == "bch_no_temporal":
        if transform is None:
            raise ValueError("bch_no_temporal quantizer requires a BilateralHadamardTransform")
        return BCHAltQuantizer(transform=transform, precision=p, group_size=group_size)
    if m in ("bch_v2", "bch1d"):
        if transform is None:
            raise ValueError("BCH-v2 quantizer requires a BilateralHadamardTransform")
        return BCHv2Quantizer(transform=transform, precision=p, group_size=group_size)
    if m in ("bch_v3", "v3"):
        if transform is None:
            raise ValueError("BCH-v3 quantizer requires a BilateralHadamardTransform")
        return BCHv3Quantizer(transform=transform, precision=p, group_size=group_size)
    if m in ("bch_hybrid", "hybrid"):
        if transform is None:
            raise ValueError("BCH-Hybrid quantizer requires a BilateralHadamardTransform")
        r = hybrid_rank if hybrid_rank is not None else (leap_rank if leap_rank is not None else 2)
        return BCHHybridQuantizer(
            transform=transform,
            precision=p,
            group_size=group_size,
            rank=r,
            exact_svd=leap_exact_svd,
        )
    raise ValueError(f"Unknown quantization method: {method!r}")
