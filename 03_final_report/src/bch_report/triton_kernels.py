"""Portable Triton Fused Kernels for BCH-Alt 4-bit / NF4 Recurrent-State Inference.

Portable across NVIDIA Ampere (RTX 3070 sm_86, A100 sm_80), Ada (RTX 4090 sm_89),
and Hopper (H100 sm_90) via Triton JIT compilation, with automatic PyTorch
fallback on CPU or when Triton is unavailable.

Kernels implemented:
  1. `fused_int4_state_readout`:
     Computes y = q_rot^T S_q directly from packed uint8 INT4 codes + FP16
     group-32 scales inside GPU registers/SRAM — ZERO FP32 state writeback to HBM!
  2. `fused_nf4_state_readout`:
     Computes y = q_rot^T S_q directly from packed uint8 NF4 indices + FP16
     group-32 scales + 16-entry NormalFloat4 LUT inside registers/SRAM.
  3. `fused_int4_group_quantize`:
     Single-pass group-32 AbsMax scale computation, rounding, and 2-per-byte
     signed nibble packing in SRAM/registers (eliminates intermediate HBM passes).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


if HAS_TRITON:

    @triton.jit
    def _nf4_decode_reg(idx):
        """Zero-memory-traffic register binary-tree lookup for exact QLoRA 16-level NF4."""
        # Lower 8 levels (idx 0..7)
        l01 = tl.where((idx & 1) == 0, -1.0, -0.6961928009986877)
        l23 = tl.where((idx & 1) == 0, -0.5250730514526367, -0.39491748809814453)
        l03 = tl.where((idx & 2) == 0, l01, l23)
        l45 = tl.where((idx & 1) == 0, -0.28444138169288635, -0.18477343022823334)
        l67 = tl.where((idx & 1) == 0, -0.09105003625154495, 0.0)
        l47 = tl.where((idx & 2) == 0, l45, l67)
        lo_half = tl.where((idx & 4) == 0, l03, l47)

        # Upper 8 levels (idx 8..15)
        u01 = tl.where((idx & 1) == 0, 0.07958029955625534, 0.16093020141124725)
        u23 = tl.where((idx & 1) == 0, 0.24611230194568634, 0.33791524171829224)
        u03 = tl.where((idx & 2) == 0, u01, u23)
        u45 = tl.where((idx & 1) == 0, 0.44070982933044434, 0.5626170039176941)
        u67 = tl.where((idx & 1) == 0, 0.7229568362236023, 1.0)
        u47 = tl.where((idx & 2) == 0, u45, u67)
        hi_half = tl.where((idx & 4) == 0, u03, u47)

        return tl.where((idx & 8) == 0, lo_half, hi_half).to(tl.float32)

    @triton.jit
    def _fused_int4_matvec_kernel(
        q_ptr,
        codes_ptr,
        scales_ptr,
        out_ptr,
        DK: tl.constexpr,
        HALF_DV: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        HALF_GROUP: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One program per (batch, head): reads packed [DK, DV/2] uint8 -> [DV] float32."""
        pid = tl.program_id(0)
        q_base = q_ptr + pid * DK
        c_base = codes_ptr + pid * (DK * HALF_DV)
        s_base = scales_ptr + pid * (DK * NUM_GROUPS)
        o_base = out_ptr + pid * (HALF_DV * 2)

        col = tl.arange(0, HALF_DV)
        grp_col = col // HALF_GROUP

        acc_even = tl.zeros((HALF_DV,), dtype=tl.float32)
        acc_odd = tl.zeros((HALF_DV,), dtype=tl.float32)

        for k0 in tl.static_range(0, DK, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            if (DK % BLOCK_K) != 0:
                k_mask = k_offs < DK
                q_vec = tl.load(q_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                c_offs = k_offs[:, None] * HALF_DV + col[None, :]
                packed = tl.load(c_base + c_offs, mask=k_mask[:, None], other=0)
                s_offs = k_offs[:, None] * NUM_GROUPS + grp_col[None, :]
                sc = tl.load(s_base + s_offs, mask=k_mask[:, None], other=0.0).to(tl.float32)
            else:
                q_vec = tl.load(q_base + k_offs).to(tl.float32)
                c_offs = k_offs[:, None] * HALF_DV + col[None, :]
                packed = tl.load(c_base + c_offs)
                s_offs = k_offs[:, None] * NUM_GROUPS + grp_col[None, :]
                sc = tl.load(s_base + s_offs).to(tl.float32)
            q_sc = q_vec[:, None] * sc

            lo_u = (packed & 0x0F).to(tl.int32)
            hi_u = ((packed >> 4) & 0x0F).to(tl.int32)
            lo_f = tl.where(lo_u >= 8, lo_u - 16, lo_u).to(tl.float32)
            hi_f = tl.where(hi_u >= 8, hi_u - 16, hi_u).to(tl.float32)

            acc_even += tl.sum(q_sc * lo_f, axis=0)
            acc_odd += tl.sum(q_sc * hi_f, axis=0)

        out_vec = tl.interleave(acc_even, acc_odd)
        out_offs = tl.arange(0, HALF_DV * 2)
        tl.store(o_base + out_offs, out_vec)

    @triton.jit
    def _fused_nf4_matvec_kernel(
        q_ptr,
        codes_ptr,
        scales_ptr,
        out_ptr,
        DK: tl.constexpr,
        HALF_DV: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        HALF_GROUP: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One program per (batch, head): reads packed [DK, DV/2] uint8 NF4 -> [DV] float32 (register LUT)."""
        pid = tl.program_id(0)
        q_base = q_ptr + pid * DK
        c_base = codes_ptr + pid * (DK * HALF_DV)
        s_base = scales_ptr + pid * (DK * NUM_GROUPS)
        o_base = out_ptr + pid * (HALF_DV * 2)

        col = tl.arange(0, HALF_DV)
        grp_col = col // HALF_GROUP

        acc_even = tl.zeros((HALF_DV,), dtype=tl.float32)
        acc_odd = tl.zeros((HALF_DV,), dtype=tl.float32)

        for k0 in tl.static_range(0, DK, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            if (DK % BLOCK_K) != 0:
                k_mask = k_offs < DK
                q_vec = tl.load(q_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                c_offs = k_offs[:, None] * HALF_DV + col[None, :]
                packed = tl.load(c_base + c_offs, mask=k_mask[:, None], other=0)
                s_offs = k_offs[:, None] * NUM_GROUPS + grp_col[None, :]
                sc = tl.load(s_base + s_offs, mask=k_mask[:, None], other=0.0).to(tl.float32)
            else:
                q_vec = tl.load(q_base + k_offs).to(tl.float32)
                c_offs = k_offs[:, None] * HALF_DV + col[None, :]
                packed = tl.load(c_base + c_offs)
                s_offs = k_offs[:, None] * NUM_GROUPS + grp_col[None, :]
                sc = tl.load(s_base + s_offs).to(tl.float32)
            q_sc = q_vec[:, None] * sc

            lo_f = _nf4_decode_reg((packed & 0x0F).to(tl.int32))
            hi_f = _nf4_decode_reg(((packed >> 4) & 0x0F).to(tl.int32))

            acc_even += tl.sum(q_sc * lo_f, axis=0)
            acc_odd += tl.sum(q_sc * hi_f, axis=0)

        out_vec = tl.interleave(acc_even, acc_odd)
        out_offs = tl.arange(0, HALF_DV * 2)
        tl.store(o_base + out_offs, out_vec)

    @triton.jit
    def _fused_int4_group_quantize_kernel(
        z_ptr,
        codes_ptr,
        scales_ptr,
        NUM_ROWS,
        HALF_GROUP: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        """Single-pass group-32 INT4 quantize + pack directly into uint8 + fp16 scales.

        Each group of `2 * HALF_GROUP` (=32) consecutive elements in `z` produces
        1 fp16 scale and `HALF_GROUP` (=16) packed uint8 bytes.
        """
        pid = tl.program_id(0)
        g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_offs < NUM_ROWS

        pair_offs = tl.arange(0, HALF_GROUP)  # 0..15
        even_idx = g_offs[:, None] * (2 * HALF_GROUP) + (2 * pair_offs[None, :])
        odd_idx = even_idx + 1

        z_even = tl.load(z_ptr + even_idx, mask=g_mask[:, None], other=0.0).to(tl.float32)
        z_odd = tl.load(z_ptr + odd_idx, mask=g_mask[:, None], other=0.0).to(tl.float32)

        max_even = tl.max(tl.abs(z_even), axis=1)
        max_odd = tl.max(tl.abs(z_odd), axis=1)
        maxabs = tl.maximum(max_even, max_odd)

        raw_scale = tl.where(maxabs == 0.0, 1.0, maxabs / 7.0)
        scale_fp16 = raw_scale.to(tl.float16)
        tl.store(scales_ptr + g_offs, scale_fp16, mask=g_mask)

        scale_eff = tl.maximum(scale_fp16.to(tl.float32), 1e-12)[:, None]

        # Round-to-nearest (half-away / bankers via rint) and clamp [-7, 7]
        q_even = tl.extra.cuda.libdevice.rint(z_even / scale_eff)
        q_odd = tl.extra.cuda.libdevice.rint(z_odd / scale_eff)
        q_even = tl.minimum(tl.maximum(q_even, -7.0), 7.0).to(tl.int32)
        q_odd = tl.minimum(tl.maximum(q_odd, -7.0), 7.0).to(tl.int32)

        packed = ((q_even & 0x0F) | ((q_odd & 0x0F) << 4)).to(tl.uint8)
        c_offs = g_offs[:, None] * HALF_GROUP + pair_offs[None, :]
        tl.store(codes_ptr + c_offs, packed, mask=g_mask[:, None])


def can_use_triton_readout(
    q_rot: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> bool:
    if not HAS_TRITON or not q_rot.is_cuda or not codes.is_cuda:
        return False
    dk = codes.shape[-2]
    half_dv = codes.shape[-1]
    dv = half_dv * 2
    if group_size < 2 or group_size % 2 != 0 or dv % group_size != 0:
        return False
    return dk >= 1 and _is_power_of_two(half_dv) and _is_power_of_two(group_size // 2)


def fused_int4_state_readout(
    q_rot: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 32,
) -> torch.Tensor:
    """Fused Triton INT4 matvec: computes q_rot @ dequant(codes, scales) in SRAM/registers.

    Args:
        q_rot:  [..., dk] float32 CUDA tensor
        codes:  [..., dk, dv // 2] uint8 CUDA tensor
        scales: [..., dk, dv // group_size, 1] float16 CUDA tensor
    Returns:
        out_rot: [..., dv] float32 CUDA tensor
    """
    lead_shape = q_rot.shape[:-1]
    dk = codes.shape[-2]
    half_dv = codes.shape[-1]
    dv = half_dv * 2
    num_groups = dv // group_size
    n = int(q_rot.numel() // dk)

    q_flat = q_rot.float().contiguous().view(n, dk)
    c_flat = codes.contiguous().view(n, dk, half_dv)
    s_flat = scales.contiguous().view(n, dk, num_groups)
    out = torch.empty((n, dv), dtype=torch.float32, device=q_rot.device)

    block_k = 64 if dk >= 64 else (32 if dk >= 32 else 16)
    _fused_int4_matvec_kernel[(n,)](
        q_flat,
        c_flat,
        s_flat,
        out,
        DK=dk,
        HALF_DV=half_dv,
        NUM_GROUPS=num_groups,
        HALF_GROUP=group_size // 2,
        BLOCK_K=block_k,
        num_warps=2,
    )
    return out.view(*lead_shape, dv)


def fused_nf4_state_readout(
    q_rot: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    lut: Optional[torch.Tensor] = None,
    group_size: int = 32,
) -> torch.Tensor:
    """Fused Triton NF4 matvec: computes q_rot @ dequant_nf4(codes, scales) in registers."""
    lead_shape = q_rot.shape[:-1]
    dk = codes.shape[-2]
    half_dv = codes.shape[-1]
    dv = half_dv * 2
    num_groups = dv // group_size
    n = int(q_rot.numel() // dk)

    q_flat = q_rot.float().contiguous().view(n, dk)
    c_flat = codes.contiguous().view(n, dk, half_dv)
    s_flat = scales.contiguous().view(n, dk, num_groups)
    out = torch.empty((n, dv), dtype=torch.float32, device=q_rot.device)

    block_k = 64 if dk >= 64 else (32 if dk >= 32 else 16)
    _fused_nf4_matvec_kernel[(n,)](
        q_flat,
        c_flat,
        s_flat,
        out,
        DK=dk,
        HALF_DV=half_dv,
        NUM_GROUPS=num_groups,
        HALF_GROUP=group_size // 2,
        BLOCK_K=block_k,
        num_warps=2,
    )
    return out.view(*lead_shape, dv)


def fused_int4_group_quantize(
    z: torch.Tensor,
    group_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass Triton group-32 INT4 quantize + nibble pack.

    Args:
        z: [..., dv] float tensor on CUDA (dv % group_size == 0)
    Returns:
        (codes [..., dv // 2] uint8, scales [..., dv // group_size, 1] float16)
    """
    zf = z.float().contiguous()
    orig_lead = zf.shape[:-1]
    dv = zf.shape[-1]
    num_groups_per_row = dv // group_size
    total_groups = int(zf.numel() // group_size)
    half_group = group_size // 2

    codes = torch.empty((*orig_lead, dv // 2), dtype=torch.uint8, device=zf.device)
    scales = torch.empty((*orig_lead, num_groups_per_row, 1), dtype=torch.float16, device=zf.device)

    block_groups = 32
    grid = (triton.cdiv(total_groups, block_groups),)
    _fused_int4_group_quantize_kernel[grid](
        zf,
        codes,
        scales,
        total_groups,
        HALF_GROUP=half_group,
        BLOCK_GROUPS=block_groups,
        num_warps=4,
    )
    return codes, scales
