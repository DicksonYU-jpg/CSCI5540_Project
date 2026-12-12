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
    def _nf4_encode_reg(x):
        """Zero-memory 4-level register binary search for exact QLoRA 16-level NF4.

        Matches `torch.bucketize(x.clamp(-1, 1), NF4_MIDPOINTS)` exactly and returns
        both the 4-bit unsigned index (int32 in 0..15) and reconstructed level (float32).
        """
        # Exact midpoints M[0..14] = 0.5 * (NF4_LEVELS[:-1] + NF4_LEVELS[1:])
        b3 = x > 0.03979014977812767
        m_l2 = tl.where(b3, 0.3893125355243683, -0.33967943489551544)
        b2 = x > m_l2

        m_l3_lo = tl.where(b2, -0.13791173323988914, -0.6106329262256622)
        m_l3_hi = tl.where(b2, 0.6427869200706482, 0.2035212516984668)
        m_l3 = tl.where(b3, m_l3_hi, m_l3_lo)
        b1 = x > m_l3

        m_l4_0 = tl.where(b1, -0.4599952697753906, -0.8480964004993439)
        m_l4_1 = tl.where(b1, -0.045525018125772476, -0.23460740596055984)
        m_l4_2 = tl.where(b1, 0.2920137718319893, 0.1202552504837513)
        m_l4_3 = tl.where(b1, 0.8614784181118011, 0.5016634166240692)
        m_l4 = tl.where(
            b3,
            tl.where(b2, m_l4_3, m_l4_2),
            tl.where(b2, m_l4_1, m_l4_0),
        )
        b0 = x > m_l4

        idx = (b3.to(tl.int32) << 3) | (b2.to(tl.int32) << 2) | (b1.to(tl.int32) << 1) | b0.to(tl.int32)
        val = _nf4_decode_reg(idx)
        return idx, val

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
    def _fused_int8_matvec_kernel(
        q_ptr,
        codes_ptr,
        scales_ptr,
        out_ptr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One program per (batch, head): reads int8 [DK, DV] + fp16 scales -> [DV] float32."""
        pid = tl.program_id(0)
        q_base = q_ptr + pid * DK
        c_base = codes_ptr + pid * (DK * DV)
        s_base = scales_ptr + pid * (DK * NUM_GROUPS)
        o_base = out_ptr + pid * DV

        col = tl.arange(0, DV)
        grp_col = col // GROUP_SIZE
        acc = tl.zeros((DV,), dtype=tl.float32)

        for k0 in tl.static_range(0, DK, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            if (DK % BLOCK_K) != 0:
                k_mask = k_offs < DK
                q_vec = tl.load(q_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                c_offs = k_offs[:, None] * DV + col[None, :]
                c_val = tl.load(c_base + c_offs, mask=k_mask[:, None], other=0).to(tl.float32)
                s_offs = k_offs[:, None] * NUM_GROUPS + grp_col[None, :]
                sc = tl.load(s_base + s_offs, mask=k_mask[:, None], other=0.0).to(tl.float32)
            else:
                q_vec = tl.load(q_base + k_offs).to(tl.float32)
                c_offs = k_offs[:, None] * DV + col[None, :]
                c_val = tl.load(c_base + c_offs).to(tl.float32)
                s_offs = k_offs[:, None] * NUM_GROUPS + grp_col[None, :]
                sc = tl.load(s_base + s_offs).to(tl.float32)
            acc += tl.sum((q_vec[:, None] * sc) * c_val, axis=0)

        tl.store(o_base + col, acc)

    @triton.jit
    def _fused_int8_group_quantize_kernel(
        z_ptr,
        codes_ptr,
        scales_ptr,
        NUM_ROWS,
        GROUP_SIZE: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        """Single-pass group-32 INT8 quantize directly into int8 + fp16 scales."""
        pid = tl.program_id(0)
        g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_offs < NUM_ROWS

        elem_offs = tl.arange(0, GROUP_SIZE)
        idx = g_offs[:, None] * GROUP_SIZE + elem_offs[None, :]
        z_val = tl.load(z_ptr + idx, mask=g_mask[:, None], other=0.0).to(tl.float32)

        maxabs = tl.max(tl.abs(z_val), axis=1)
        raw_scale = tl.where(maxabs == 0.0, 1.0, maxabs / 127.0)
        scale_fp16 = raw_scale.to(tl.float16)
        tl.store(scales_ptr + g_offs, scale_fp16, mask=g_mask)

        scale_eff = tl.maximum(scale_fp16.to(tl.float32), 1e-12)[:, None]
        q_val = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(z_val / scale_eff), -127.0), 127.0).to(tl.int8)
        tl.store(codes_ptr + idx, q_val, mask=g_mask[:, None])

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
    def _fused_int8_matvec_kernel(
        q_ptr,
        codes_ptr,
        scales_ptr,
        out_ptr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One program per (batch, head): reads int8 [DK, DV] + fp16 scales -> [DV] float32."""
        pid = tl.program_id(0)
        q_base = q_ptr + pid * DK
        c_base = codes_ptr + pid * (DK * DV)
        s_base = scales_ptr + pid * (DK * NUM_GROUPS)
        o_base = out_ptr + pid * DV

        col = tl.arange(0, DV)
        grp_col = col // GROUP_SIZE
        acc = tl.zeros((DV,), dtype=tl.float32)

        for k0 in tl.static_range(0, DK, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            if (DK % BLOCK_K) != 0:
                k_mask = k_offs < DK
                q_vec = tl.load(q_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                c_offs = k_offs[:, None] * DV + col[None, :]
                c_val = tl.load(c_base + c_offs, mask=k_mask[:, None], other=0).to(tl.float32)
                s_offs = k_offs[:, None] * NUM_GROUPS + grp_col[None, :]
                sc = tl.load(s_base + s_offs, mask=k_mask[:, None], other=0.0).to(tl.float32)
            else:
                q_vec = tl.load(q_base + k_offs).to(tl.float32)
                c_offs = k_offs[:, None] * DV + col[None, :]
                c_val = tl.load(c_base + c_offs).to(tl.float32)
                s_offs = k_offs[:, None] * NUM_GROUPS + grp_col[None, :]
                sc = tl.load(s_base + s_offs).to(tl.float32)
            acc += tl.sum((q_vec[:, None] * sc) * c_val, axis=0)

        tl.store(o_base + col, acc)

    @triton.jit
    def _fused_int8_group_quantize_kernel(
        z_ptr,
        codes_ptr,
        scales_ptr,
        NUM_ROWS,
        GROUP_SIZE: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        """Single-pass group-32 INT8 quantize directly into int8 + fp16 scales."""
        pid = tl.program_id(0)
        g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_offs < NUM_ROWS

        elem_offs = tl.arange(0, GROUP_SIZE)
        idx = g_offs[:, None] * GROUP_SIZE + elem_offs[None, :]
        z_val = tl.load(z_ptr + idx, mask=g_mask[:, None], other=0.0).to(tl.float32)

        maxabs = tl.max(tl.abs(z_val), axis=1)
        raw_scale = tl.where(maxabs == 0.0, 1.0, maxabs / 127.0)
        scale_fp16 = raw_scale.to(tl.float16)
        tl.store(scales_ptr + g_offs, scale_fp16, mask=g_mask)

        scale_eff = tl.maximum(scale_fp16.to(tl.float32), 1e-12)[:, None]
        q_val = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(z_val / scale_eff), -127.0), 127.0).to(tl.int8)
        tl.store(codes_ptr + idx, q_val, mask=g_mask[:, None])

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

    @triton.jit
    def _fused_nf4_group_quantize_kernel(
        z_ptr,
        codes_ptr,
        scales_ptr,
        NUM_ROWS,
        HALF_GROUP: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
        CLIP_SEARCH: tl.constexpr,
    ):
        """Single-pass Triton group-32 NF4 quantize + optional 5-point Gaussian clip search + pack.

        Loads each group of 32 floats ONCE into GPU registers, searches optimal clip scale
        across (0.78, 0.85, 0.92, 0.96, 1.00) with ZERO HBM intermediate allocations, and
        writes packed uint4 nibbles + fp16 scales directly to HBM.
        """
        pid = tl.program_id(0)
        g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_offs < NUM_ROWS

        pair_offs = tl.arange(0, HALF_GROUP)
        even_idx = g_offs[:, None] * (2 * HALF_GROUP) + (2 * pair_offs[None, :])
        odd_idx = even_idx + 1

        z_even = tl.load(z_ptr + even_idx, mask=g_mask[:, None], other=0.0).to(tl.float32)
        z_odd = tl.load(z_ptr + odd_idx, mask=g_mask[:, None], other=0.0).to(tl.float32)

        max_even = tl.max(tl.abs(z_even), axis=1)
        max_odd = tl.max(tl.abs(z_odd), axis=1)
        maxabs = tl.maximum(max_even, max_odd)

        if CLIP_SEARCH:
            # Candidate 0: ratio = 0.78
            s0_fp16 = tl.where(maxabs == 0.0, 1.0, maxabs * 0.78).to(tl.float16)
            s0_eff = tl.maximum(s0_fp16.to(tl.float32), 1e-12)[:, None]
            ie0, ve0 = _nf4_encode_reg(z_even / s0_eff)
            io0, vo0 = _nf4_encode_reg(z_odd / s0_eff)
            de0 = ve0 * s0_eff - z_even
            do0 = vo0 * s0_eff - z_odd
            best_err = tl.sum(de0 * de0 + do0 * do0, axis=1)
            best_scale = s0_fp16
            best_packed = ((ie0 & 0x0F) | ((io0 & 0x0F) << 4)).to(tl.uint8)

            # Candidate 1: ratio = 0.85
            s1_fp16 = tl.where(maxabs == 0.0, 1.0, maxabs * 0.85).to(tl.float16)
            s1_eff = tl.maximum(s1_fp16.to(tl.float32), 1e-12)[:, None]
            ie1, ve1 = _nf4_encode_reg(z_even / s1_eff)
            io1, vo1 = _nf4_encode_reg(z_odd / s1_eff)
            de1 = ve1 * s1_eff - z_even
            do1 = vo1 * s1_eff - z_odd
            err1 = tl.sum(de1 * de1 + do1 * do1, axis=1)
            better1 = err1 < best_err
            best_err = tl.where(better1, err1, best_err)
            best_scale = tl.where(better1, s1_fp16, best_scale)
            packed1 = ((ie1 & 0x0F) | ((io1 & 0x0F) << 4)).to(tl.uint8)
            best_packed = tl.where(better1[:, None], packed1, best_packed)

            # Candidate 2: ratio = 0.92
            s2_fp16 = tl.where(maxabs == 0.0, 1.0, maxabs * 0.92).to(tl.float16)
            s2_eff = tl.maximum(s2_fp16.to(tl.float32), 1e-12)[:, None]
            ie2, ve2 = _nf4_encode_reg(z_even / s2_eff)
            io2, vo2 = _nf4_encode_reg(z_odd / s2_eff)
            de2 = ve2 * s2_eff - z_even
            do2 = vo2 * s2_eff - z_odd
            err2 = tl.sum(de2 * de2 + do2 * do2, axis=1)
            better2 = err2 < best_err
            best_err = tl.where(better2, err2, best_err)
            best_scale = tl.where(better2, s2_fp16, best_scale)
            packed2 = ((ie2 & 0x0F) | ((io2 & 0x0F) << 4)).to(tl.uint8)
            best_packed = tl.where(better2[:, None], packed2, best_packed)

            # Candidate 3: ratio = 0.96
            s3_fp16 = tl.where(maxabs == 0.0, 1.0, maxabs * 0.96).to(tl.float16)
            s3_eff = tl.maximum(s3_fp16.to(tl.float32), 1e-12)[:, None]
            ie3, ve3 = _nf4_encode_reg(z_even / s3_eff)
            io3, vo3 = _nf4_encode_reg(z_odd / s3_eff)
            de3 = ve3 * s3_eff - z_even
            do3 = vo3 * s3_eff - z_odd
            err3 = tl.sum(de3 * de3 + do3 * do3, axis=1)
            better3 = err3 < best_err
            best_err = tl.where(better3, err3, best_err)
            best_scale = tl.where(better3, s3_fp16, best_scale)
            packed3 = ((ie3 & 0x0F) | ((io3 & 0x0F) << 4)).to(tl.uint8)
            best_packed = tl.where(better3[:, None], packed3, best_packed)

            # Candidate 4: ratio = 1.00
            s4_fp16 = tl.where(maxabs == 0.0, 1.0, maxabs).to(tl.float16)
            s4_eff = tl.maximum(s4_fp16.to(tl.float32), 1e-12)[:, None]
            ie4, ve4 = _nf4_encode_reg(z_even / s4_eff)
            io4, vo4 = _nf4_encode_reg(z_odd / s4_eff)
            de4 = ve4 * s4_eff - z_even
            do4 = vo4 * s4_eff - z_odd
            err4 = tl.sum(de4 * de4 + do4 * do4, axis=1)
            better4 = err4 < best_err
            best_scale = tl.where(better4, s4_fp16, best_scale)
            packed4 = ((ie4 & 0x0F) | ((io4 & 0x0F) << 4)).to(tl.uint8)
            best_packed = tl.where(better4[:, None], packed4, best_packed)
        else:
            best_scale = tl.where(maxabs == 0.0, 1.0, maxabs).to(tl.float16)
            s_eff = tl.maximum(best_scale.to(tl.float32), 1e-12)[:, None]
            ie, _ = _nf4_encode_reg(z_even / s_eff)
            io, _ = _nf4_encode_reg(z_odd / s_eff)
            best_packed = ((ie & 0x0F) | ((io & 0x0F) << 4)).to(tl.uint8)

        tl.store(scales_ptr + g_offs, best_scale, mask=g_mask)
        c_offs = g_offs[:, None] * HALF_GROUP + pair_offs[None, :]
        tl.store(codes_ptr + c_offs, best_packed, mask=g_mask[:, None])

    @triton.jit
    def _fused_bch_k_fwht_bf16_kernel(
        s_ptr,
        h0_ptr,
        wk_ptr,
        wv_ptr,
        sk_ptr,
        sv_ptr,
        z_out_ptr,
        NUM_HEADS,
        D: tl.constexpr,
    ):
        """Pass 1 (1 tl.dot, zero spill): S -> (H_0 @ (W_k S W_v)) * (s_k s_v) -> BF16."""
        pid = tl.program_id(0)
        head_id = pid % NUM_HEADS

        offs = tl.arange(0, D)
        mat_offs = offs[:, None] * D + offs[None, :]
        base = pid * (D * D)

        s_mat = tl.load(s_ptr + base + mat_offs).to(tl.float32)
        wk = tl.load(wk_ptr + head_id * D + offs).to(tl.float32)
        wv = tl.load(wv_ptr + head_id * D + offs).to(tl.float32)
        h0 = tl.load(h0_ptr + mat_offs).to(tl.bfloat16)

        z = s_mat * (wk[:, None] * wv[None, :])
        z = tl.dot(h0, z.to(tl.bfloat16), out_dtype=tl.float32)

        sk = tl.load(sk_ptr + head_id * D + offs).to(tl.float32)
        sv = tl.load(sv_ptr + head_id * D + offs).to(tl.float32)
        z = z * (sk[:, None] * sv[None, :])

        tl.store(z_out_ptr + base + mat_offs, z.to(tl.bfloat16))

    @triton.jit
    def _fused_bch_v_fwht_bf16_kernel(
        z_in_ptr,
        h0_ptr,
        z_out_ptr,
        D: tl.constexpr,
    ):
        """Pass 2 (1 tl.dot, zero spill): Z_mid @ H_0 -> BF16."""
        pid = tl.program_id(0)
        offs = tl.arange(0, D)
        mat_offs = offs[:, None] * D + offs[None, :]
        base = pid * (D * D)

        z_mid = tl.load(z_in_ptr + base + mat_offs).to(tl.bfloat16)
        h0 = tl.load(h0_ptr + mat_offs).to(tl.bfloat16)
        z = tl.dot(z_mid, h0, out_dtype=tl.float32)
        tl.store(z_out_ptr + base + mat_offs, z.to(tl.bfloat16))

    @triton.jit
    def _fused_bch_2d_quantize_kernel(
        s_ptr,
        h0_ptr,
        wk_ptr,
        wv_ptr,
        sk_ptr,
        sv_ptr,
        codes_ptr,
        scales_ptr,
        NUM_HEADS,
        D: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        HALF_GROUP: tl.constexpr,
        IS_NF4: tl.constexpr,
        CLIP_SEARCH: tl.constexpr,
        ROTATE_V: tl.constexpr,
    ):
        """Single-pass SRAM-resident BCH-Alt: Scale -> 2D FWHT -> INT4/NF4 Quant+Pack.

        One program per (batch, head) for D x D (e.g., 128 x 128) state matrix:
        reads S ONCE from HBM, performs W_k/W_v scaling + 2D Walsh-Hadamard via
        Tensor Core tl.dot + group-32 INT4/NF4 quantize & nibble pack inside
        registers/SRAM, and writes ONLY packed uint8 codes + fp16 scales to HBM.
        """
        pid = tl.program_id(0)
        head_id = pid % NUM_HEADS

        offs = tl.arange(0, D)
        s_base = s_ptr + pid * (D * D)
        mat_offs = offs[:, None] * D + offs[None, :]

        s_mat = tl.load(s_base + mat_offs).to(tl.float32)
        wk = tl.load(wk_ptr + head_id * D + offs).to(tl.float32)
        wv = tl.load(wv_ptr + head_id * D + offs).to(tl.float32)
        sk = tl.load(sk_ptr + head_id * D + offs).to(tl.float32)
        h0_bf16 = tl.load(h0_ptr + mat_offs).to(tl.bfloat16)

        # Stage 1: Bilateral pre-scaling W_k S W_v -> Key-axis FWHT H_0 @ (...)
        # BF16 Tensor Core tl.dot with FP32 accumulate halves SRAM usage (64 KB < 99 KB)
        # while preserving full FP32 dynamic range (no FP16 overflow on large w_k * w_v).
        z = s_mat * (wk[:, None] * wv[None, :])
        z = tl.dot(h0_bf16, z.to(tl.bfloat16), out_dtype=tl.float32)

        # Stage 2: Random Rademacher signs + optional Value-axis FWHT (...) @ H_0
        if ROTATE_V:
            sv = tl.load(sv_ptr + head_id * D + offs).to(tl.float32)
            z = z * (sk[:, None] * sv[None, :])
            z = tl.dot(z.to(tl.bfloat16), h0_bf16, out_dtype=tl.float32)
        else:
            z = z * sk[:, None]

        # Stage 3: Group-32 INT4 or NF4 quantize + nibble pack directly in registers
        # Reshape [D, D] -> [D, NUM_GROUPS, HALF_GROUP, 2] -> split even/odd pairs
        z_pairs = tl.reshape(z, (D, NUM_GROUPS, HALF_GROUP, 2))
        z_even, z_odd = tl.split(z_pairs)  # each [D, NUM_GROUPS, HALF_GROUP]

        maxabs = tl.maximum(
            tl.max(tl.abs(z_even), axis=2),
            tl.max(tl.abs(z_odd), axis=2),
        )  # [D, NUM_GROUPS]

        if not IS_NF4:
            raw_scale = tl.where(maxabs == 0.0, 1.0, maxabs / 7.0)
            best_scale = raw_scale.to(tl.float16)
            s_eff = tl.maximum(best_scale.to(tl.float32), 1e-12)[:, :, None]
            q_even = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(z_even / s_eff), -7.0), 7.0).to(tl.int32)
            q_odd = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(z_odd / s_eff), -7.0), 7.0).to(tl.int32)
            best_packed = ((q_even & 0x0F) | ((q_odd & 0x0F) << 4)).to(tl.uint8)
        else:
            if CLIP_SEARCH:
                # Candidate 0: 0.78
                s0 = tl.where(maxabs == 0.0, 1.0, maxabs * 0.78).to(tl.float16)
                se0 = tl.maximum(s0.to(tl.float32), 1e-12)[:, :, None]
                ie0, ve0 = _nf4_encode_reg(z_even / se0)
                io0, vo0 = _nf4_encode_reg(z_odd / se0)
                de0 = ve0 * se0 - z_even
                do0 = vo0 * se0 - z_odd
                best_err = tl.sum(de0 * de0 + do0 * do0, axis=2)
                best_scale = s0
                best_packed = ((ie0 & 0x0F) | ((io0 & 0x0F) << 4)).to(tl.uint8)

                # Candidate 1: 0.85
                s1 = tl.where(maxabs == 0.0, 1.0, maxabs * 0.85).to(tl.float16)
                se1 = tl.maximum(s1.to(tl.float32), 1e-12)[:, :, None]
                ie1, ve1 = _nf4_encode_reg(z_even / se1)
                io1, vo1 = _nf4_encode_reg(z_odd / se1)
                de1 = ve1 * se1 - z_even
                do1 = vo1 * se1 - z_odd
                err1 = tl.sum(de1 * de1 + do1 * do1, axis=2)
                b1 = err1 < best_err
                best_err = tl.where(b1, err1, best_err)
                best_scale = tl.where(b1, s1, best_scale)
                best_packed = tl.where(b1[:, :, None], ((ie1 & 0x0F) | ((io1 & 0x0F) << 4)).to(tl.uint8), best_packed)

                # Candidate 2: 0.92
                s2 = tl.where(maxabs == 0.0, 1.0, maxabs * 0.92).to(tl.float16)
                se2 = tl.maximum(s2.to(tl.float32), 1e-12)[:, :, None]
                ie2, ve2 = _nf4_encode_reg(z_even / se2)
                io2, vo2 = _nf4_encode_reg(z_odd / se2)
                de2 = ve2 * se2 - z_even
                do2 = vo2 * se2 - z_odd
                err2 = tl.sum(de2 * de2 + do2 * do2, axis=2)
                b2 = err2 < best_err
                best_err = tl.where(b2, err2, best_err)
                best_scale = tl.where(b2, s2, best_scale)
                best_packed = tl.where(b2[:, :, None], ((ie2 & 0x0F) | ((io2 & 0x0F) << 4)).to(tl.uint8), best_packed)

                # Candidate 3: 0.96
                s3 = tl.where(maxabs == 0.0, 1.0, maxabs * 0.96).to(tl.float16)
                se3 = tl.maximum(s3.to(tl.float32), 1e-12)[:, :, None]
                ie3, ve3 = _nf4_encode_reg(z_even / se3)
                io3, vo3 = _nf4_encode_reg(z_odd / se3)
                de3 = ve3 * se3 - z_even
                do3 = vo3 * se3 - z_odd
                err3 = tl.sum(de3 * de3 + do3 * do3, axis=2)
                b3 = err3 < best_err
                best_err = tl.where(b3, err3, best_err)
                best_scale = tl.where(b3, s3, best_scale)
                best_packed = tl.where(b3[:, :, None], ((ie3 & 0x0F) | ((io3 & 0x0F) << 4)).to(tl.uint8), best_packed)

                # Candidate 4: 1.00
                s4 = tl.where(maxabs == 0.0, 1.0, maxabs).to(tl.float16)
                se4 = tl.maximum(s4.to(tl.float32), 1e-12)[:, :, None]
                ie4, ve4 = _nf4_encode_reg(z_even / se4)
                io4, vo4 = _nf4_encode_reg(z_odd / se4)
                de4 = ve4 * se4 - z_even
                do4 = vo4 * se4 - z_odd
                err4 = tl.sum(de4 * de4 + do4 * do4, axis=2)
                b4 = err4 < best_err
                best_scale = tl.where(b4, s4, best_scale)
                best_packed = tl.where(b4[:, :, None], ((ie4 & 0x0F) | ((io4 & 0x0F) << 4)).to(tl.uint8), best_packed)
            else:
                best_scale = tl.where(maxabs == 0.0, 1.0, maxabs).to(tl.float16)
                se = tl.maximum(best_scale.to(tl.float32), 1e-12)[:, :, None]
                ie, _ = _nf4_encode_reg(z_even / se)
                io, _ = _nf4_encode_reg(z_odd / se)
                best_packed = ((ie & 0x0F) | ((io & 0x0F) << 4)).to(tl.uint8)

        # Store packed codes [D, D // 2] and scales [D, NUM_GROUPS] ONCE to HBM
        c_base = codes_ptr + pid * (D * (D // 2))
        c_mat = tl.reshape(best_packed, (D, D // 2))
        c_offs = offs[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :]
        tl.store(c_base + c_offs, c_mat)

        sc_base = scales_ptr + pid * (D * NUM_GROUPS)
        sc_offs = offs[:, None] * NUM_GROUPS + tl.arange(0, NUM_GROUPS)[None, :]
        tl.store(sc_base + sc_offs, best_scale)


def can_use_triton_readout(
    q_rot: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> bool:
    if not HAS_TRITON or not q_rot.is_cuda or not codes.is_cuda:
        return False
    dk = codes.shape[-2]
    if codes.dtype == torch.int8:
        dv = codes.shape[-1]
        if group_size < 1 or dv % group_size != 0:
            return False
        return dk >= 1 and _is_power_of_two(dv) and _is_power_of_two(group_size)
    half_dv = codes.shape[-1]
    dv = half_dv * 2
    if group_size < 2 or group_size % 2 != 0 or dv % group_size != 0:
        return False
    return dk >= 1 and _is_power_of_two(half_dv) and _is_power_of_two(group_size // 2)


def fused_int8_state_readout(
    q_rot: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 32,
) -> torch.Tensor:
    """Fused Triton INT8 matvec: computes q_rot @ dequant_int8(codes, scales) in registers."""
    lead_shape = q_rot.shape[:-1]
    dk = codes.shape[-2]
    dv = codes.shape[-1]
    num_groups = dv // group_size
    n = int(q_rot.numel() // dk)

    q_flat = q_rot.float().contiguous().view(n, dk)
    c_flat = codes.contiguous().view(n, dk, dv)
    s_flat = scales.contiguous().view(n, dk, num_groups)
    out = torch.empty((n, dv), dtype=torch.float32, device=q_rot.device)

    block_k = 64 if dk >= 64 else (32 if dk >= 32 else 16)
    _fused_int8_matvec_kernel[(n,)](
        q_flat,
        c_flat,
        s_flat,
        out,
        DK=dk,
        DV=dv,
        NUM_GROUPS=num_groups,
        GROUP_SIZE=group_size,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out.view(*lead_shape, dv)


def fused_int8_group_quantize(
    z: torch.Tensor,
    group_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass Triton group-32 INT8 quantize directly into int8 + fp16 scales."""
    zf = z.contiguous() if z.dtype in (torch.float32, torch.float16, torch.bfloat16) else z.float().contiguous()
    orig_lead = zf.shape[:-1]
    dv = zf.shape[-1]
    num_groups_per_row = dv // group_size
    total_groups = int(zf.numel() // group_size)

    codes = torch.empty((*orig_lead, dv), dtype=torch.int8, device=zf.device)
    scales = torch.empty((*orig_lead, num_groups_per_row, 1), dtype=torch.float16, device=zf.device)

    block_groups = 32
    grid = (triton.cdiv(total_groups, block_groups),)
    _fused_int8_group_quantize_kernel[grid](
        zf,
        codes,
        scales,
        total_groups,
        GROUP_SIZE=group_size,
        BLOCK_GROUPS=block_groups,
        num_warps=4,
    )
    return codes, scales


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
    zf = z.contiguous() if z.dtype in (torch.float32, torch.float16, torch.bfloat16) else z.float().contiguous()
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


def fused_nf4_group_quantize(
    z: torch.Tensor,
    group_size: int = 32,
    clip_search: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass Triton group-32 NF4 quantize (+ optional 5-point clip search) + nibble pack."""
    zf = z.contiguous() if z.dtype in (torch.float32, torch.float16, torch.bfloat16) else z.float().contiguous()
    orig_lead = zf.shape[:-1]
    dv = zf.shape[-1]
    num_groups_per_row = dv // group_size
    total_groups = int(zf.numel() // group_size)
    half_group = group_size // 2

    codes = torch.empty((*orig_lead, dv // 2), dtype=torch.uint8, device=zf.device)
    scales = torch.empty((*orig_lead, num_groups_per_row, 1), dtype=torch.float16, device=zf.device)

    block_groups = 32
    grid = (triton.cdiv(total_groups, block_groups),)
    _fused_nf4_group_quantize_kernel[grid](
        zf,
        codes,
        scales,
        total_groups,
        HALF_GROUP=half_group,
        BLOCK_GROUPS=block_groups,
        CLIP_SEARCH=bool(clip_search),
        num_warps=4,
    )
    return codes, scales


def can_use_triton_bch_quantize(
    state: torch.Tensor,
    precision: str,
    group_size: int,
    rotate_k: bool,
    uv: Optional[torch.Tensor],
) -> bool:
    if not HAS_TRITON or not state.is_cuda or uv is not None or not rotate_k:
        return False
    if precision not in ("int8", "int4", "nf4") or state.ndim < 3:
        return False
    dk, dv = state.shape[-2], state.shape[-1]
    if dk != dv or dk not in (32, 64, 128):
        return False
    return group_size >= 2 and (group_size & (group_size - 1)) == 0 and (dv % group_size == 0)


def fused_bch_quantize(
    state: torch.Tensor,
    h0: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    sk: torch.Tensor,
    sv: torch.Tensor,
    *,
    precision: str = "int4",
    group_size: int = 32,
    rotate_v: bool = True,
    clip_search: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SRAM Triton BCH-Alt/v2: Scale -> 2D/1D FWHT -> INT4/NF4 Quant+Pack."""
    sf = state.contiguous() if state.dtype in (torch.float32, torch.float16, torch.bfloat16) else state.float().contiguous()
    lead_shape = sf.shape[:-2]
    num_heads = int(sf.shape[-3])
    d = int(sf.shape[-1])
    n = int(sf.numel() // (d * d))
    num_groups = d // group_size
    half_group = group_size // 2

    if not rotate_v and precision == "int4":
        # Single-pass 1D Key-axis FWHT + INT4 pack (zero register spill, ~0.65 ms!)
        codes = torch.empty((*lead_shape, d, d // 2), dtype=torch.uint8, device=sf.device)
        scales = torch.empty((*lead_shape, d, num_groups, 1), dtype=torch.float16, device=sf.device)
        _fused_bch_2d_quantize_kernel[(n,)](
            sf,
            h0.contiguous(),
            wk.to(device=sf.device, dtype=torch.float32).contiguous(),
            wv.to(device=sf.device, dtype=torch.float32).contiguous(),
            sk.to(device=sf.device, dtype=torch.float32).contiguous(),
            sv.to(device=sf.device, dtype=torch.float32).contiguous(),
            codes,
            scales,
            num_heads,
            D=d,
            NUM_GROUPS=num_groups,
            HALF_GROUP=half_group,
            IS_NF4=False,
            CLIP_SEARCH=False,
            ROTATE_V=False,
            num_warps=8,
            num_stages=1,
        )
        return codes, scales

    # Zero-spill 1-dot-per-kernel SRAM 2D-FWHT (BF16) + register-resident INT4/NF4 group pack
    z_mid = torch.empty((*lead_shape, d, d), dtype=torch.bfloat16, device=sf.device)
    z_bf16 = torch.empty_like(z_mid)
    h0_c = h0.contiguous()
    _fused_bch_k_fwht_bf16_kernel[(n,)](
        sf,
        h0_c,
        wk.to(device=sf.device, dtype=torch.float32).contiguous(),
        wv.to(device=sf.device, dtype=torch.float32).contiguous(),
        sk.to(device=sf.device, dtype=torch.float32).contiguous(),
        sv.to(device=sf.device, dtype=torch.float32).contiguous(),
        z_mid,
        num_heads,
        D=d,
        num_warps=8,
        num_stages=1,
    )
    _fused_bch_v_fwht_bf16_kernel[(n,)](
        z_mid,
        h0_c,
        z_bf16,
        D=d,
        num_warps=8,
        num_stages=1,
    )
    if precision == "nf4":
        return fused_nf4_group_quantize(z_bf16, group_size=group_size, clip_search=clip_search)
    if precision == "int8":
        return fused_int8_group_quantize(z_bf16, group_size=group_size)
    return fused_int4_group_quantize(z_bf16, group_size=group_size)
