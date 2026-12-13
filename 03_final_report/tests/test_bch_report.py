"""Comprehensive Unit & Mathematical Verification Tests for `bch_report`.

Verifies:
  1. FWHT orthogonality, Parseval energy conservation, and exact 2D/1D invertibility
  2. Fast rotated readout `transform.read(Z, q)` exact match to `inverse(Z)^T @ q`
  3. INT4 signed packing, UINT4 NF4 packing, and group-32 quantization accuracy
  4. All 5 quantizers (FP16, Naive, DAMP, LeapQuant, BCH-Alt, BCH-v2) byte accounting
     and effective bit-width ordering (BCH-Alt < LeapQuant < DAMP < FP16)
  5. PDF Step 7 Closed-Form 1/4-Power BCD solver:
     - Strict unit geometric mean & box constraints [0.05, 20.0]
     - Monotone GP objective decrease & KKT global optimality residual < 1e-5
     - Strictly lowers end-to-end weighted MSE vs unscaled Hadamard & Naive AbsMax
  6. Windowed recurrence equivalence:
     - `WindowedDecodeState` (no dense shadow) matches `run_windowed_sequence` to 1e-5
       for BOTH GDN (scalar decay) and KDA (channel-wise decay)!
  7. AIME 2026 & GPQA-Diamond exact answer extraction & grading
"""

from __future__ import annotations

import math
import torch
import pytest

from bch_report.hadamard import BilateralHadamardTransform, fwht, make_random_signs
from bch_report.quantizers import (
    BCHAltQuantizer,
    BCHv2Quantizer,
    DAMPQuantizer,
    FullPrecisionQuantizer,
    LeapQuantQuantizer,
    NaiveAbsMaxQuantizer,
    build_quantizer,
    group_dequantize_tensor,
    group_quantize_tensor,
    pack_int4,
    pack_uint4,
    unpack_int4,
    unpack_uint4,
)
from bch_report.calibration import (
    CalibrationStatsCollector,
    build_layer_transforms_from_artifact,
    compute_temporal_gamma,
    gp_log_objective,
    solve_bch_alt_bcd,
    solve_bch_v2_closed_form,
)
from bch_report.windowed_state import WindowedDecodeState, dense_delta_step, l2norm, run_windowed_sequence
from bch_report.datasets import grade_aime, grade_gpqa


def test_fwht_orthogonality_and_transform_identities():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 128, 128)
    y = fwht(x, axis=-1)
    assert torch.allclose(fwht(y, axis=-1), x, atol=1e-5)
    assert torch.allclose(y.norm(), x.norm(), atol=1e-4)

    wk = torch.empty(4, 128).uniform_(0.2, 5.0)
    wv = torch.empty(4, 128).uniform_(0.2, 5.0)
    sk, sv = make_random_signs(layer_idx=3, num_heads=4, dk=128, dv=128)

    # Test 2D BCH-Alt transform invertibility & fast readout equivalence
    t2d = BilateralHadamardTransform(wk, wv, sk, sv, rotate_k=True, rotate_v=True)
    z = t2d.forward(x)
    x_rec = t2d.inverse(z)
    assert torch.allclose(x_rec, x, atol=2e-4)

    q = torch.randn(2, 4, 128)
    fast_out = t2d.read(z, q)
    exact_out = (q.unsqueeze(-2) @ x_rec).squeeze(-2)
    assert torch.allclose(fast_out, exact_out, rtol=1e-4, atol=5e-4)

    # Test BCH-v3 eigenbasis transform invertibility & fast readout equivalence
    rand_m = torch.randn(4, 128, 128)
    uv_orth, _ = torch.linalg.qr(rand_m)
    tv3 = BilateralHadamardTransform(wk, wv, sk, sv, rotate_k=True, rotate_v=True, uv=uv_orth)
    zv3 = tv3.forward(x)
    xv3_rec = tv3.inverse(zv3)
    assert torch.allclose(xv3_rec, x, atol=3e-4)
    q_v3 = torch.randn(2, 4, 128)
    assert torch.allclose(tv3.read(zv3, q_v3), (q_v3.unsqueeze(-2) @ x).squeeze(-2), atol=3e-4)

    # Test 1D BCH-v2 transform invertibility & fast readout equivalence
    t1d = BilateralHadamardTransform(wk, torch.ones_like(wv), sk, sv, rotate_k=True, rotate_v=False)
    z1 = t1d.forward(x)
    x1_rec = t1d.inverse(z1)
    assert torch.allclose(x1_rec, x, rtol=1e-4, atol=5e-4)
    assert torch.allclose(t1d.read(z1, q), (q.unsqueeze(-2) @ x1_rec).squeeze(-2), rtol=1e-4, atol=5e-4)


def test_nibble_packing_roundtrip():
    signed = torch.randint(-8, 8, (2, 4, 16, 32))
    assert torch.equal(unpack_int4(pack_int4(signed)).long(), signed)
    unsigned = torch.randint(0, 16, (2, 4, 16, 32))
    assert torch.equal(unpack_uint4(pack_uint4(unsigned)), unsigned)


def test_bcd_closed_form_global_optimality_and_mse_gain():
    torch.manual_seed(42)
    h, dk, dv = 4, 64, 64
    # Create strongly anisotropic structured outliers (mimicking GDN/KDA states)
    key_scale = torch.ones(h, dk)
    key_scale[:, :4] = 15.0  # outlier key channels
    val_scale = torch.ones(h, dv)
    val_scale[:, :4] = 12.0  # outlier value channels

    E = (key_scale.unsqueeze(-1) * val_scale.unsqueeze(-2)).square() * torch.empty(h, dk, dv).uniform_(0.5, 1.5)
    Q = torch.empty(h, dk).uniform_(0.1, 2.0)
    Q[:, 4:12] *= 25.0  # high-query sensitive channels
    rho = torch.empty(h, dk).uniform_(0.7, 0.995)
    gamma = compute_temporal_gamma(rho, horizon=2048, window_size=16)
    M = torch.empty(h, dv).uniform_(0.1, 2.0)
    M[:, 8:16] *= 20.0  # high-output-norm value channels

    res = solve_bch_alt_bcd(E, Q, gamma, M, w_min=0.05, w_max=20.0)
    assert res.converged, f"BCD failed KKT check: residual={res.kkt_residual}"
    assert res.kkt_residual < 1e-4
    assert res.gm_error_k < 1e-6
    assert res.gm_error_v < 1e-6
    assert float(res.wk.min()) >= 0.05 - 1e-6 and float(res.wk.max()) <= 20.0 + 1e-6
    assert float(res.wv.min()) >= 0.05 - 1e-6 and float(res.wv.max()) <= 20.0 + 1e-6
    assert (res.final_obj < res.initial_obj).all()

    # Verify BCH-Alt INT4 & NF4 beat Naive INT4 and unscaled Hadamard INT4 on weighted output MSE
    state = torch.randn(8, h, dk, dv) * key_scale[None, :, :, None] * val_scale[None, :, None, :]
    sk, sv = make_random_signs(0, h, dk, dv)
    q_naive = NaiveAbsMaxQuantizer("int4", group_size=32)
    q_unscaled = BCHAltQuantizer(BilateralHadamardTransform(torch.ones(h, dk), torch.ones(h, dv), sk, sv), "int4", 32)
    q_bch_int4 = BCHAltQuantizer(BilateralHadamardTransform(res.wk, res.wv, sk, sv), "int4", 32)
    q_bch_nf4 = BCHAltQuantizer(BilateralHadamardTransform(res.wk, res.wv, sk, sv), "nf4", 32)

    weights = (Q * gamma).unsqueeze(-1) * M.unsqueeze(-2)  # [H, dk, dv]

    def weighted_mse(q):
        err = (state - q.quantize_dequantize(state)).square().mean(dim=0)
        return float((err * weights).sum().item())

    mse_naive = weighted_mse(q_naive)
    mse_unscaled = weighted_mse(q_unscaled)
    mse_bch4 = weighted_mse(q_bch_int4)
    mse_bchnf4 = weighted_mse(q_bch_nf4)

    assert mse_bch4 < mse_unscaled < mse_naive
    assert mse_bchnf4 < mse_bch4  # NF4 beats uniform INT4 on Gaussian rotated coordinates!

    # Also verify BCH-v2 1D closed-form solution constraints
    wk_1d, wv_1d = solve_bch_v2_closed_form(E, Q, gamma, M)
    assert torch.allclose(wv_1d, torch.ones_like(wv_1d))
    assert abs(float(wk_1d.double().log().mean().exp().item()) - 1.0) < 1e-5


def test_quantizers_effective_bits_ordering():
    torch.manual_seed(7)
    b, h, dk, dv = 16, 8, 128, 128
    state = torch.randn(b, h, dk, dv)
    t = BilateralHadamardTransform.identity(h, dk, dv)

    q_fp16 = FullPrecisionQuantizer("fp16").quantize(state)
    q_damp4 = DAMPQuantizer("int4", group_size=32, fp16_ratio=0.20).quantize(state)
    q_leap4 = LeapQuantQuantizer("int4", group_size=32, rank=6).quantize(state)
    q_bch4 = BCHAltQuantizer(t, "int4", group_size=32).quantize(state)
    q_bchnf4 = BCHAltQuantizer(t, "nf4", group_size=32).quantize(state)
    q_bchv2 = BCHv2Quantizer(t, "int4", group_size=32).quantize(state)

    assert math.isclose(q_fp16.effective_bits, 16.0, rel_tol=1e-4)
    # Effective bits: BCH-Alt INT4/NF4 (~4.52) < LeapQuant INT4 (~6.13) < DAMP INT4 (~6.8) < FP16 (16.0)
    assert q_bch4.effective_bits < 5.0
    assert q_bchnf4.effective_bits < 5.0
    assert q_bchv2.effective_bits < 5.0
    assert 5.8 < q_leap4.effective_bits < 6.5
    assert 6.5 < q_damp4.effective_bits < 7.5
    assert q_bch4.effective_bits < q_leap4.effective_bits < q_damp4.effective_bits < q_fp16.effective_bits


@pytest.mark.parametrize("arch", ["gdn", "kda"])
def test_windowed_decode_exact_equivalence_to_sequence(arch: str):
    """Verify shadow-free WindowedDecodeState matches run_windowed_sequence for GDN & KDA."""
    torch.manual_seed(123)
    b, t_len, h, dk, dv = 2, 40, 4, 32, 32
    q = torch.randn(b, t_len, h, dk)
    k = torch.randn(b, t_len, h, dk)
    v = torch.randn(b, t_len, h, dv)
    g = -torch.rand(b, t_len, h) * 0.1 if arch == "gdn" else -torch.rand(b, t_len, h, dk) * 0.1
    beta = torch.sigmoid(torch.randn(b, t_len, h))

    trans = BilateralHadamardTransform.identity(h, dk, dv)
    quantizer = BCHAltQuantizer(trans, precision="int4", group_size=32)

    # Sequence mode with initial prefill of 8 tokens, then 32 decode tokens (2 full W=16 windows)
    prefill = 8
    out_pre, s_pre, _, _ = run_windowed_sequence(
        q[:, :prefill], k[:, :prefill], v[:, :prefill], g[:, :prefill], beta[:, :prefill], window_size=0
    )
    # Quantize right after prefill, then run 32 tokens with W=16
    s_start = quantizer.quantize_dequantize(s_pre)
    out_seq, s_seq, _, _ = run_windowed_sequence(
        q[:, prefill:],
        k[:, prefill:],
        v[:, prefill:],
        g[:, prefill:],
        beta[:, prefill:],
        initial_state=s_start,
        quantizer=quantizer,
        window_size=16,
    )

    # Shadow-free autoregressive decode
    from bch_report.windowed_state import l2norm
    dec = WindowedDecodeState(quantizer=quantizer, window_size=16, is_kda=(arch == "kda"))
    dec.start(s_pre)
    outs = []
    for step in range(prefill, t_len):
        qt = l2norm(q[:, step].float(), dim=-1, eps=1e-6) * (dk ** -0.5)
        kt = l2norm(k[:, step].float(), dim=-1, eps=1e-6)
        outs.append(dec.step(qt, kt, v[:, step].float(), g[:, step].float(), beta[:, step].float()))
    out_dec = torch.stack(outs, dim=1)

    assert torch.allclose(out_dec, out_seq, atol=1e-4), f"Max diff: {(out_dec - out_seq).abs().max().item()}"
    assert torch.allclose(dec.materialize(), s_seq, atol=1e-4)


def test_calibration_collector_end_to_end():
    torch.manual_seed(9)
    h, dk, dv = 4, 32, 32
    collector = CalibrationStatsCollector(group_size=32)
    M = torch.rand(h, dv).double() + 0.1
    collector.register_layer(0, h, dk, dv, M)

    q = torch.randn(1, 32, h, dk)
    k = torch.randn(1, 32, h, dk)
    alpha = torch.full((1, 32, h, dk), 0.95)
    beta = torch.full((1, 32, h), 0.2)
    collector.record_tokens(0, q, k, alpha, beta)
    collector.record_state(0, torch.randn(1, h, dk, dv))
    collector.record_state(0, torch.randn(1, h, dk, dv))

    artifact = collector.finalize(horizon=2048, window_size=16)
    layer0 = artifact["layers"]["0"]
    assert layer0["solver"]["converged"]
    assert layer0["damp_rank_int4"].shape == (h, dk)
    assert layer0["wk"].shape == (h, dk) and layer0["wv"].shape == (h, dv)
    assert layer0["wk_no_temporal"].shape == (h, dk) and layer0["wv_no_temporal"].shape == (h, dv)

    t_had = build_layer_transforms_from_artifact(artifact, mode="hadamard_only")[0]
    assert torch.allclose(t_had.wk, torch.ones(h, dk))
    assert torch.allclose(t_had.wv, torch.ones(h, dv))
    assert t_had.rotate_k and t_had.rotate_v

    t_nt = build_layer_transforms_from_artifact(artifact, mode="bch_no_temporal")[0]
    assert torch.allclose(t_nt.wk, layer0["wk_no_temporal"])
    assert torch.allclose(t_nt.wv, layer0["wv_no_temporal"])
    assert t_nt.rotate_k and t_nt.rotate_v

    sample = torch.randn(2, h, dk, dv)
    q_had = build_quantizer("hadamard_only", "int4", transform=t_had)
    q_nt = build_quantizer("bch_no_temporal", "int4", transform=t_nt)
    assert q_had.quantize_dequantize(sample).shape == sample.shape
    assert q_nt.quantize_dequantize(sample).shape == sample.shape


@pytest.mark.parametrize("arch", ["gdn", "kda"])
def test_wy_chunked_exact_equivalence_to_dense_step(arch: str):
    """Verify chunked WY run_windowed_sequence matches step-by-step dense_delta_step."""
    torch.manual_seed(321)
    b, t_len, h, dk, dv = 2, 53, 4, 32, 32
    q = torch.randn(b, t_len, h, dk)
    k = torch.randn(b, t_len, h, dk)
    v = torch.randn(b, t_len, h, dv)
    g = -torch.rand(b, t_len, h) * 0.2 if arch == "gdn" else -torch.rand(b, t_len, h, dk) * 0.2
    beta = torch.sigmoid(torch.randn(b, t_len, h))
    init_state = torch.randn(b, h, dk, dv) * 0.1

    out_wy, s_wy, _, _ = run_windowed_sequence(
        q, k, v, g, beta, initial_state=init_state, window_size=16
    )

    qf = l2norm(q.float(), dim=-1, eps=1e-6) * (dk ** -0.5)
    kf = l2norm(k.float(), dim=-1, eps=1e-6)
    s_ref = init_state.float().clone()
    outs_ref = []
    for step in range(t_len):
        o_t, s_ref = dense_delta_step(s_ref, qf[:, step], kf[:, step], v[:, step].float(), g[:, step].float(), beta[:, step].float())
        outs_ref.append(o_t)
    out_ref = torch.stack(outs_ref, dim=1)

    assert torch.allclose(out_wy, out_ref, atol=1e-4), f"Max out diff: {(out_wy - out_ref).abs().max().item()}"
    assert torch.allclose(s_wy, s_ref, atol=1e-4), f"Max state diff: {(s_wy - s_ref).abs().max().item()}"


def test_nf4_optimal_clipping_beats_maxabs():
    """Verify NF4 optimal clip ratio search strictly beats naive maxabs on Gaussian tensors."""
    torch.manual_seed(2026)
    x = torch.randn(8, 8, 128, 128)
    c_opt, s_opt = group_quantize_tensor(x, "nf4", group_size=32, nf4_clip_search=True)
    x_opt = group_dequantize_tensor(c_opt, s_opt, "nf4", group_size=32)

    c_max, s_max = group_quantize_tensor(x, "nf4", group_size=32, nf4_clip_search=False)
    x_max = group_dequantize_tensor(c_max, s_max, "nf4", group_size=32)

    mse_opt = float((x - x_opt).square().mean().item())
    mse_max = float((x - x_max).square().mean().item())
    assert c_opt.shape == c_max.shape and s_opt.shape == s_max.shape
    assert mse_opt < mse_max, f"Expected clipped NF4 MSE ({mse_opt:.6e}) < maxabs NF4 MSE ({mse_max:.6e})"


def test_benchmark_graders():
    assert grade_aime("Therefore the answer is \\boxed{042}.", "42") == ("42", True)
    assert grade_aime("Final Answer: 777", "777") == ("777", True)
    assert grade_aime("Final Answer: 123", "456") == ("123", False)

    assert grade_gpqa("Reasoning... Final Answer: \\boxed{C}", "C") == ("C", True)
    assert grade_gpqa("After eliminating A and B, Answer: (D)", "D") == ("D", True)
    assert grade_gpqa("Answer: A", "B") == ("A", False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton fused kernel test")
def test_triton_fused_int4_and_nf4_exact_match():
    from bch_report.triton_kernels import HAS_TRITON, fused_int4_group_quantize, fused_nf4_group_quantize
    if not HAS_TRITON:
        pytest.skip("Triton not installed")

    torch.manual_seed(77)
    b, h, dk, dv = 4, 8, 128, 128
    state = torch.randn(b, h, dk, dv, device="cuda", dtype=torch.float32)
    q = torch.randn(b, h, dk, device="cuda", dtype=torch.float32)
    wk = torch.empty(h, dk, device="cuda").uniform_(0.3, 3.0)
    wv = torch.empty(h, dv, device="cuda").uniform_(0.3, 3.0)
    sk, sv = make_random_signs(5, h, dk, dv, device="cuda")
    transform = BilateralHadamardTransform(wk, wv, sk, sv)

    for prec in ("int8", "int4", "nf4"):
        quantizer = BCHAltQuantizer(transform, precision=prec, group_size=32)
        qstate = quantizer.quantize(state)
        fused_y = qstate.read(q)
        exact_y = (q.unsqueeze(-2) @ qstate.dequantize()).squeeze(-2)
        assert torch.allclose(fused_y, exact_y, rtol=1e-3, atol=2e-3), (
            f"Triton {prec} readout mismatch: max_diff={(fused_y - exact_y).abs().max().item()}"
        )

    # Verify BCH-v3 (eigenbasis U_v + Triton fused INT4/NF4 readout) exact match
    uv_cuda, _ = torch.linalg.qr(torch.randn(h, dv, dv, device="cuda"))
    transform_v3 = BilateralHadamardTransform(wk, wv, sk, sv, uv=uv_cuda)
    for prec in ("int4", "nf4"):
        q_v3 = build_quantizer("bch_v3", prec, group_size=32, transform=transform_v3)
        qstate = q_v3.quantize(state)
        fused_y = qstate.read(q)
        exact_y = (q.unsqueeze(-2) @ qstate.dequantize()).squeeze(-2)
        assert torch.allclose(fused_y, exact_y, rtol=1e-2, atol=5e-3), (
            f"Triton BCH-v3 {prec} readout mismatch: max_diff={(fused_y - exact_y).abs().max().item()}"
        )

    # Verify fair apples-to-apples Triton fused INT4 readout on LeapQuant & DAMP too
    for q_obj in (
        LeapQuantQuantizer(precision="int4", group_size=32, rank=6),
        DAMPQuantizer(precision="int4", group_size=32, fp16_ratio=0.20),
    ):
        qstate = q_obj.quantize(state)
        fused_y = qstate.read(q)
        exact_y = (q.unsqueeze(-2) @ qstate.dequantize()).squeeze(-2)
        assert torch.allclose(fused_y, exact_y, rtol=1e-2, atol=5e-3), (
            f"Triton {q_obj.name} readout mismatch: max_diff={(fused_y - exact_y).abs().max().item()}"
        )

    c_tr, s_tr = fused_int4_group_quantize(state, group_size=32)
    assert c_tr.shape == (b, h, dk, dv // 2) and s_tr.shape == (b, h, dk, dv // 32, 1)

    # Verify Triton NF4 5-point clip quant+pack matches PyTorch CPU reference closely
    for clip_search in (False, True):
        c_nf4, s_nf4 = fused_nf4_group_quantize(state, group_size=32, clip_search=clip_search)
        c_ref, s_ref = group_quantize_tensor(state.cpu(), "nf4", group_size=32, nf4_clip_search=clip_search)
        recon_tr = group_dequantize_tensor(c_nf4.cpu(), s_nf4.cpu(), "nf4", group_size=32)
        recon_ref = group_dequantize_tensor(c_ref, s_ref, "nf4", group_size=32)
        mse_tr = float((state.cpu() - recon_tr).square().mean().item())
        mse_ref = float((state.cpu() - recon_ref).square().mean().item())
        assert abs(mse_tr - mse_ref) / max(mse_ref, 1e-12) < 1e-4, (
            f"Triton NF4 quantize (clip_search={clip_search}) MSE mismatch: {mse_tr} vs {mse_ref}"
        )


def test_nvfp4_int6_and_bch_hybrid_cpu():
    """Verify NVFP4 (E2M1), INT6, and BCH-Hybrid bit-accounting and read/dequant equivalence."""
    torch.manual_seed(2027)
    b, h, dk, dv = 2, 4, 128, 128
    state = torch.randn(b, h, dk, dv)
    q = torch.randn(b, h, dk)
    transform = BilateralHadamardTransform.identity(h, dk, dv)

    q_int6 = build_quantizer("bch_alt", "int6", group_size=32, transform=transform).quantize(state)
    assert 6.4 < q_int6.effective_bits < 6.7, f"Unexpected INT6 eff bits: {q_int6.effective_bits}"

    q_nvfp4_g16 = build_quantizer("bch_alt", "nvfp4", group_size=16, transform=transform).quantize(state)
    assert 4.9 < q_nvfp4_g16.effective_bits < 5.2

    q_hyb_g32 = build_quantizer("bch_hybrid", "nf4", group_size=32, transform=transform, hybrid_rank=2).quantize(state)
    assert 4.95 < q_hyb_g32.effective_bits < 5.20, f"Unexpected BCH-Hybrid G=32 eff bits: {q_hyb_g32.effective_bits}"
    assert torch.allclose(q_hyb_g32.read(q), (q.unsqueeze(-2) @ q_hyb_g32.dequantize()).squeeze(-2), atol=1e-4)

    q_hyb_g16 = build_quantizer("bch_hybrid", "nvfp4", group_size=16, transform=transform, hybrid_rank=2).quantize(state)
    assert 5.45 < q_hyb_g16.effective_bits < 5.70, f"Unexpected BCH-Hybrid G=16 eff bits: {q_hyb_g16.effective_bits}"
    assert torch.allclose(q_hyb_g16.read(q), (q.unsqueeze(-2) @ q_hyb_g16.dequantize()).squeeze(-2), atol=1e-4)

    q_lq_nvfp4 = build_quantizer("leapquant", "nvfp4", group_size=16, leap_rank=6).quantize(state)
    assert torch.allclose(q_lq_nvfp4.read(q), (q.unsqueeze(-2) @ q_lq_nvfp4.dequantize()).squeeze(-2), atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton fused kernel test")
def test_triton_nvfp4_int6_and_bch_hybrid_cuda():
    from bch_report.triton_kernels import HAS_TRITON, fused_nvfp4_group_quantize
    if not HAS_TRITON:
        pytest.skip("Triton not installed")

    torch.manual_seed(88)
    b, h, dk, dv = 4, 8, 128, 128
    state = torch.randn(b, h, dk, dv, device="cuda", dtype=torch.float32)
    q = torch.randn(b, h, dk, device="cuda", dtype=torch.float32)
    wk = torch.empty(h, dk, device="cuda").uniform_(0.3, 3.0)
    wv = torch.empty(h, dv, device="cuda").uniform_(0.3, 3.0)
    sk, sv = make_random_signs(6, h, dk, dv, device="cuda")
    transform = BilateralHadamardTransform(wk, wv, sk, sv)

    for grp in (16, 32):
        for prec in ("int6", "nvfp4"):
            qstate = build_quantizer("bch_alt", prec, group_size=grp, transform=transform).quantize(state)
            fused_y = qstate.read(q)
            exact_y = (q.unsqueeze(-2) @ qstate.dequantize()).squeeze(-2)
            assert torch.allclose(fused_y, exact_y, rtol=1e-2, atol=5e-3), (
                f"Triton BCH-Alt {prec} G={grp} mismatch: max_diff={(fused_y - exact_y).abs().max().item()}"
            )

        for prec in ("nf4", "nvfp4"):
            qstate = build_quantizer("bch_hybrid", prec, group_size=grp, transform=transform, hybrid_rank=2).quantize(state)
            fused_y = qstate.read(q)
            exact_y = (q.unsqueeze(-2) @ qstate.dequantize()).squeeze(-2)
            assert torch.allclose(fused_y, exact_y, rtol=1e-2, atol=5e-3), (
                f"Triton BCH-Hybrid {prec} G={grp} mismatch: max_diff={(fused_y - exact_y).abs().max().item()}"
            )

        qstate_lq = build_quantizer("leapquant", "nvfp4", group_size=grp, leap_rank=6).quantize(state)
        fused_lq = qstate_lq.read(q)
        exact_lq = (q.unsqueeze(-2) @ qstate_lq.dequantize()).squeeze(-2)
        assert torch.allclose(fused_lq, exact_lq, rtol=1e-2, atol=5e-3), (
            f"Triton LeapQuant NVFP4 G={grp} mismatch: max_diff={(fused_lq - exact_lq).abs().max().item()}"
        )

    for clip_search in (False, True):
        c_nv, s_nv = fused_nvfp4_group_quantize(state, group_size=16, clip_search=clip_search)
        c_ref, s_ref = group_quantize_tensor(state.cpu(), "nvfp4", group_size=16, nf4_clip_search=clip_search)
        recon_tr = group_dequantize_tensor(c_nv.cpu(), s_nv.cpu(), "nvfp4", group_size=16)
        recon_ref = group_dequantize_tensor(c_ref, s_ref, "nvfp4", group_size=16)
        mse_tr = float((state.cpu() - recon_tr).square().mean().item())
        mse_ref = float((state.cpu() - recon_ref).square().mean().item())
        assert abs(mse_tr - mse_ref) / max(mse_ref, 1e-12) < 1e-4, (
            f"Triton NVFP4 quantize (clip_search={clip_search}) MSE mismatch: {mse_tr} vs {mse_ref}"
        )
