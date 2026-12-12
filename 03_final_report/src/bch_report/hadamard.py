"""Fast Walsh-Hadamard Transform (FWHT) and Bilateral Scaled Rotation Operators.

Implements the exact four-stage BCH-Alt operator from:
    S_q = W_k^{-1} H_k^T Q_b(H_k W_k S W_v H_v) H_v^T W_v^{-1}

where H_k = D_k H_0 and H_v = D_v H_0 are randomized orthogonal Walsh-Hadamard
matrices satisfying H_k^T H_k = I and H_v^T H_v = I, computed in O(d log d) time
without allocating dense d x d rotation matrices.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached orthonormal Sylvester Walsh-Hadamard matrix H_0 (n x n).

    For typical head dims (n <= 512, e.g., 128x128 = 64 KB), a single shared H_0
    matrix executed via cuBLAS GEMM is mathematically identical to the O(n log n)
    butterfly while avoiding 7+ Python-loop HBM round-trips on GPU.
    """
    key = (n, str(device), dtype)
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        h = torch.ones((1, 1), dtype=torch.float32, device="cpu")
        while h.shape[0] < n:
            h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
        mat = (h * (n ** -0.5)).to(device=device, dtype=dtype).contiguous()
        _HADAMARD_CACHE[key] = mat
    return mat


def fwht(x: torch.Tensor, axis: int = -1) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard Transform along `axis`.

    Computes H_0 @ x (or x @ H_0 since H_0 = H_0^T) with orthonormal scaling
    1 / sqrt(d). Uses cached shared H_0 GEMM for d <= 512 (single GPU kernel)
    and O(d log d) butterfly for larger d.
    """
    n = x.shape[axis]
    if not _is_power_of_two(n):
        raise ValueError(f"FWHT dimension must be a power of two, got {n}")
    if n == 1:
        return x.clone()
    if n <= 512:
        h = _get_hadamard_matrix(n, x.device, x.dtype)
        if axis == -1 or axis == x.ndim - 1:
            return x @ h
        if axis == -2 or axis == x.ndim - 2:
            return h @ x
        return (x.movedim(axis, -1) @ h).movedim(-1, axis)
    z = x.movedim(axis, -1).contiguous()
    width = 1
    while width < n:
        t = z.reshape(*z.shape[:-1], -1, 2, width)
        a, b = t.unbind(dim=-2)
        z = torch.stack((a + b, a - b), dim=-2).reshape_as(z)
        width *= 2
    return (z * (n ** -0.5)).movedim(-1, axis)


def make_random_signs(
    layer_idx: int,
    num_heads: int,
    dk: int,
    dv: int,
    seed: int = 5540,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic Rademacher sign vectors (s_k, s_v) in {-1, +1}.

    Uses an isolated CPU generator keyed by (seed, layer_idx) so model/sampling
    RNG state is never perturbed and layer discovery order does not matter.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1_000_003 * int(layer_idx))
    sk = (torch.randint(0, 2, (num_heads, dk), generator=gen) * 2 - 1).to(dtype=dtype)
    sv = (torch.randint(0, 2, (num_heads, dv), generator=gen) * 2 - 1).to(dtype=dtype)
    if device is not None:
        sk = sk.to(device=device)
        sv = sv.to(device=device)
    return sk, sv


class BilateralHadamardTransform:
    """Four-stage bilateral channel-scaled Walsh-Hadamard transform.

    Definitions:
        H_k = diag(s_k) H_0,   H_k^T = H_0 diag(s_k)
        H_v = diag(s_v) H_0,   H_v^T = H_0 diag(s_v)

    Forward (pre-quantization):
        Z = H_k (W_k S W_v) H_v
          = diag(s_k) H_0 (W_k S W_v) diag(s_v) H_0

    Inverse (post-dequantization):
        S_q = W_k^{-1} H_k^T Z_q H_v^T W_v^{-1}
            = W_k^{-1} H_0 diag(s_k) Z_q H_0 diag(s_v) W_v^{-1}

    Fast Rotated Readout (for query q without materializing full S_q):
        y = S_q^T q = W_v^{-1} H_v Z_q^T H_k W_k^{-1} q

    Also supports 1D single-axis rotation (`rotate_v=False`, BCH-v2) where
    H_v = I and W_v = I, or pure scaling (`rotate_k=False, rotate_v=False`).
    """

    def __init__(
        self,
        wk: torch.Tensor,
        wv: torch.Tensor,
        sk: torch.Tensor,
        sv: torch.Tensor,
        rotate_k: bool = True,
        rotate_v: bool = True,
        uv: torch.Tensor | None = None,
    ) -> None:
        self.wk = wk.float().contiguous()
        self.wv = wv.float().contiguous()
        self.sk = sk.float().contiguous()
        self.sv = sv.float().contiguous()
        if self.wk.shape != self.sk.shape or self.wv.shape != self.sv.shape:
            raise ValueError("Scaling and sign shapes must match: (H, dk) and (H, dv)")
        if (self.wk <= 0).any() or (self.wv <= 0).any():
            raise ValueError("Channel scaling vectors wk, wv must be strictly positive")
        if not (torch.isfinite(self.wk).all() and torch.isfinite(self.wv).all()):
            raise ValueError("Channel scaling vectors must be finite")
        self.ik = self.wk.reciprocal().contiguous()
        self.iv = self.wv.reciprocal().contiguous()
        self.rotate_k = bool(rotate_k)
        self.rotate_v = bool(rotate_v)
        # Optional orthonormal Value eigenbasis U_v [H, dv, dv] (BCH-v3: aligns with W_O^T W_O)
        self.uv = uv.float().contiguous() if uv is not None else None
        self._rv_fwd: torch.Tensor | None = None
        self._rv_inv: torch.Tensor | None = None
        # Precomputed fused 2D elementwise tensors to minimize full-state HBM passes
        # in both forward() and inverse() while preserving exact transform order.
        self._pre_scale_2d = (self.wk.unsqueeze(-1) * self.wv.unsqueeze(-2)).contiguous()
        self._post_scale_2d = self._pre_scale_2d.reciprocal().contiguous()
        mid_k = self.sk if self.rotate_k else torch.ones_like(self.sk)
        mid_v = self.sv if self.rotate_v else torch.ones_like(self.sv)
        self._mid_sign_2d = (mid_k.unsqueeze(-1) * mid_v.unsqueeze(-2)).contiguous()

    def _ensure_v3_mats(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute fused Value-side orthogonal transform matrices for BCH-v3.

        R_v_fwd = U_v @ diag(w_v * s_v) @ H_0   (if rotate_v else U_v @ diag(w_v))
        R_v_inv = H_0 @ diag(s_v / w_v) @ U_v^T (if rotate_v else diag(1 / w_v) @ U_v^T)
        Satisfies R_v_fwd @ R_v_inv = I exactly.
        """
        assert self.uv is not None
        if self._rv_fwd is None or self._rv_fwd.device != device:
            uv = self.uv.to(device=device, dtype=torch.float32)
            wv = self.wv.to(device=device, dtype=torch.float32)
            iv = self.iv.to(device=device, dtype=torch.float32)
            if self.rotate_v:
                sv = self.sv.to(device=device, dtype=torch.float32)
                h0 = _get_hadamard_matrix(wv.shape[-1], device, torch.float32)
                self._rv_fwd = ((uv * (wv * sv).unsqueeze(-2)) @ h0).contiguous()
                self._rv_inv = ((h0.unsqueeze(0) * (sv * iv).unsqueeze(-2)) @ uv.transpose(-1, -2)).contiguous()
            else:
                self._rv_fwd = (uv * wv.unsqueeze(-2)).contiguous()
                self._rv_inv = (iv.unsqueeze(-1) * uv.transpose(-1, -2)).contiguous()
        return self._rv_fwd, self._rv_inv

    @classmethod
    def identity(
        cls,
        num_heads: int,
        dk: int,
        dv: int,
        layer_idx: int = 0,
        rotate_k: bool = True,
        rotate_v: bool = True,
        device: torch.device | str | None = None,
    ) -> "BilateralHadamardTransform":
        wk = torch.ones((num_heads, dk), dtype=torch.float32, device=device)
        wv = torch.ones((num_heads, dv), dtype=torch.float32, device=device)
        sk, sv = make_random_signs(layer_idx, num_heads, dk, dv, device=device)
        return cls(wk, wv, sk, sv, rotate_k=rotate_k, rotate_v=rotate_v)

    def to(self, device: torch.device | str) -> "BilateralHadamardTransform":
        return BilateralHadamardTransform(
            self.wk.to(device),
            self.wv.to(device),
            self.sk.to(device),
            self.sv.to(device),
            rotate_k=self.rotate_k,
            rotate_v=self.rotate_v,
            uv=self.uv.to(device) if self.uv is not None else None,
        )

    def _align_k(self, ref: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        # vec: [H, dk] -> broadcast to [..., H, dk, 1]
        return vec.to(device=ref.device, dtype=ref.dtype).unsqueeze(-1)

    def _align_v(self, ref: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        # vec: [H, dv] -> broadcast to [..., H, 1, dv]
        return vec.to(device=ref.device, dtype=ref.dtype).unsqueeze(-2)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """Apply H_k W_k (S U_v) W_v H_v to state tensor S of shape [..., H, dk, dv]."""
        sf = s.float()
        if self.uv is not None:
            rv_fwd, _ = self._ensure_v3_mats(sf.device)
            z = sf * self._align_k(sf, self.wk)
            if self.rotate_k:
                z = fwht(z, axis=-2) * self._align_k(z, self.sk)
            return z @ rv_fwd
        if self._pre_scale_2d.device != sf.device:
            self._pre_scale_2d = self._pre_scale_2d.to(device=sf.device)
            self._mid_sign_2d = self._mid_sign_2d.to(device=sf.device)
            self._post_scale_2d = self._post_scale_2d.to(device=sf.device)
        z = sf * self._pre_scale_2d
        if self.rotate_k:
            z = fwht(z, axis=-2)
        if self.rotate_k or self.rotate_v:
            z = z * self._mid_sign_2d
        if self.rotate_v:
            z = fwht(z, axis=-1)
        return z

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """Apply W_k^{-1} H_k^T Z H_v^T W_v^{-1} U_v^T to rotated tensor Z of shape [..., H, dk, dv]."""
        out = z.float()
        if self.uv is not None:
            _, rv_inv = self._ensure_v3_mats(out.device)
            out = out @ rv_inv
            if self.rotate_k:
                out = fwht(out * self._align_k(out, self.sk), axis=-2)
            return out * self._align_k(out, self.ik)
        if self._post_scale_2d.device != out.device:
            self._pre_scale_2d = self._pre_scale_2d.to(device=out.device)
            self._mid_sign_2d = self._mid_sign_2d.to(device=out.device)
            self._post_scale_2d = self._post_scale_2d.to(device=out.device)
        if self.rotate_v:
            out = fwht(out, axis=-1)
        if self.rotate_k or self.rotate_v:
            out = out * self._mid_sign_2d
        if self.rotate_k:
            out = fwht(out, axis=-2)
        return out * self._post_scale_2d

    def read(self, z: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Compute y = S_q^T q directly from rotated state Z without full inverse.

        Args:
            z: Rotated state [..., H, dk, dv]
            q: Query vector [..., H, dk]
        Returns:
            Readout vector [..., H, dv] matching (inverse(z)^T @ q).
        """
        qf = q.float() * self.ik.to(device=q.device, dtype=torch.float32)
        if self.rotate_k:
            qf = fwht(qf, axis=-1) * self.sk.to(device=q.device, dtype=torch.float32)
        out = (qf.unsqueeze(-2) @ z.float()).squeeze(-2)
        if self.uv is not None:
            _, rv_inv = self._ensure_v3_mats(out.device)
            return (out.unsqueeze(-2) @ rv_inv).squeeze(-2)
        if self.rotate_v:
            out = fwht(out, axis=-1) * self.sv.to(device=q.device, dtype=torch.float32)
        return out * self.iv.to(device=q.device, dtype=torch.float32)

    def metadata_bytes(self, storage_dtype: torch.dtype = torch.float16) -> int:
        """Bytes for per-layer/per-head transform vectors (shared across batch)."""
        elem_bytes = torch.tensor([], dtype=storage_dtype).element_size()
        # wk (H, dk) + wv (H, dv) stored in fp16; signs sk, sv are 1-bit each (or generated on the fly)
        scale_bytes = (self.wk.numel() + (self.wv.numel() if self.rotate_v else 0)) * elem_bytes
        sign_bytes = math.ceil((self.sk.numel() + (self.sv.numel() if self.rotate_v else 0)) / 8)
        return int(scale_bytes + sign_bytes)
