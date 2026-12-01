"""Batched LeapQuant numerical compression (not a packed inference kernel).

The project reference fits its low-rank compensators with full FP32 SVD. This
variant approximates the dominant subspace with two deterministic block power
iterations, keeps FP32 compensators, then uses the reference's row smoothing
and symmetric per-value-channel residual quantization. All logical bit widths
use int8 storage, so only logical_bytes assumes tightly packed residual codes.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch

# Identifies this exact callable; the full-SVD reference has a different identity.
FORMAT = "symmetric-row-smoothed-power2-fixed-probe-fp32-v1"


@dataclass(frozen=True)
class CompressedState:
    codes: torch.Tensor
    scale: torch.Tensor
    smoothing: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    bits: int

    def restore(self):
        return self.codes.float().mul_(self.scale).mul_(self.smoothing).add_(self.left @ self.right)

    @property
    def actual_bytes(self):
        return sum(x.numel() * x.element_size() for x in
                   (self.codes, self.scale, self.smoothing, self.left, self.right))

    @property
    def logical_bytes(self):
        return self.actual_bytes - self.codes.numel() + (self.codes.numel() * self.bits + 7) // 8


@lru_cache(maxsize=16)
def _probe(width, rank, device):
    # A private CPU generator keeps this start basis independent of sampling
    # and makes batching use the same probe directions as a single stream.
    generator = torch.Generator(device="cpu").manual_seed(0x4C5154)
    return torch.randn(width, rank, generator=generator, device="cpu", dtype=torch.float32).to(device)


def _normalized(x):
    norm = torch.linalg.vector_norm(x, dim=-2, keepdim=True)
    return x / norm.clamp_min_(1.0e-20)


def _fit_compensators(state, rank):
    if rank == 0:
        return state.new_empty((*state.shape[:-1], 0)), state.new_empty((*state.shape[:-2], 0, state.shape[-1]))
    transposed = state.transpose(-1, -2)
    projected = _normalized(state @ _probe(state.shape[-1], rank, state.device))
    for _ in range(2):
        projected = _normalized(state @ _normalized(transposed @ projected))

    # Thin modified Gram-Schmidt with a second projection for stability when
    # some directions are nearly collinear or the state is rank deficient.
    basis = torch.empty_like(projected)
    for col in range(rank):
        direction = projected[..., col:col + 1]
        if col:
            prev = basis[..., :col]
            prev_t = prev.transpose(-1, -2)
            direction = direction - prev @ (prev_t @ direction)
            direction = direction - prev @ (prev_t @ direction)
        norm = torch.linalg.vector_norm(direction, dim=-2, keepdim=True)
        basis[..., col:col + 1] = (direction / norm.clamp_min(1.0e-8)) * (norm > 1.0e-8)
    return basis, basis.transpose(-1, -2) @ state


@torch.inference_mode()
def compress(state, bits, rank):
    """Compress the last two axes [key, value] of each batch/head state."""
    if bits not in (4, 6, 8) or type(rank) is not int or rank < 0:
        raise ValueError("Expected bits in (4, 6, 8) and a nonnegative rank")
    if state.ndim < 2 or min(state.shape[-2:]) == 0 or not state.is_floating_point():
        raise ValueError("Expected a floating state with nonempty key/value dimensions")
    state = state.float()
    left, right = _fit_compensators(state, min(rank, *state.shape[-2:]))
    residual = state - left @ right
    smoothing = residual.abs().mean(dim=-1, keepdim=True).clamp_min_(1.0e-12).sqrt_()
    balanced = residual.div_(smoothing)
    max_code = 2 ** (bits - 1) - 1
    scale = balanced.abs().amax(dim=-2, keepdim=True).clamp_min_(1.0e-12).div_(max_code)
    codes = balanced.div_(scale).round_().clamp_(-max_code, max_code).to(torch.int8)
    return CompressedState(codes, scale, smoothing, left, right, bits)
