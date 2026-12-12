"""LeapQuant-inspired numerical reference; codes are NOT bit-packed."""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class LeapConfig:
    bits: int = 4
    window: int = 16
    online_window: bool = False
    online_precision: bool = False
    min_window: int = 4
    max_window: int = 64
    target_relative_mse: float = 1e-3
    min_signal_to_noise: float = 10.0
    compensators: int = 4
    quantize: bool = True

    def __post_init__(self):
        if self.bits not in (4, 6, 8):
            raise ValueError('bits must be 4, 6, or 8')
        if not 1 <= self.min_window <= self.window <= self.max_window:
            raise ValueError('require 1 <= min_window <= window <= max_window')
        if (not math.isfinite(self.target_relative_mse) or not math.isfinite(self.min_signal_to_noise)
                or self.target_relative_mse <= 0 or self.min_signal_to_noise <= 0 or self.compensators < 0):
            raise ValueError('thresholds must be positive and compensators nonnegative')


@dataclass
class CompressedState:
    codes: torch.Tensor
    scale: torch.Tensor
    smoothing: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    bits: int

    def restore(self):
        return self.codes.float() * self.scale * self.smoothing + self.left @ self.right

    @property
    def actual_bytes(self):
        return sum(x.numel() * x.element_size() for x in
                   (self.codes, self.scale, self.smoothing, self.left, self.right))

    @property
    def logical_bytes(self):
        return math.ceil(self.codes.numel() * self.bits / 8) + self.actual_bytes - self.codes.numel()


def compress(state, bits, rank):
    """FP32 truncated SVD compensators, row smoothing, symmetric per-value-channel scales."""
    state = state.float()
    rank = min(rank, *state.shape[-2:])
    if rank:
        u, s, vh = torch.linalg.svd(state, full_matrices=False)
        left, right = u[..., :rank] * s[..., None, :rank], vh[..., :rank, :].clone()
    else:
        left = torch.empty((*state.shape[:-1],0),device=state.device,dtype=state.dtype)
        right = torch.empty((*state.shape[:-2],0,state.shape[-1]),device=state.device,dtype=state.dtype)
    residual = state - left @ right
    smoothing = residual.abs().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    balanced = residual / smoothing
    maxcode = 2 ** (bits - 1) - 1
    scale = balanced.abs().amax(-2, keepdim=True).clamp_min(1e-12) / maxcode
    codes = (balanced / scale).round().clamp(-maxcode, maxcode).to(torch.int8)
    return CompressedState(codes, scale, smoothing, left, right, bits)


def relative_mse(actual, reference):
    return float((actual - reference).square().mean() / reference.square().mean().clamp_min(1e-20))


class WindowState:
    """One layer/one stream. Inputs are normalized Q/K, Q already scaled by sqrt(d)."""
    def __init__(self, config, layer_idx=0):
        self.config = config
        self.layer_idx = layer_idx
        self.boundary = None
        self.unquantized_boundary = None
        self.updates = []
        self.window = config.window
        self.bits = config.bits
        self.steps = 0
        self.events = []

    def materialize(self):
        state = self.boundary.restore() if self.boundary is not None else self.unquantized_boundary
        if state is None:
            return None
        for decay, key, delta in self.updates:
            state = state * decay + key.unsqueeze(-1) * delta.unsqueeze(-2)
        return state

    def step(self, query, key, value, log_decay, beta):
        old = self.materialize()
        if old is None:
            old = torch.zeros((*key.shape, value.shape[-1]), device=key.device, dtype=torch.float32)
            self.unquantized_boundary = old
        decay = log_decay.exp()[..., None, None]
        decayed = old * decay
        delta = (value - (decayed * key.unsqueeze(-1)).sum(-2)) * beta.unsqueeze(-1)
        self.updates.append((decay, key, delta))
        state = decayed + key.unsqueeze(-1) * delta.unsqueeze(-2)
        output = (state * query.unsqueeze(-1)).sum(-2)
        self.steps += 1
        # Readout precedes boundary quantization, matching window formulation.
        if len(self.updates) >= self.window:
            self.flush(state)
        return output

    def flush(self, state=None):
        state = self.materialize() if state is None else state
        if state is None or not self.updates:
            return
        old_boundary = self.boundary.restore() if self.boundary else self.unquantized_boundary
        propagated = old_boundary
        for decay, _, _ in self.updates:
            propagated = propagated * decay
        signal_energy = float((state - propagated).square().mean())
        selected = None
        error = 0.0
        if self.config.quantize:
            candidates = [b for b in (4, 6, 8) if b >= self.config.bits] if self.config.online_precision else [self.config.bits]
            for bits in candidates:
                selected = compress(state, bits, self.config.compensators)
                error = relative_mse(selected.restore(), state)
                if error <= self.config.target_relative_mse:
                    break
            self.boundary = selected
            self.unquantized_boundary = None
            self.bits = selected.bits
            noise_energy = float((selected.restore() - state).square().mean())
        else:
            self.boundary = None
            self.unquantized_boundary = state
            noise_energy = 0.0
        completed_window = len(self.updates)
        next_window = self.window
        snr = signal_energy / max(noise_energy, 1e-30)
        if self.config.online_window:
            # Conservative local heuristic, not a theoretical accuracy guarantee.
            if snr < self.config.min_signal_to_noise:
                next_window = min(self.config.max_window, self.window * 2)
            elif snr > 4 * self.config.min_signal_to_noise:
                next_window = max(self.config.min_window, self.window // 2)
        self.events.append(dict(layer=self.layer_idx, step=self.steps, completed_window=completed_window,
                                next_window=next_window, bits=self.bits, relative_mse=error,
                                signal_energy=signal_energy, noise_energy=noise_energy, signal_to_noise=snr,
                                target_met=error <= self.config.target_relative_mse))
        self.window = next_window
        self.updates.clear()

    def storage(self):
        tensors = [x for entry in self.updates for x in entry]
        actual = sum(x.numel() * x.element_size() for x in tensors)
        if self.boundary:
            return dict(actual_bytes=actual + self.boundary.actual_bytes,
                        logical_packed_bytes=actual + self.boundary.logical_bytes)
        if self.unquantized_boundary is not None:
            actual += self.unquantized_boundary.numel() * self.unquantized_boundary.element_size()
        return dict(actual_bytes=actual, logical_packed_bytes=actual)
