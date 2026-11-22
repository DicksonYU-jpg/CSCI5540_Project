"""Activation-aware scaling search and signed low-bit weight simulation."""

import torch

from .common import fake_quantize, run_weight_only, validate_features, validate_weight


@torch.no_grad()
def quantize_tensor(weight: torch.Tensor, w_bit: int = 4, q_group_size: int = 128) -> torch.Tensor:
    """Fake-quantize each row group onto at most ``2**w_bit`` signed levels."""
    return fake_quantize(weight, w_bit, q_group_size)


@torch.no_grad()
def search_layer_scales(weight: torch.Tensor, input_feat: torch.Tensor, n_grid: int = 20) -> torch.Tensor:
    """AWQ grid search for the scaling vector minimizing output reconstruction error."""
    validate_weight(weight)
    input_feat = validate_features(weight, input_feat)
    if not isinstance(n_grid, int) or n_grid <= 0:
        raise ValueError("n_grid must be a positive integer")
    source = weight.detach().float()
    x_mean = input_feat.abs().mean(dim=0).clamp(min=1e-4)
    best_scales = torch.ones(weight.shape[1], device=weight.device)
    min_error = float("inf")
    reference = input_feat @ source.t()

    for alpha in torch.linspace(0, 1, n_grid, device=weight.device):
        scales = x_mean.pow(alpha)
        scales = scales / (scales.max() * scales.min()).sqrt()
        scaled_weight = source * scales.view(1, -1)
        restored = quantize_tensor(scaled_weight) / scales.view(1, -1)
        error = (reference - input_feat @ restored.t()).square().sum()
        if error < min_error:
            min_error, best_scales = error, scales
    return best_scales


def run_awq(model_path: str, output_dir: str):
    def quantize(weight, input_feat):
        scales = search_layer_scales(weight, input_feat)
        scaled = weight.float() * scales.view(1, -1)
        return (quantize_tensor(scaled) / scales.view(1, -1)).to(weight.dtype)

    return run_weight_only(model_path, output_dir, "AWQ", quantize,
                           parameters={"w_bit": 4, "q_group_size": 128, "n_grid": 20})
