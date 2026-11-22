"""FlatQuant-inspired learned Kronecker affine blocks (weight-only local proxy)."""

import math

import torch

from .common import (apply_blocks, fake_quantize, reconstruction_loss, run_weight_only,
                     validate_features, validate_weight)


def _factor_sizes(size):
    first = math.isqrt(size)
    while size % first:
        first -= 1
    return first, size // first


def quantize_flatquant(weight, input_feat, w_bit=4, q_group_size=128,
                       block_size=16, steps=10, learning_rate=0.01):
    """Learn invertible Kronecker factors and restore the original input basis.

    Matrix exponentials guarantee nonsingular factors. A best-candidate guard
    retains the identity/RTN baseline if optimization fails to improve it.
    Affine here means a linear preconditioner (no translation); inference keeps
    original biases. This is not full model-wide FlatQuant activation quantization.
    """
    validate_weight(weight, w_bit, q_group_size)
    features = validate_features(weight, input_feat)
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    if not isinstance(steps, int) or steps < 0 or learning_rate <= 0:
        raise ValueError("steps must be nonnegative and learning_rate must be positive")
    source = weight.detach().float()
    sizes = [min(block_size, weight.shape[1] - start)
             for start in range(0, weight.shape[1], block_size)]
    pairs = [(torch.zeros(a, a, device=weight.device, requires_grad=True),
              torch.zeros(b, b, device=weight.device, requires_grad=True))
             for a, b in map(_factor_sizes, sizes)]
    parameters = [parameter for pair in pairs for parameter in pair]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    best_loss, best = float("inf"), None
    with torch.enable_grad():
        for step in range(steps + 1):
            # Bounds limit the condition number and avoid overflow during inversion.
            blocks = [torch.kron(torch.matrix_exp(a.clamp(-0.5, 0.5)),
                                 torch.matrix_exp(b.clamp(-0.5, 0.5))) for a, b in pairs]
            inverses = [torch.linalg.inv(block) for block in blocks]
            transformed = apply_blocks(source, blocks)
            restored = apply_blocks(fake_quantize(transformed, w_bit, q_group_size, ste=True),
                                    inverses)
            loss = reconstruction_loss(source, restored, features)
            if not torch.isfinite(loss):
                break
            measured = float(loss.detach())
            if measured < best_loss:
                best_loss, best = measured, restored.detach().clone()
            if step < steps:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
    if best is None:
        raise ValueError("FlatQuant reconstruction loss is not finite")
    return best.to(weight.dtype)


def run_flatquant(model_path, output_dir, w_bit=4, q_group_size=128, block_size=16,
                  steps=10, learning_rate=0.01, calibration_texts=None, max_length=128,
                  max_calibration_tokens=256):
    return run_weight_only(
        model_path, output_dir, "FlatQuant",
        lambda weight, features: quantize_flatquant(weight, features, w_bit, q_group_size,
                                                   block_size, steps, learning_rate),
        calibration_texts=calibration_texts, max_length=max_length,
        max_calibration_tokens=max_calibration_tokens,
        parameters={"w_bit": w_bit, "q_group_size": q_group_size,
                    "block_size": block_size, "steps": steps,
                    "learning_rate": learning_rate},
    )
