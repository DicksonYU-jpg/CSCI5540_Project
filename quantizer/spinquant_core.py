"""SpinQuant-inspired local learned orthogonal rotations (weight-only proxy)."""

import torch

from .common import (apply_blocks, fake_quantize, hadamard_blocks, reconstruction_loss,
                     run_weight_only, validate_features, validate_weight)


def quantize_spinquant(weight, input_feat, w_bit=4, q_group_size=128,
                       block_size=32, steps=10, learning_rate=0.01, seed=0):
    """Optimize small orthogonal blocks using a straight-through rounding estimator.

    exp(A - A.T) keeps rotations orthogonal. Retaining the best measured candidate
    ensures the calibration loss cannot worsen relative to the initial rotation.
    This local reconstruction proxy is not SpinQuant's end-to-end language loss.
    """
    validate_weight(weight, w_bit, q_group_size)
    features = validate_features(weight, input_feat)
    if not isinstance(steps, int) or steps < 0 or learning_rate <= 0:
        raise ValueError("steps must be nonnegative and learning_rate must be positive")
    source = weight.detach().float()
    initial = hadamard_blocks(weight.shape[1], block_size, seed, weight.device)
    parameters = [torch.zeros_like(block, requires_grad=True) for block in initial]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    best_loss = float("inf")
    best = None
    with torch.enable_grad():
        for step in range(steps + 1):
            blocks = [base @ torch.matrix_exp(parameter - parameter.t())
                      for base, parameter in zip(initial, parameters)]
            rotated = apply_blocks(source, blocks)
            restored = apply_blocks(fake_quantize(rotated, w_bit, q_group_size, ste=True),
                                    blocks, inverse=True)
            loss = reconstruction_loss(source, restored, features)
            measured = float(loss.detach())
            if not torch.isfinite(loss):
                break
            if measured < best_loss:
                best_loss, best = measured, restored.detach().clone()
            if step < steps:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
    if best is None:
        raise ValueError("SpinQuant reconstruction loss is not finite")
    return best.to(weight.dtype)


def run_spinquant(model_path, output_dir, w_bit=4, q_group_size=128, block_size=32,
                  steps=10, learning_rate=0.01, seed=0, calibration_texts=None,
                  max_length=128, max_calibration_tokens=256):
    return run_weight_only(
        model_path, output_dir, "SpinQuant",
        lambda weight, features: quantize_spinquant(weight, features, w_bit, q_group_size,
                                                   block_size, steps, learning_rate, seed),
        calibration_texts=calibration_texts, max_length=max_length,
        max_calibration_tokens=max_calibration_tokens,
        parameters={"w_bit": w_bit, "q_group_size": q_group_size,
                    "block_size": block_size, "steps": steps,
                    "learning_rate": learning_rate, "seed": seed},
    )
