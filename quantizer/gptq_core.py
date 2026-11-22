"""Calibration-aware GPTQ weight simulation with blockwise error compensation."""

import torch

from .common import (quantization_scale, run_weight_only,
                     validate_features, validate_weight)


@torch.no_grad()
def quantize_gptq(weight, input_feat, w_bit=4, q_group_size=128,
                  block_size=128, damp_percent=0.01):
    """Approximate the Hessian by independent input blocks to bound memory.

    Within each block, inverse-Hessian Cholesky factors propagate each rounded
    column's error into the remaining columns. Cross-block covariance is omitted.
    """
    validate_weight(weight, w_bit, q_group_size)
    features = validate_features(weight, input_feat)
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    if not 0 < damp_percent <= 1:
        raise ValueError("damp_percent must be in (0, 1]")
    result = torch.empty_like(weight, dtype=torch.float32)
    for start in range(0, weight.shape[1], block_size):
        end = min(start + block_size, weight.shape[1])
        block = weight[:, start:end].float().clone()
        x = features[:, start:end]
        hessian = x.t() @ x / x.shape[0]
        diagonal = hessian.diagonal()
        dead = diagonal == 0
        block[:, dead] = 0
        diagonal[dead] = 1
        diagonal.add_(damp_percent * diagonal.mean().clamp(min=1e-6))
        chol = torch.linalg.cholesky(hessian)
        inverse = torch.cholesky_inverse(chol)
        factor = torch.linalg.cholesky(inverse, upper=True)
        scale = None
        for column in range(end - start):
            if column % q_group_size == 0:
                scale, lower, upper = quantization_scale(
                    block[:, column:min(column + q_group_size, end - start)], w_bit)
            current = block[:, column:column + 1]
            quantized = (current / scale).round().clamp(lower, upper) * scale
            result[:, start + column] = quantized.squeeze(1)
            error = (current - quantized) / factor[column, column]
            block[:, column:] -= error * factor[column:column + 1, column:]
    return result.to(weight.dtype)


def run_gptq(model_path, output_dir, w_bit=4, q_group_size=128, block_size=128,
             damp_percent=0.01, calibration_texts=None, max_length=128,
             max_calibration_tokens=256):
    return run_weight_only(
        model_path, output_dir, "GPTQ",
        lambda weight, features: quantize_gptq(weight, features, w_bit, q_group_size,
                                              block_size, damp_percent),
        calibration_texts=calibration_texts, max_length=max_length,
        max_calibration_tokens=max_calibration_tokens,
        parameters={"w_bit": w_bit, "q_group_size": q_group_size,
                    "block_size": block_size, "damp_percent": damp_percent},
    )
