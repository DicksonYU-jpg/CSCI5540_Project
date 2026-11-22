"""QuaRot-inspired signed Hadamard, weight-only simulation in local blocks."""

import torch

from .common import (apply_blocks, fake_quantize, hadamard_blocks,
                     run_weight_only, validate_weight)


@torch.no_grad()
def quantize_quarot(weight, w_bit=4, q_group_size=128, block_size=32, seed=0):
    validate_weight(weight, w_bit, q_group_size)
    source = weight.float()
    blocks = hadamard_blocks(weight.shape[1], block_size, seed, weight.device)
    rotated = apply_blocks(source, blocks)
    quantized = fake_quantize(rotated, w_bit, q_group_size)
    # Restore the original input basis so no online rotation is required at inference.
    return apply_blocks(quantized, blocks, inverse=True).to(weight.dtype)


def run_quarot(model_path, output_dir, w_bit=4, q_group_size=128, block_size=32,
               seed=0, calibration_texts=None, max_length=128, max_calibration_tokens=256):
    return run_weight_only(
        model_path, output_dir, "QuaRot",
        lambda weight, features: quantize_quarot(weight, w_bit, q_group_size, block_size, seed),
        calibration_texts=calibration_texts, max_length=max_length,
        max_calibration_tokens=max_calibration_tokens,
        parameters={"w_bit": w_bit, "q_group_size": q_group_size,
                    "block_size": block_size, "seed": seed},
    )
