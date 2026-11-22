"""Shared utilities for layer-local, weight-only fake-quantization experiments."""

import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn


DEFAULT_CALIBRATION_TEXTS = (
    "The core principle of post-training quantization is to minimize reconstruction error.",
    "Machine learning models require efficient memory layout and low latency inference.",
    "Solving multi-step mathematical reasoning problems requires careful attention to intermediate states.",
)


def validate_weight(weight, w_bit=4, q_group_size=128):
    if weight.ndim != 2 or not weight.is_floating_point() or not weight.numel():
        raise ValueError("weight must be a nonempty floating-point matrix")
    if not isinstance(w_bit, int) or not 2 <= w_bit <= 16:
        raise ValueError("w_bit must be an integer between 2 and 16")
    if not isinstance(q_group_size, int) or q_group_size <= 0:
        raise ValueError("q_group_size must be a positive integer")
    if not torch.isfinite(weight).all():
        raise ValueError("weight must contain only finite values")


def quantization_scale(weight, w_bit):
    """One signed integer grid per row, including zero and at most 2**w_bit levels."""
    lower, upper = -(2 ** (w_bit - 1)), 2 ** (w_bit - 1) - 1
    scale = torch.maximum(
        weight.amin(dim=-1, keepdim=True).clamp(max=0) / lower,
        weight.amax(dim=-1, keepdim=True).clamp(min=0) / upper,
    ).clamp(min=torch.finfo(torch.float32).tiny)
    return scale, lower, upper


def fake_quantize(weight, w_bit=4, q_group_size=128, *, ste=False):
    """Quantize/dequantize independently along each row; tails never cross rows."""
    validate_weight(weight, w_bit, q_group_size)
    source = weight.float()
    groups = []
    for start in range(0, source.shape[1], q_group_size):
        group = source[:, start:start + q_group_size]
        scale, lower, upper = quantization_scale(group, w_bit)
        groups.append((group / scale).round().clamp(lower, upper) * scale)
    restored = torch.cat(groups, dim=1).to(weight.dtype)
    return weight + (restored - weight).detach() if ste else restored


def validate_features(weight, input_feat):
    if input_feat.ndim != 2 or input_feat.shape[1] != weight.shape[1] or not input_feat.shape[0]:
        raise ValueError("input_feat must be a nonempty [tokens, in_features] matrix")
    if not torch.isfinite(input_feat).all():
        raise ValueError("input_feat must contain only finite values")
    return input_feat.detach().to(device=weight.device, dtype=torch.float32)


def hadamard_blocks(width, block_size=32, seed=0, device=None):
    """Signed orthogonal blocks, decomposing arbitrary tails into powers of two."""
    if width <= 0 or block_size <= 0 or block_size & (block_size - 1):
        raise ValueError("width must be positive and block_size must be a power of two")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    blocks = []
    remaining = width
    while remaining:
        size = 2 ** int(math.log2(min(block_size, remaining)))
        h = torch.ones(1, 1)
        while h.shape[0] < size:
            h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
        signs = torch.randint(0, 2, (size,), generator=generator).float() * 2 - 1
        blocks.append((h * signs[:, None] / math.sqrt(size)).to(device))
        remaining -= size
    return blocks


def apply_blocks(tensor, blocks, *, inverse=False):
    if sum(block.shape[0] for block in blocks) != tensor.shape[-1]:
        raise ValueError("transform blocks do not match the last tensor dimension")
    pieces, start = [], 0
    for block in blocks:
        size = block.shape[0]
        pieces.append(tensor[..., start:start + size] @ (block.t() if inverse else block))
        start += size
    return torch.cat(pieces, dim=-1)


def reconstruction_loss(weight, restored, features):
    """Relative output MSE; normalization keeps optimization independent of scale."""
    reference = features @ weight.t()
    return ((features @ (restored - weight).t()).square().mean()
            / reference.square().mean().clamp(min=1e-12))


class ActivationCollector:
    """Bounded CPU calibration storage with explicit padding removal and cleanup."""

    def __init__(self, module, max_tokens=256):
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self.inputs = []
        self.count = 0
        self.attention_mask = None
        self.hook = module.register_forward_pre_hook(self._collect)

    def _collect(self, module, inputs):
        if self.count >= self.max_tokens:
            return
        features = inputs[0].detach().reshape(-1, module.in_features)
        if self.attention_mask is not None:
            mask = self.attention_mask.reshape(-1).bool().to(features.device)
            if mask.numel() != features.shape[0]:
                raise ValueError("calibration mask does not match linear-layer input tokens")
            features = features[mask]
        features = features[:self.max_tokens - self.count].float().cpu()
        self.inputs.append(features)
        self.count += features.shape[0]

    def remove(self):
        self.hook.remove()


def check_output_directory(output_dir):
    """Do not overwrite existing checkpoints or unrelated user files."""
    output = Path(output_dir)
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError(
            f"Output path '{output}' already exists and is not empty. "
            "Use a new output_dir, or move the existing directory aside before retrying."
        )


def is_complete_simulation(output_dir, method):
    """Check completion metadata and essential model/tokenizer artifacts.

    Older successful outputs wrote metadata last without a ``completed`` field.
    They remain usable when their metadata and artifacts are present.
    """
    output = Path(output_dir)
    try:
        with (output / "quantization_simulation.json").open() as handle:
            metadata = json.load(handle)
        weights_present = any((output / name).is_file()
                              for name in ("model.safetensors", "pytorch_model.bin"))
        if not weights_present:
            for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
                index = output / name
                if index.is_file():
                    with index.open() as handle:
                        shards = set(json.load(handle)["weight_map"].values())
                    weights_present = bool(shards) and all(
                        Path(shard).name == shard and (output / shard).is_file() for shard in shards)
                    if weights_present:
                        break
        tokenizer_present = any((output / name).is_file() for name in
                                ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json", "vocab.txt"))
        return (metadata.get("completed", True) is True and metadata.get("method") == method
                and metadata.get("simulation") is True and bool(metadata.get("layers"))
                and (output / "config.json").is_file()
                and (output / "tokenizer_config.json").is_file()
                and tokenizer_present and weights_present)
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return False


def _check_resident_model(model):
    def offloaded(hook):
        return (getattr(hook, "offload", False)
                or any(offloaded(child) for child in getattr(hook, "hooks", ())))

    if (any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers()))
            or "disk" in getattr(model, "hf_device_map", {}).values()
            or any(offloaded(getattr(module, "_hf_hook", None)) for module in model.modules())):
        raise ValueError(
            "Quantization requires a fully resident model; meta tensors and CPU/disk "
            "offloading are unsupported. Load the model entirely on one CPU or CUDA device."
        )


def run_weight_only(model_path, output_dir, method, quantize_fn, *, calibration_texts=None,
                    max_length=128, max_calibration_tokens=256, parameters=None):
    """Save ordinary HF weights after method-specific fake quantization.

    Calibration runs sequentially per layer, so later layers see quantized predecessors.
    No hooks or custom modules are retained in the saved checkpoint.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check_output_directory(output_dir)
    if max_length <= 0 or max_calibration_tokens <= 0:
        raise ValueError("calibration limits must be positive")
    texts = list(DEFAULT_CALIBRATION_TEXTS if calibration_texts is None else calibration_texts)
    if not texts or not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("calibration_texts must contain nonempty strings")
    print(f"-> Loading model from {model_path} for {method} weight-only simulation...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16 if cuda else torch.float32,
        device_map={"": "cuda:0" if cuda else "cpu"},
    )
    _check_resident_model(model)
    model.eval()
    layers = [(name, module) for name, module in model.named_modules()
              if isinstance(module, nn.Linear)
              and any(part in name.split(".") for part in ("mlp", "self_attn", "linear_attn"))]
    if not layers:
        raise ValueError("No supported nn.Linear layers found in mlp/self_attn/linear_attn")
    device = model.get_input_embeddings().weight.device
    # Individual tokenization avoids requiring a pad token; masks are still honored.
    encodings = [tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=max_length, padding=False) for text in texts]
    changed = []
    for name, module in layers:
        collector = ActivationCollector(module, max_calibration_tokens)
        try:
            with torch.no_grad():
                for encoding in encodings:
                    batch = {key: value.to(device) for key, value in encoding.items()}
                    collector.attention_mask = batch.get("attention_mask")
                    model(**batch, use_cache=False)
                    if collector.count >= max_calibration_tokens:
                        break
        finally:
            collector.remove()
        if not collector.count:
            raise ValueError(f"No calibration activations collected for {name}")
        features = torch.cat(collector.inputs).to(module.weight.device)
        # Quantizer may need autograd for learning transforms; the model itself is frozen.
        restored = quantize_fn(module.weight.detach(), features)
        if restored.shape != module.weight.shape or not torch.isfinite(restored).all():
            raise ValueError(f"Invalid quantized weights for {name}")
        with torch.no_grad():
            module.weight.copy_(restored.to(module.weight.dtype))
        changed.append(name)
        print(f"-> [{method}] simulated {name}")
    output = Path(output_dir).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as staging:
        model.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        with open(os.path.join(staging, "quantization_simulation.json"), "w") as handle:
            json.dump({"method": method, "simulation": True, "weight_only": True,
                       "packed_integers": False, "completed": True,
                       "parameters": parameters or {}, "layers": changed}, handle, indent=2)
        # Recheck after the potentially long quantization/save operation as well.
        check_output_directory(output)
        os.replace(staging, output)
    print(f"-> Saved {method} floating-point simulation checkpoint to {output_dir}")
    return output_dir
