import os
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

class HQQSimulatedLinear(nn.Module):
    def __init__(self, original_linear: nn.Linear, nbits: int = 4, group_size: int = 64):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.nbits = nbits
        self.group_size = group_size
        
        # Quantize weights and register them under the standard name 'weight'
        weight = original_linear.weight.data
        quantized_dequantized_weight = self.quantize_weights(weight)
        self.register_buffer("weight", quantized_dequantized_weight)
        
        if original_linear.bias is not None:
            self.bias = nn.Parameter(original_linear.bias.data.clone())
        else:
            self.register_parameter("bias", None)

    def quantize_weights(self, weight: torch.Tensor) -> torch.Tensor:
        original_shape = weight.shape
        flat_w = weight.reshape(-1, self.group_size)
        
        w_min = flat_w.min(dim=1, keepdim=True)[0]
        w_max = flat_w.max(dim=1, keepdim=True)[0]
        
        max_val = (2 ** self.nbits) - 1
        scale = (w_max - w_min) / max_val
        scale = torch.clamp(scale, min=1e-5)
        
        zero = -w_min / scale
        zero = torch.clamp(zero, 0, max_val).round()
        
        w_q = torch.clamp(torch.round(flat_w / scale + zero), 0, max_val)
        w_dequant = (w_q - zero) * scale
        
        return w_dequant.reshape(original_shape).to(weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Uses self.weight automatically, matching standard nn.Linear behavior
        return nn.functional.linear(x, self.weight, self.bias)


def run_hqq(model_path: str, output_dir: str, nbits: int = 4, group_size: int = 64):
    """
    Main entry point function to load a model, patch its linear layers with HQQ,
    and save the quantized checkpoint.
    """
    print(f"-> Loading model from {model_path} for HQQ quantization...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.bfloat16, 
        device_map="cpu"
    )
    
    print(f"-> Replacing linear layers with HQQ simulated layers (nbits={nbits}, group_size={group_size})...")
    
    # Traverse modules and replace nn.Linear in attention and mlp blocks
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and ("self_attn" in name or "mlp" in name):
            parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model
            
            hqq_layer = HQQSimulatedLinear(module, nbits=nbits, group_size=group_size)
            setattr(parent, child_name, hqq_layer)
            
    print(f"-> Saving HQQ quantized model checkpoint to: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("-> HQQ quantization complete!")
    return output_dir
