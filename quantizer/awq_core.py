import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import os


@torch.no_grad()
def quantize_tensor(weight: torch.Tensor, w_bit: int = 4, q_group_size: int = 128) -> torch.Tensor:
    """Core: Simulates 4-bit quantization (Fake-Quant) to measure local reconstruction error."""
    org_shape = weight.shape
    weight_grouped = weight.reshape(-1, q_group_size)
    
    max_val = weight_grouped.abs().max(dim=-1, keepdim=True)[0]
    max_val = torch.clamp(max_val, min=1e-5)
    n_bits = 2**w_bit - 1
    scale = max_val / n_bits
    
    weight_q = torch.clamp(torch.round(weight_grouped / scale), -n_bits - 1, n_bits)
    weight_dq = weight_q * scale
    
    return weight_dq.reshape(org_shape)


@torch.no_grad()
def search_layer_scales(weight: torch.Tensor, input_feat: torch.Tensor, n_grid: int = 20) -> torch.Tensor:
    """Core: AWQ grid-search loop to find optimal scaling vector s."""
    device = weight.device
    input_feat = input_feat.to(device)
    
    x_mean = input_feat.abs().mean(dim=0).clamp(min=1e-4)
    best_scales = torch.ones(weight.shape[1], device=device)
    min_error = float('inf')
    
    Y_ref = torch.matmul(input_feat, weight.t())
    
    for alpha in torch.linspace(0, 1, n_grid):
        scales = x_mean.pow(alpha)
        scales = scales / (scales.max() * scales.min()).sqrt()
        
        # AWQ formula: scale weights down by s, simulate quantization, then de-scale for error check
        scaled_weight = weight * scales.view(1, -1)
        quantized_weight = quantize_tensor(scaled_weight)
        dequantized_weight = quantized_weight / scales.view(1, -1)
        
        Y_quant = torch.matmul(input_feat, dequantized_weight.t())
        error = (Y_ref - Y_quant).pow(2).sum()
        
        if error < min_error:
            min_error = error
            best_scales = scales
            
    return best_scales


class ActivationCollector:
    def __init__(self, module):
        self.inputs = []
        self.hook = module.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        self.inputs.append(input[0].detach().cpu())

    def remove(self):
        self.hook.remove()


def run_awq(model_path: str, output_dir: str):
    print(f"-> Loading model from {model_path} for AWQ quantization...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.float16, 
        device_map="auto"
    )
    model.eval()

    calib_texts = [
        "The core principle of post-training quantization is to minimize reconstruction error.",
        "Machine learning models require efficient memory layout and low latency inference.",
        "Solving multi-step mathematical reasoning problems requires careful attention to intermediate states."
    ]
    
    calib_encodings = tokenizer(
        calib_texts, 
        return_tensors="pt", 
        padding=True, 
        truncation=True, 
        max_length=128
    ).input_ids.to(model.device)

    print("-> Executing activation collection and actual 4-bit AWQ quantization...")
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and ("mlp" in name or "self_attn" in name):
            collector = ActivationCollector(module)
            
            with torch.no_grad():
                for i in range(calib_encodings.shape[0]):
                    model(calib_encodings[i:i+1])
            
            collector.remove()
            
            if len(collector.inputs) > 0:
                input_feat = torch.cat(collector.inputs, dim=0).reshape(-1, module.in_features)
                
                # 1. Find optimal scales
                optimal_scales = search_layer_scales(module.weight.data, input_feat)
                
                # 2. Apply inverse scale to weights mathematically: W_scaled = W * s
                module.weight.data.mul_(optimal_scales.view(1, -1))
                
                # 3. CRITICAL: Actually quantize and dequantize the weights to 4-bit (Fake-Quant simulation)
                module.weight.data = quantize_tensor(module.weight.data, w_bit=4, q_group_size=128)
                
                # 4. Reverse the weight scaling so activations cancel out correctly: W_final = W_quant / s
                module.weight.data.div_(optimal_scales.view(1, -1))
                
                del input_feat
                torch.cuda.empty_cache()

    print(f"-> Saving properly quantized AWQ model to {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("-> Quantization core execution finished successfully.")
    return output_dir
