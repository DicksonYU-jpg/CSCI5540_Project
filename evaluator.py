import os
import time
import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

# Safely import HQQ model loader if installed
try:
    from hqq.models.hf.base import AutoHQQHFModel
    HQQ_AVAILABLE = True
except ImportError:
    HQQ_AVAILABLE = False


def check_weight_discretization(model) -> str:
    """
    Inspects a sample linear layer in the loaded model to check weight cardinality 
    (verifying if values are restricted to discrete quantization bins).
    """
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and ("mlp" in name or "self_attn" in name):
            flat_tensor = module.weight.data.detach().cpu().flatten()
            unique_values = torch.unique(flat_tensor)
            count = len(unique_values)
            
            if count <= 100:
                return f"Discretized ({count} bins)"
            else:
                return f"Continuous ({count} vals)"
    return "N/A"


def evaluate_model(model_path: str, prompt_text: str = "Solve step-by-step: If a store has 15 apples and sells 7, how many do they have left?") -> dict:
    print(f"\n-> Evaluating: {model_path} ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    metrics = {
        "Model Name": os.path.basename(model_path),
        "Path": model_path,
        "Status": "Success",
        "Loss": None,
        "Perplexity (PPL)": None,
        "Peak VRAM (MB)": None,
        "Inference Time (s)": None,
        "Weight Check": "Pending",
        "Sample Generation": None
    }
    
    try:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.empty_cache()
            
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        
        # Check if the model is an HQQ checkpoint
        is_hqq = "HQQ" in model_path or os.path.exists(os.path.join(model_path, "hqq_config.json"))
        
        if is_hqq and HQQ_AVAILABLE:
            model = AutoHQQHFModel.from_pretrained(
                model_path, 
                torch_dtype=dtype, 
                device_map="auto"
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, 
                torch_dtype=dtype, 
                device_map="auto"
            )
            
        model.eval()
        
        # 1. Run 4-bit Discretization Verification on a sample layer
        metrics["Weight Check"] = check_weight_discretization(model)
        
        # 2. Generation Speed & Quality Check
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=50, 
                temperature=0.7,
                do_sample=True
            )
        inference_time = time.time() - start_time
        metrics["Inference Time (s)"] = round(inference_time, 2)
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        metrics["Sample Generation"] = generated_text.replace("\n", " ")
        
        # 3. Perplexity (Loss) Proxy Check
        sample_text = "The core principle of post-training quantization is to minimize reconstruction error."
        encodings = tokenizer(sample_text, return_tensors="pt").to(device)
        
        with torch.no_grad():
            loss_outputs = model(**encodings, labels=encodings["input_ids"])
            loss = loss_outputs.loss.item()
            perplexity = torch.exp(torch.tensor(loss)).item()
            
        metrics["Loss"] = round(loss, 4)
        metrics["Perplexity (PPL)"] = round(perplexity, 4)
        
        # 4. Peak VRAM Capture
        if device == "cuda":
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            metrics["Peak VRAM (MB)"] = round(peak_mb, 2)
        else:
            metrics["Peak VRAM (MB)"] = 0.0
            
        del model
        del tokenizer
        torch.cuda.empty_cache()
        
    except Exception as e:
        metrics["Status"] = f"Failed: {str(e)}"
        print(f"❌ Error evaluating {model_path}: {e}")
        
    return metrics


def main():
    models_dir = "./model"
    if not os.path.exists(models_dir):
        print(f"Error: Directory '{models_dir}' not found.")
        return
        
    model_paths = [
        os.path.join(models_dir, d) 
        for d in os.listdir(models_dir) 
        if os.path.isdir(os.path.join(models_dir, d))
    ]
    
    if not model_paths:
        print(f"No models found inside '{models_dir}'.")
        return
        
    results = [evaluate_model(path) for path in model_paths]
    df = pd.DataFrame(results)
    
    display_df = df[["Model Name", "Status", "Loss", "Perplexity (PPL)", "Peak VRAM (MB)", "Weight Check", "Inference Time (s)"]]
    
    print("\n" + "="*100)
    print("📊 COMPREHENSIVE QUANTIZATION PERFORMANCE & VERIFICATION TABLE")
    print("="*100)
    print(display_df.to_string(index=False))
    print("="*100)

if __name__ == "__main__":
    main()