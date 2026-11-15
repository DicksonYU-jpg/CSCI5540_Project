import os
from quantizer.awq_core import run_awq

def main():
    print("=== Starting Qwen Quantization Research Pipeline ===")
    
    # Define paths based on your workspace structure
    model_dir = "./model/"
    model_base = model_dir + "Qwen3.5-0.8B-base"
    awq_path =  model_dir + "Qwen3.5-0.8B-AWQ"
    
    if not os.path.exists(model_base):
        print(f"Error: Base model path '{model_base}' not found! Please download it first using your loader script.")
        return

    # Run AWQ
    output_dir = run_awq(
        model_path=model_base,
        output_dir=awq_path
    )
    
    print(f"Pipeline finished successfully. Artifacts ready at: {output_dir}")

if __name__ == "__main__":
    main()