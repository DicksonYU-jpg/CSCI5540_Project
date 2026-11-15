import os
from quantizer.awq_core import run_awq
from quantizer.hqq_core import run_hqq
# Later, you can import new methods here:
# from quantizer.gptq_core import run_gptq
# from quantizer.spqr_core import run_spqr

def main():
    print("=== Starting Qwen Quantization Research Pipeline ===")

    model_dir = "./model/"
    model_base = os.path.join(model_dir, "Qwen3.5-0.8B-base")

    # 1. Verify Base Model Exists
    if not os.path.exists(model_base):
        print(f"❌ Error: Base model path '{model_base}' not found! Please download it first.")
        return
    print(f"✅ Base model verified at: {model_base}")

    # 2. Define all quantization tasks in a generic registry configuration
    quantization_pipelines = [
        {
            "name": "AWQ",
            "output_path": os.path.join(model_dir, "Qwen3.5-0.8B-AWQ"),
            "runner_fn": run_awq,
        },
        {
            "name": "HQQ",
            "output_path": os.path.join(model_dir, "Qwen3.5-0.8B-HQQ"),
            "runner_fn": run_hqq,
        },
        # 👉 Easily scale up your research pipeline by adding new methods here:
        # {
        #     "name": "GPTQ",
        #     "output_path": os.path.join(model_dir, "Qwen3.5-0.8B-GPTQ"),
        #     "runner_fn": run_gptq,
        # },
    ]

    # 3. Iterate through registry, check existence, and execute missing ones
    for pipeline in quantization_pipelines:
        name = pipeline["name"]
        out_path = pipeline["output_path"]
        runner_fn = pipeline["runner_fn"]

        if not os.path.exists(out_path):
            print(f"\n-> [{name}] model missing at '{out_path}'. Running quantization pipeline...")
            runner_fn(model_path=model_base, output_dir=out_path)
            print(f"✅ [{name}] artifacts ready at: {out_path}")
        else:
            print(f"\n⏩ Skipping [{name}]: Existing checkpoint found at '{out_path}'.")

    print("\n=== Pipeline Check Finished Successfully ===")

if __name__ == "__main__":
    main()