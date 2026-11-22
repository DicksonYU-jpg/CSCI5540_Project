import os
from quantizer.awq_core import run_awq
from quantizer.hqq_core import run_hqq
from quantizer.gptq_core import run_gptq
from quantizer.quarot_core import run_quarot
from quantizer.spinquant_core import run_spinquant
from quantizer.flatquant_core import run_flatquant
from quantizer.common import check_output_directory, is_complete_simulation


QUANTIZATION_METHODS = {
    "AWQ": run_awq,
    "HQQ": run_hqq,
    "GPTQ": run_gptq,
    "QuaRot": run_quarot,
    "SpinQuant": run_spinquant,
    "FlatQuant": run_flatquant,
}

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
        {"name": name, "output_path": os.path.join(model_dir, f"Qwen3.5-0.8B-{name}"),
         "runner_fn": runner}
        for name, runner in QUANTIZATION_METHODS.items()
    ]

    # 3. Iterate through registry, check existence, and execute missing ones
    for pipeline in quantization_pipelines:
        name = pipeline["name"]
        out_path = pipeline["output_path"]
        runner_fn = pipeline["runner_fn"]

        # HQQ keeps its legacy output format; the other runners publish metadata.
        complete = (os.path.exists(out_path) if name == "HQQ"
                    else is_complete_simulation(out_path, name))
        if not complete:
            check_output_directory(out_path)
            print(f"\n-> [{name}] model missing at '{out_path}'. Running quantization pipeline...")
            runner_fn(model_path=model_base, output_dir=out_path)
            print(f"✅ [{name}] artifacts ready at: {out_path}")
        else:
            print(f"\n⏩ Skipping [{name}]: Existing checkpoint found at '{out_path}'.")

    print("\n=== Pipeline Check Finished Successfully ===")

if __name__ == "__main__":
    main()
