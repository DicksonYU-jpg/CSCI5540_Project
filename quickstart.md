# 1. Install the system venv package (Ubuntu/Debian)
```
sudo apt update && sudo apt install python3-venv -y
```

# 2. Create and activate the virtual environment
```
python3 -m venv qwen-quant-env
source qwen-quant-env/bin/activate
```

# 3. Upgrade packaging tools
```
pip install --upgrade pip setuptools wheel
```

# 4. Install project requirements (excluding evaluation harness for now)
```
pip install -r requirements.txt
```

# 5. Load the base model and create quantization models
```
python loader.py
python main.py
```

# 6. Evaluation
### Understanding the "Weight Check" Metric

In our custom quantization pipeline (AWQ and HQQ), we utilize **simulated (fake) quantization**. This means that weights are mathematically rounded into discrete 4-bit integer bins and then dequantized back to `bfloat16` space so standard PyTorch and Hugging Face runtimes can execute them without requiring custom C++/CUDA hardware kernels. 

Because the files are stored as 16-bit floats on disk, file size alone cannot prove your quantization logic worked. To solve this, the evaluation pipeline includes an automated **Weight Check** diagnostic.

#### How It Works
* **Cardinality Inspection:** The script samples a linear layer (e.g., inside self-attention or MLP blocks) and counts the number of unique floating-point values (`torch.unique`) present in the weight tensor.
* **Continuous vs. Discretized:**
  * **Base Models:** Exhibit high cardinality (typically **4,000+ unique values**), representing continuous high-precision FP16/BF16 distributions.
  * **Quantized Models:** Show restricted cardinality (significantly lower unique value counts), mathematically confirming that your grid-rounding and scaling functions successfully mapped weights into discrete quantization bins.
```
python evaluator.py
```
