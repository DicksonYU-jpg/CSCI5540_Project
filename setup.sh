#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

ENV_NAME="qwen-quant-env"

echo "=== Step 1: Creating Python Virtual Environment ($ENV_NAME) ==="
python3 -m venv $ENV_NAME
source $ENV_NAME/bin/activate

echo "=== Step 2: Upgrading pip and setting up build tools ==="
pip install --upgrade pip setuptools wheel

echo "=== Step 3: Installing Requirements from requirements.txt ==="
pip install -r requirements.txt

echo "=== Step 4: Configuring Hugging Face Authentication ==="
if [ -z "$HF_TOKEN" ]; then
  echo "Notice: HF_TOKEN environment variable is not explicitly exported."
  echo "Please complete the interactive login prompt below:"
  huggingface-cli login
else
  echo "Found HF_TOKEN environment variable. Authenticating automatically..."
  huggingface-cli login --token $HF_TOKEN
fi

echo "===================================================="
echo " Setup Complete! Your environment is ready."
echo " To activate it later, run: source $ENV_NAME/bin/activate"
echo "===================================================="
