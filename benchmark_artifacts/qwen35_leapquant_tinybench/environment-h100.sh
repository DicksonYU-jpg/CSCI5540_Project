#!/usr/bin/env bash
export EXPECTED_GPU=H100
export HF_HOME="$PWD/cache/huggingface"
export XDG_CACHE_HOME="$PWD/cache"
# Each worker has its own compiler cache; concurrent Triton autotuning/cache
# writes never happen against the exact same pathname.
export TRITON_CACHE_DIR="$PWD/cache/triton/rank-${LEAP_RANK:-host}"
export TORCHINDUCTOR_CACHE_DIR="$PWD/cache/torchinductor"
export CUDA_CACHE_PATH="$PWD/cache/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export FLA_FLASH_QLA=0 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
