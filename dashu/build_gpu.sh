#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v nvcc >/dev/null 2>&1; then
  echo "[ERROR] nvcc not found. Install NVIDIA CUDA Toolkit and add bin to PATH."
  echo "Download: https://developer.nvidia.com/cuda-downloads"
  exit 1
fi
echo "[1/2] Building dashu_cuda.so with nvcc ..."
nvcc -O3 -arch=native -shared -Xcompiler "-O2" cuda/dashu_cuda.cu -o dashu_cuda.so
echo "[2/2] Done: dashu_cuda.so"
