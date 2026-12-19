@echo off
chcp 65001 >nul
cd /d "%~dp0"
where nvcc >nul 2>nul
if errorlevel 1 (
    echo [ERROR] nvcc not found. Install NVIDIA CUDA Toolkit and add its bin directory to PATH.
    echo Download: https://developer.nvidia.com/cuda-downloads
    exit /b 1
)
if not exist "cuda\dashu_cuda.cu" (
    echo [ERROR] cuda\dashu_cuda.cu not found.
    exit /b 1
)
echo [1/2] Building dashu_cuda.dll with nvcc ...
nvcc -O3 -arch=native -shared -Xcompiler "/O2 /wd4819" "cuda\dashu_cuda.cu" -o "dashu_cuda.dll"
if errorlevel 1 (
    echo [ERROR] CUDA build failed.
    exit /b 1
)
echo [2/2] Done: dashu_cuda.dll
