# dashu

`dashu.h` 是一个面向大整数与密码学计算的 **header-only C++11** 库（命名空间 `gjbin`），核心为 64 位二进制 limb（base 2^64），无符号绝对值 + 符号位。CPU 路径不依赖 GMP 或其他第三方库；CUDA 加速为可选后端，默认关闭。

## 特性

- 大整数四则运算、比较、位移、十进制/十六进制转换
- Karatsuba / Toom-3 / 三素数 NTT 乘法与平方，x86-64 手写汇编内核（`mulx` + `adcx` + `adox`）
- Burnikel–Ziegler 分治除法、Knuth 除法、取模
- 整数开方 `Isqrt`（分治 Karatsuba 平方根）
- Montgomery 模幂、扩展欧几里得、模逆、GCD、Miller–Rabin 素性判定、素数生成
- 中缀表达式求值：`Eval`（整数）、`EvalStr`（小数）、`EvalFrac`（分数）
- 可选 CUDA NTT 后端（**CUDA Toolkit 需自行安装**，仓库不包含 CUDA 本体/运行库）
- GPU 功能仅通过编译宏和运行时开关控制，默认不启用、不砍功能

## 目录结构

```text
.
├── dashu.h              # 唯一活动头文件（UTF-8）
├── build_gpu.bat            # Windows: 用 nvcc 构建 CUDA 后端
├── build_gpu.sh             # Linux/macOS: 用 nvcc 构建 CUDA 共享库
├── cuda/
│   └── dashu_cuda.cu    # CUDA 后端源码（需自行安装 CUDA Toolkit）
├── docs/
│   ├── 调用方法报告.md
│   └── 函数参考手册.md
├── examples/
│   └── quickstart.cpp
├── tests/                   # 正确性测试与 GMP 对照基准源码
└── .gitignore / .gitattributes
```

## 快速开始（仅 CPU，零外部依赖）

```bash
g++ -O2 -std=c++11 -I. examples/quickstart.cpp -o quickstart
./quickstart
```

最小用法：

```cpp
#include <cstdio>
#include "dashu.h"
using namespace gjbin;

int main() {
    BigInt a(std::string("12345678901234567890"));
    BigInt b(std::string("9876543210"));
    printf("%s\n", mul(a, b).toDec().c_str());
    printf("%s\n", Isqrt(a).toDec().c_str());
    printf("%s\n", Eval("2^100 + 1").toDec().c_str());
}
```

更多 API 见 `docs/函数参考手册.md` 与 `docs/调用方法报告.md`。

## 可选：CUDA 加速

CUDA 部分只提供源码与构建脚本，**不包含 CUDA Toolkit、驱动或运行库**。请先自行安装 NVIDIA CUDA Toolkit，并确保 `nvcc` 在 `PATH` 中：

<https://developer.nvidia.com/cuda-downloads>

构建后端（Windows，建议在 "x64 Native Tools Command Prompt for VS" 中运行，或先执行 `call vcvars64.bat`）：

```bat
build_gpu.bat
```

Linux / macOS：

```bash
bash build_gpu.sh
```

编译启用 GPU 能力的程序（Windows 示例）：

```bash
g++ -O2 -std=c++11 -DGJBIN_ENABLE_CUDA=1 your.cpp dashu_cuda.dll -o your.exe
```

运行时开关默认关闭：

```cpp
#define GJBIN_ENABLE_CUDA 1
#include "dashu.h"

gjbin::Gpu::Enable();        // 开启自动分流（达到阈值的大数乘法/平方才走 GPU）
gjbin::Gpu::Disable();       // 随时关闭，回到 CPU
gjbin::Gpu::Available();     // 检测可用 GPU
```

CUDA 后端使用 3 素数 NTT 卷积；无 GPU、显存不足或规模超限时自动回退 CPU。

## 测试

纯 CPU 正确性测试（示例）：

```bash
g++ -O2 -std=c++11 -I. tests/t_multest.cpp -o t_multest && ./t_multest
g++ -O2 -std=c++11 -I. tests/t_sqr.cpp -o t_sqr && ./t_sqr
g++ -O2 -std=c++11 -I. tests/t_sqrtnew.cpp -o t_sqrtnew && ./t_sqrtnew
g++ -O2 -std=c++11 -I. tests/t_sqrtbig.cpp -o t_sqrtbig && ./t_sqrtbig
```

带 GMP 对照的测试/基准需要本机安装 GMP 开发库（`-lgmp`），例如：

```bash
g++ -O2 -std=c++11 -I. tests/bench_round_final.cpp -lgmp -o bench_round_final
./bench_round_final
```

## 实测说明

`docs/调用方法报告.md` 保留了开发期同场对照 GMP 的实测记录。当前版本在测试环境中：

- 加法、减法、乘法、除法、取模均已超过同场 GMP；
- 整数开方在 10000 / 20000 / 50000 位十进制规模超过同场 GMP；
- **2000 位小规模整数开方仍比 GMP 慢约 1.36~1.40 倍**（未超过，报告中已如实列出）。

性能随 CPU、编译器版本、线程调度与 GMP 构建方式变化，请以自己的同场实测为准。

## 说明

- `dashu.h` 为仓库唯一活动版本；旧版 `dashu.h` / `dashu_v6` 等未随仓库发布。
- 仓库已清理开发期的本机路径、备份路径、用户名与编译产物；仅保留源码、文档、示例与测试。
- GPU 功能仅由 `GJBIN_ENABLE_CUDA` 与运行时 `Gpu::Enable()/Disable()` 控制；不启用时与纯 CPU 行为一致。