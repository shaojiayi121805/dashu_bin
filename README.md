# dashu_bin

一个用 C++11 写的任意精度整数（大整数）实验库，核心只需要一个头文件 `dashu_bin.h`。

- **单头文件、无外部依赖**：`#include "dashu_bin.h"` 即可使用，核心不依赖 GMP/Boost 等库。
- **能做什么**：大整数加减乘除、幂模、模逆、GCD/扩展 GCD、十进制/十六进制转换等。
- **附带内容**：GJ-DSL、x86-64 直线 JIT 原型，以及汇编、IR、并行等模块源码、测试与示例。
- **当前状态**：个人实验项目，接口和实现仍在变化，不保证生产可用。

**快速尝试**：

```cpp
#include "dashu_bin.h"
#include <cstdio>

int main() {
    gjbin::BigInt a("123456789012345678901234567890");
    gjbin::BigInt b("98765432109876543210");
    gjbin::BigInt p = gjbin::mul(a, b);
    std::printf("%s\n", p.toDec().c_str());
}
```

```powershell
g++ -O2 -std=c++11 -I . your.cpp -o demo
.\demo.exe
```

更多用法见 [examples/quickstart.cpp](examples/quickstart.cpp)，仓库内容见下表。

## 仓库内容

| 路径 | 说明 |
|---|---|
| `dashu_bin.h` | 主头文件。命名空间 `gjbin`，`BigInt` 使用以 2^64 为底的符号-绝对值表示，不依赖额外库。 |
| `dashu_bin_cuda.cu` | 可选的 CUDA 后端源码，默认不启用。CPU 路径不需要它。 |
| `examples/quickstart.cpp` | 最小用法示例。 |
| `tests/test_basic.cpp` | 不依赖测试框架的基础自检，全部通过返回 0。 |
| `asm/` | x86-64 汇编原语、生成脚本、标量回退与测试/基准源码（GJ-ASM）。 |
| `port/` | 平台适配、策略与进制转换相关头文件及测试源码（GJ-PORT）。 |
| `isa/` | 软件指令集/虚拟机的接口头文件、测试源码与 v0.1 文档（GJ-ISA）。 |
| `jit/` | 模板 JIT 相关头文件、测试与基准源码（GJ-JIT）。 |
| `ir/` | 中间表示头文件、`gjc` 驱动、测试与示例 `.gjir`（GJ-IR；支持 SSA 文本 IR、解析/验证/构建/优化、`limb`/`mem` 类型与扩展测试）。 |
| `hal/` | 硬件抽象层 v0.4 头文件：标量 / base / BMI2+ADX / AVX2 / AVX-512 / IFMA52 / NEON limb 原语、运行期检测与强制切换、与 `gjbin` 的适配、测试与基准源码（GJ-HAL）。 |
| `par/` | 任务图调度、并行 Karatsuba/NTT、IR 适配层，以及 `gj_par_steal.h` 工作窃取线程池扩展与测试（GJ-PAR）。 |
| `hw/` | 硬件模型原型（HW-01~03）：`MFMA2` 指令原语软件模型、RV32IM+GJ 自定义扩展模拟器、周期级流水线模型、RISC-V 基准汇编、MFMA2 Verilog 原型/测试台，以及 `hw/docs/` 中的三份研究备忘。属原型与软件对拍，不是流片或 FPGA 实测。 |
| `gen/` | 将参数化 NTT/公式展开为 GJ-IR 的生成器、扩展测试与性能 harness（GJ-GEN；NTT 支持 `n=2..64`，含固定输入、运行期输入、循环/内存形式及通用公式模板）。 |
| `v10/` | GJ-DSL、GJB 容器、`gjc_v10` 驱动、测试、示例 `.gj` 与打包脚本（GJ v1.0）。DSL 目前只支持不带分支/循环/递归/输入/除法的直线子集。 |
| `p4/` | GJ-DSL P4 运行期与 x86-64 直线 JIT 原型：支持运行期 bigint 参数、函数调用、可重复执行与 Auto/Jit/Interp 模式，含 CLI、测试、示例和 CLI 测试脚本。不含控制流/递归；JIT 未在非 x86-64 平台验证。 |
| `LICENSE` | MIT 许可证。 |

各模块目录只放了源码、测试、示例和少量规格文档，编译产物、备份、日志和临时结果没有放进仓库。

## 主头文件编译与运行

需要支持 C++11 的编译器。以下命令和输出是在 Windows + MinGW-w64 g++ 16.2 上实际运行的结果：

```powershell
g++ -O2 -std=c++11 -I . examples/quickstart.cpp -o quickstart
.\quickstart.exe
```

输出：

```text
a = 123456789012345678901234567890
a (hex) = 18ee90ff6c373e0ee4e3f0ad2
bits of b = 257
divmod exact = yes
(2^64 + 1) / 3 = 6148914691236517205.66666666666666666666666666666666666666666666666667
1/3 + 1/6 = 1/2
powMod nonzero = yes
modInverse ok = yes
a * inv mod m == 1: yes
```

基础自检：

```powershell
g++ -O2 -std=c++11 -I . tests/test_basic.cpp -o test_basic
.\test_basic.exe
```

实测输出：

```text
all basic checks passed (15 checks)
```

## 目前验证到什么程度

- 本次更新对仓库内的 `dashu_bin.h`（1,106,962 字节）重新用 g++ 16.2（C++11，`-O2`）编译并运行了 `examples/quickstart.cpp` 和 `tests/test_basic.cpp`，均通过。
- `p4/gj_dsl_runtime.h` 已同步到最新版本。`p4/gj_p4_test.cpp` 在 g++ 16.2（C++17，`-O2`）下编译运行通过，输出为 `P4 runtime tests: checks=214 fails=0`；重新编译的 `gjr_p4.cpp` 运行 `p4/gj_p4_cli_test.ps1`，输出为 `P4 CLI tests: checks=42 fails=0`。本次没有复跑 `gjr_p4.cpp` 的性能基准。
- `gen/` 三个测试/基准在 g++ 16.2（C++17，`-O2`）下通过：`gj_gen_test.cpp` 输出 `GJ_GEN_TEST OK checks=1652 fails=0`，`gj_gen_ext_test.cpp` 输出 `GJ_GEN_EXT_TEST checks=18 fails=0`，`gj_gen_harness.cpp` 输出 `GJ_GEN_HARNESS checks=69 fails=0`。
- `ir/` 测试通过：`gj_ir_test.cpp` 输出 `GJ_IR_V03 OK fails=0 checks=160`，`gj_ir_ext_test.cpp` 输出 `IR_EXT_TEST checks=84 fails=0`。
- `hal/gj_hal_test.cpp` 在禁用可选 GMP 对照、链接 `asm/gj_asm_x86_64.S` 的条件下编译运行通过，输出 `GJ_HAL_V04 OK fails=0 checks=1832 auto=avx2`；本机没有 AVX-512 IFMA 与 NEON，相关后端明确报告 unavailable，未做伪测。
- `par/gj_par_ext_test.cpp`（工作窃取线程池与 SIMD 扩展）在 g++ 16.2（C++17，`-O2`）下运行通过，输出 `STEAL_TEST fails=0 tasks=1000`。
- `isa/` 测试通过：`gj_isa_test.cpp` 输出 `GJ-ISA ALL OK fails=0`，`gj_isa_v02_test.cpp` 输出 `GJ_ISA_V02 OK fails=0 cases=160`。
- `hw/` 软件模型测试在 g++ 16.2（C++17，`-O2`）下通过：`hw_sim_test.cpp` 输出 `hw_sim checks=25459 fails=0`，`riscv_ext_sim_test.cpp` 输出 `RISCV_EXT_TEST fails=0 checks=160015`，`hw02_cycle_test.cpp` 与 `hw02_cycle_sim_test.cpp` 均输出 `fails=0`。`riscv_perf.cpp` 需要先用 RISC-V 工具链生成 `riscv_bin/*.elf`，本次未运行；Verilog 测试台需要 iverilog，本次未做 RTL 仿真。
- `dashu_bin_cuda.cu` 本次用 CUDA 13.4 的 `nvcc -c -O2 -std=c++17 -arch=sm_120` 编译成目标文件成功；尚未做链接和 GPU 运行验证，因此 GPU 路径是否可用没有确认。
- `asm/`、`port/`、`jit/`、`v10/` 等其余目录是开发阶段整理的源码快照；除上面写明的测试外，本次没有逐项单独复跑，因此不在这里给出统一的“已全部通过”结论。
- 本次更新没有做整体性能对比；仓库不提供“全面超过某库”之类的性能结论。部分模块文档中的数字只是开发阶段特定平台、特定规模下的记录。
- `dashu_bin.h` 中部分中文注释存在历史编码混杂（乱码），源码未改写，不影响本次编译运行。

这是一个AI项目，不保证可用性，仅供学习和试验使用。

## 声明
全AI制作!!!
