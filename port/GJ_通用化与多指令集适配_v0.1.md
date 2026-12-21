# GJ 通用化与多指令集适配方案 v0.1

日期：2026-12-21  
配套原型：`gj_port.h`（CPU 特性探测 + 运行时后端分派）、`gj_port_test.cpp`、`_gj_port_test_run.txt`  
范围：让 `dashu_bin.h` 不再绑定“当前这台 i5-12600KF / Windows x64 / GCC / AVX2”的条件；不同机器能编译、能跑、并且尽量跑在各自的硬件强项上。生产头本轮未改，原型用于把分派骨架和验证方法先固定下来。

## 1. 现状核查：哪些地方目前是“专机特化”

以下是当前 `dashu_bin.h`（r6，944558 字节）里实际存在的专机假设：

1. **全局 ISA 门槛（最危险）**
   - 约 48–54 行、7677–7686 行：`#pragma GCC target("avx2,bmi,bmi2,tune=alderlake")` 或 `"avx2,bmi,bmi2"`。
   - 这是**整个翻译单元**级别的目标指令集；只要宿主编译器吃这条 pragma，生成的基线代码就可能带 AVX2/BMI2。没有 AVX2 的 x86 机器可能在进入任何运行时分派之前就因非法指令崩溃。
2. **AVX2 内核无运行时检查**
   - `gjbin_add_n_fast` / `gjbin_sub_n_fast`（约 7851–7864 行）：`n >= GJBIN_AVX2_MIN(256)` 直接调用 `gjbin_add_n_avx2_core` / `gjbin_sub_n_avx2_core`，没有 CPUID/OSXSAVE 判断。
   - `gjbin_shl_bits_avx2_core` / `gjbin_shr_bits_avx2_core` 调用点（约 8473、8503 行）也只有 `#if defined(__x86_64__) && defined(__GNUC__)` 编译期保护，没有运行期 CPU 检查。
   - 结论：当前在 AVX2 机器上正确且快，但在 AVX1/SSE2-only 机器上不安全。
3. **Windows x64 + GNU 专属低层路径**
   - `gjallocTebGet/Set`（约 7577–7595 行）：硬编码 `gs:0x1480` Windows TEB TLS 槽位。
   - 多处 `#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)` 的汇编/内联函数（约 14878–18610、19729、19955、26042、26208 等）。
   - 线程亲和性 `SetThreadAffinityMask`（约 15336、17919 行）是 Windows 专属；其他平台上的同类优化没有对应实现。
4. **并行/内存池的机器假设**
   - `SpinPool` 假设有可用的物理核拓扑与线程优先级 API（Windows 路径）；`GJ_CPU_THREADS` 最多 16、`hardware_concurrency()` 可能为 0；P-core/E-core 混合架构只按固定经验选核。
   - `GjAlloc` 的 TEB 快速路径只覆盖 Windows x64 GCC；Linux/macOS/MSVC/ARM 只能回到通用分配路径（没有对应的 TLS/arena 特化）。
5. **编译器/语言假设**
   - `__attribute__((target(...)))` 是 GCC/Clang 语法；MSVC 不支持函数级 target 属性，需要按 ISA 拆翻译单元；`unsigned __int128` 在 MSVC 上也不可直接用。
   - 非 x86（ARM64、RISC-V、LoongArch）没有任何 SIMD 对应实现；默认只有标量 C++ 路径（正确性可保，但“跑得好”未做）。
6. **已有的好基础**
   - 低层函数大多有 C++ 通用实现作为回退；`ToBase/FromBase` 的十进制分支已有通用路径；线程池使用 `std::thread`；NTT/Toom 调度与 ISA 无关。缺的是**统一的能力标签、运行期分派、各架构对应特化**。

## 2. 设计原则

1. **基线可执行**：公开头文件的默认编译产物必须能在该架构的基线 ISA 上运行（x86-64 基线 = SSE2；ARM64 基线 = NEON 可选但标量总能跑）。禁止在公共头里使用全局 `#pragma GCC target("avx2...")` 或 `-march=native` 式的无条件假设。
2. **能力不是“指令集名字”，而是语义标签**：分派层按能力位选择，而不是到处写 `#ifdef __AVX2__`。
3. **每个特化必须有**：最低回退、对应等级的特化、运行期检查、强制开关、差分测试、性能门槛。
4. **一处选择，全局一致**：CPU 特性只探测一次；线程数/亲和性/分配器选择同样走能力层；可通过环境变量强制，便于测试和排障。
5. **正确性回退是第一等公民**：标量 C++ 是参考实现（oracle），所有 SIMD/汇编版本都必须与它逐位对拍；特化路径只有在基准达到门槛后才启用。

## 3. 分层结构

```
算法/API 层      BigInt, gcd/egcd/modInverse/powMod/isPrime, GJ-ISA VM
     │
内核层            add/sub/mul/shift/bitops/Lehmer/NTT/CRT/素性筛
     │
后端层            scalar ┃ SSE2 ┃ AVX1 ┃ AVX2 ┃ AVX512F/BW/VL/IFMA ┃ NEON ┃ SVE ┃ RVV ...
     │
机器层            CPU 拓扑/亲和性、OS、TLS、分配器、线程池、字长、大小端、编译器
     │
分派层            cpuid/xgetbv 一次探测 → 能力位图 → 函数指针表 / 强制覆盖
```

关键约定：

- **内核层多版本**：每个热点内核写成同一签名的多个实现（如 `gjbin_add_n_scalar / _sse2 / _avx2 / _avx512f`），由分派层选择；不把 ISA 判断散落在算法代码里。
- **一个 ISA 一个翻译单元（或独立 target 函数）**：GCC/Clang 可用 `__attribute__((target("..."))) noinline` 原型；正式库建议拆 `gj_kernel_avx2.cpp` / `gj_kernel_avx512.cpp` 等，避免编译器把高 ISA 指令提升进基线代码。MSVC 按 `/arch:AVX2` 等分文件编译；ARM 用 `__ARM_NEON`/SVE 宏。
- **小操作不强制分派**：小 limb 数直接走标量内联；只有超过 `threshold[op][backend]` 才跳到特化实现，避免函数指针调用和 ISA 切换成本。
- **分派开销**：按函数缓存函数指针（static 初始化一次）；热点循环不逐 limb 查询；对每次调用的大数运算，一次间接调用可忽略。

## 4. 能力标签矩阵（“不止 AVX2”）

至少需要以下能力位，而不是只有 AVX2：

| 类别 | 能力位 | 用途 | 探测方式 |
|---|---|---|---|
| x86 SIMD | `SSE2` / `SSSE3` / `SSE4.2` | 128 位整数基线、pshufb/pclmul | CPUID leaf1/7 + OSXSAVE |
| x86 SIMD | `AVX1` | 256 位浮点位运算（注意：256 位整数加/乘需要 AVX2；AVX1 只对 float/bitwise 类有用） | CPUID + XCR0 YMM |
| x86 SIMD | `AVX2` | 256 位整数加/减/移位/位运算 | CPUID + XCR0 |
| x86 SIMD | `AVX512F` / `BW` / `VL` / `DQ` | 512 位整数向量、掩码比较、移位 | CPUID + XCR0 ZMM/opmask |
| x86 SIMD | `AVX512IFMA` | 52 位移位乘加（可做专用大数乘内核） | CPUID leaf7 |
| x86 标量加速 | `BMI1` / `BMI2` / `ADX` | `tzcnt/lzcnt`、`mulx`、`adcx/adox` 进位链 | CPUID leaf7 |
| x86 标量加速 | `POPCNT` / `LZCNT` | 位长/popcount | CPUID leaf1/扩展 |
| 其他架构 | `ARM_NEON` / `SVE` / `SVE2` / `RV_V` / `LSX` / `LASX` | 各架构的 128/可变长/256 位向量与点积、乘加 | `__ARM_FEATURE_*` / getauxval / vendor CPUID |
| 机器能力 | `HAS_U128`、`LITTLE_ENDIAN`、`POINTER_64`、`UNALIGNED_OK` | 便携算术与内存访问假设 | 编译器/平台宏 |
| OS 能力 | `OS_TEB_TLS`、`OS_PTHREAD_AFFINITY`、`OS_HW_CORES_INFO`、`OS_MEM_ALIGN` | TLS 快路径、绑核、线程池、分配器 | 平台 API 探测 |
| 加速器 | `CUDA` / `HIP` / `METAL` | 大数乘批处理 | 运行时探测；失败自动 CPU 回退 |

### 4.1 指令集与整数内核的对应关系（避免“有 AVX1 就硬套”）

- **按位 AND/OR/XOR**：scalar → SSE2（128）→ AVX1（256 位用 `vxorps` 浮点域）→ AVX2（256 位 `vpxor`）→ AVX512F（512）。
- **64 位 limb 加/减**：scalar → SSE2（`paddq` 128）→ AVX2（`vpaddq` 256）→ AVX512F（`vpaddq` 512 + 掩码比较进位）。AVX1 没有 256 位整数加，**不能**把 AVX2 加内核标成 AVX1；AVX1 机器走 SSE2 + 标量进位链。
- **位级移位**：scalar → SSE2 128 → AVX2 256 → AVX512F 512；AVX1 只提供浮点/位运算基础，不提供 256 位整数移位。
- **单 limb 乘加（mul1/addmul1/submul）**：scalar C++ → x86 BMI2 `mulx` 标量链 → ADX `adcx/adox` 双进位链；AVX512IFMA 使用不同 52-bit 表示，只能作为独立内核，不能混进 64-bit limb 语义。
- **Lehmer/GCD 系数更新**：C++ 参考实现 → Windows x64 GCC 融合汇编（r6 已有 `lehmer2_eq/add_eq`）→ Linux SysV x64 汇编/内建 `_addcarry_u64/_subborrow_u64` 版本 → ARM64 标量/NEON 版本；所有版本同一组随机差分测试。
- **整数乘法的算法特化**：Toom/NTT/CRT 与 ISA 无关；AVX512IFMA/AVX2 只能替换其中的“limb 乘/加”原语，不应复制整套算法。十进制 base10^9 的 CRT/I/O 加速器保持不变，它是表示法层面的胜利，不随 CPU 指令集改变。
- **GJ-ISA**：VM 本身是硬件中立的；后续 JIT/解释器可以把 `m` 域指令绑定到当前选中的后端，而不是把 AVX2 写进 ISA 编码。

## 5. “我们对其他机器也要有对应特化”清单

| 本机（i5-12600KF/Windows x64/GCC）已有或可做 | 其他平台对应特化 | 设计说明 |
|---|---|---|
| 全局 AVX2/BMI2 pragma | SSE2 基线 + 运行时 AVX1/AVX2/AVX512；ARM NEON/SVE；RVV | 先移除全局 pragma；特性按函数/翻译单元隔离 |
| AVX2 `add_n/sub_n/shl/shr` | AVX512 版本；AVX1-only 机走 SSE2+标量；ARM NEON 64 位 lane 版本 | 按“该 ISA 是否真有对应整数指令”建表 |
| Windows TEB `gs:0x1480` 线程缓存 | Linux `__thread`/TLS、macOS TLS、MSVC `__declspec(thread)`、ARM `thread_local`；统一 `thread_local` 回退 | 语义一致，只是命中延迟不同；不能把 TEB 偏移写进公共路径 |
| `SetThreadAffinityMask` 绑物理核 + `THREAD_PRIORITY_HIGHEST` | Linux `sched_setaffinity`/`pthread_setaffinity_np`（尊重 cpuset）；macOS `thread_affinity_policy` 提示；ARM big.LITTLE 优先大核；容器内读可用 CPU 集合 | 无权限/失败时静默退回普通线程池 |
| Windows x64 GCC 内联汇编（Lehmer2、低位内核） | SysV x64 汇编或 `__builtin_addcll`/`_addcarry_u64` 等便携内建；ARM64 `umulh`/`addc` 内联；纯 C++ 回退 | 内建优先可移植，汇编只保留给热点 |
| `SpinPool` 固定 2 worker + 物理核 | 按可用核数/拓扑自适应；ARM 大小核与 Intel P/E 核都用“性能核优先、失败回退全核”；NUMA 机器可选节点内线程 | 核心选择与并行调度分离 |
| `GjAlloc` TEB 快路径 | 每线程 arena/slab（posix_memalign / aligned_alloc / `_aligned_malloc`）；无 TEB 平台用 `thread_local` 空闲链表 | 分配器接口统一，内部按平台特化 |
| 仅 x86_64 GCC `unsigned __int128` | MSVC `_umul128`/`_addcarry_u64`；ARM64 `__uint128_t`；32 位平台用 32×32→64 | 封装 `gj_u128` 与 `mul64x64` 原语 |
| CUDA（可选） | HIP/ROCm、Metal、SYCL 或纯 CPU 回退 | 运行时探测，缺库不得影响编译/运行 |
| 十进制 CRT/I/O 加速 | 不随 CPU 改；作为独立“表示法后端”保留 | base10^9 的 0.168× 是 CRT/I/O 的胜利，不是 SIMD 的 |

## 6. 编译与运行时分派

### 6.1 推荐做法

- 公共 API 头只包含声明和薄分派；基线编译选项保持 `-march=x86-64`（或项目约定基线），**禁止**全局 `#pragma GCC target("avx2,...")`。
- 每个 ISA 后端一个源文件或一组带 `__attribute__((target("..."))) noinline` 的函数；后端函数不内联进基线代码。
- 首次调用时执行一次 `detectCpu()`：CPUID + XGETBV（OSXSAVE + XCR0 检查 YMM/ZMM/opmask 位），结果缓存为常量；非 x86 或非 GCC/Clang 直接只置 `CAP_SCALAR`。
- 函数指针表按“从高到低”排列：`avx512 → avx2 → avx1 → sse2 → scalar`；每个后端声明自己需要的 `need` 能力位。
- 环境变量 `GJ_FORCE_BACKEND=scalar|sse2|avx1|avx2|avx512` 用于测试/排障；**强制不支持的后端时自动回退到可用最高后端**，保证绝不执行非法指令。
- 内部统计/日志：`GJ_PORT_DEBUG=1` 打印选中的后端与能力位；性能基准按后端分别记录，避免“在我机器上快”掩盖其他后端退化。
- 首次使用前不能有任何 AVX 指令：验证方法是 `objdump -d` 检查基线目标文件/可执行文件在进入分派前没有 `ymm/zmm` 指令，并在无 AVX2 的机器或 QEMU CPU 模型上运行。

### 6.2 原型已实现（本轮）

`gj_port.h` 提供了这套骨架的最小可运行版本：

- x86 CPUID + XGETBV 探测：`SSE2 / AVX1 / AVX2 / AVX512F / BMI1 / BMI2 / ADX`；非 x86/非 GCC 只启用标量；
- `GJ_FORCE_BACKEND` 覆盖与安全回退；
- 示例内核 `gjport_xor` 的 5 个版本：`scalar / sse2 / avx1 / avx2 / avx512f`（AVX1 用 `vxorps` 浮点域，AVX512 用 `_mm512_xor_si512`）；
- 本机实测（g++ `-O2 -std=c++14 -mno-avx -mno-avx2` 编译，基线不含 AVX，运行时选 AVX2）：

```
caps: scalar,sse2,avx1,avx2,bmi1,bmi2,adx (x86)
skip backend avx512 (unsupported on this CPU)
ok: backend avx2
ok: backend avx1
ok: backend sse2
ok: backend scalar
auto selected: avx2
perf avx2: 933.39 ns/call, 105.319 GB/s
perf avx1: 1061.04 ns/call, 92.6492 GB/s
perf sse2: 971.705 ns/call, 101.167 GB/s
perf scalar: 1623.46 ns/call, 60.5522 GB/s
GJ-PORT ALL OK fails=0
```

说明：AVX512 版本已通过编译（target 属性），但本机 i5-12600KF 无 AVX512F，运行时按设计跳过、没有执行；这一项需要在支持 AVX512 的机器或 QEMU CPU 模型上补跑差分测试，不能算已在本机验证。

## 7. 落地顺序（建议）

1. **P0 安全化（必须最先）**：去掉/收拢全局 `#pragma GCC target("avx2,bmi,bmi2")`；给现有 AVX2 调用点加 `cpuSupports(CAP_AVX2)` 门控；无 AVX2 时走已有标量/通用实现。这一步只改安全，不改算法。
2. **P1 统一能力层**：把 `gj_port.h` 的 CPUID/XGETBV/force/函数指针表转成库内 `GJ_Cpu` / `GJ_Dispatch`；把 `add_n / sub_n / shl_bits / shr_bits / xor` 等已有 AVX2 内核迁入表；补 SSE2 与 AVX512 版本（按第 4.1 节能力对应）。
3. **P2 机器层可移植**：TEB → `thread_local` 通用路径（Windows TEB 仅作为可选加速）；`SpinPool` 绑核/优先级在 Linux/macOS/ARM 分别实现或静默回退；分配器对齐与线程缓存封装。
4. **P3 其他架构**：ARM64 NEON（64 位 lane 加/减/移位/位运算）、SVE（可变长）、RISC-V RVV、LoongArch LSX/LASX；无 SIMD 的机器保证标量正确性并通过同一差分套件。
5. **P4 测试与 CI**：至少 4 类运行环境：x86-64 基线（禁 AVX/SSE4）、AVX1 或 SSE4-only、AVX2、AVX512；ARM64/NEON；每类都跑 `GJ_FORCE_BACKEND` 全部支持后端 × 随机差分 × 边界长度 × 性能回归。AVX512/ARM 若本机没有，用 QEMU 用户态 CPU 模型或 CI 机器补，不接受“只编译未跑”算完成。

## 8. 风险与边界（如实记录）

- 当前原型只实现了“XOR 示例内核”的多版本分派，尚未改 `dashu_bin.h`，因此不能宣称库现在已经能在 AVX1/AVX512/ARM 上跑得好；已确认的是**现有头文件在无 AVX2 机器上存在因全局 pragma 和无检查 AVX2 调用而非法执行的实际风险**（见第 1 节）。
- AVX512 分支在本机只编译未运行；AVX512 的实现还需按操作确认所需子特性（F/BW/VL/DQ/IFMA），不能只看 `AVX512F` 一个名字。
- 性能收益依机器而异：本原型 XOR 的 AVX1 在这台机器上略慢于 SSE2（可能受频率/实现影响），说明“有更高指令集版本”不等于每个内核都更快；必须按内核、按尺寸设阈值并以实测为准。
- 本次未改生产头，符合先备份、先验证、记录只增不减的约束；后续 P0 改动前会先备份 `dashu_bin.h` 并保留旧版本文件与 SHA256。