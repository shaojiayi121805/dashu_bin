# GJ-ISA v0.1 专属指令集规格与原型

面向 `D:\练习\dashu_v6\dashu_bin.h` 的软件指令集原型（未修改生产头）。
实现文件：`gj_isa.h`（编码器/解码器/文本汇编器/参考 VM），自测：`gj_isa_test.cpp`。

> 定位说明：v0.1 是**可运行、可对拍的库级字节码 ISA**，先把寄存器模型、编码、语义和 BigInt 通路固定下来；
> 现有生产头里的 `mul`/`gcd`/`egcd`/`modInverse`/`powMod`/`nextPrime` 已可直接被 `B*` 指令调用。
> 专用低位汇编（`gjbin_mul_1`/`addmul1u`/`submul_ret`/r6 融合 `lehmer2_eq`）与并行/NTT/Lehmer 指令是 v0.2 绑定项，本文明确标为“未实现/预留”，不冒充已有。

## 1. 机器模型

- **指令字长**：64 位定长，小端位序：
  `[7:0] opcode | [15:8] x0 | [23:16] x1 | [31:24] x2 | [39:32] x3 | [47:40] x4 | [63:48] imm16`
- **立即数/池**：`imm16` 为 16 位；大整数十进制串进字符串池，64 位标量进常量池，跳转目标为指令地址（上限 65535）。
- **三域寄存器**（各 16 个，编号 0..15）：
  - `s0..s15`：64 位无符号标量；
  - `m0..m15`：二进制 limb 缓冲，base 2^64 小端，规范化为去掉高位 0 limb（0 为空向量）；
  - `b0..b15`：库的 `gjbin::BigInt` 对象。
- **标志位**：`ZF`（结果为零/比较相等）、`CF`（进位/借位/比较小于）、`OK`（最近一次带状态操作是否成功）、`halted`。
- **文本汇编语法**：每条指令一行；`;` 起注释；标签 `name:` 可单独成行或放在指令前；寄存器写作 `sN`/`mN`/`bN`；十进制或 `0x` 立即数；`bld` 的字符串用双引号。
- **示例**：
  ```asm
  start:
    ldi s0, 123456789
    ldi s1, 987654321
    mul s2, s0, s1
    outs s2
    bld b0, "123456789012345678901234567890"
    bld b1, "98765432109876543210"
    bmul b2, b0, b1
    outb b2
    halt
  ```

## 2. 完整指令表（v0.1 已实现）

### 2.1 控制与 I/O

| Opcode | 助记符 | 操作数 (x0,x1,x2,x3,x4) | 语义 |
|---|---|---|---|
| 0x00 | `nop` | — | 空操作 |
| 0x01 | `halt` | — | 停机 |
| 0x02 | `mov` | sD,sA | 标量复制 |
| 0x03 | `ldi` | sD, imm=常量池下标 | 装载 64 位标量常量 |
| 0x04 | `jmp` | imm=目标 | 无条件跳转 |
| 0x05 | `jz` | imm | ZF=1 跳转 |
| 0x06 | `jnz` | imm | ZF=0 跳转 |
| 0x07 | `jc` | imm | CF=1 跳转 |
| 0x08 | `jnc` | imm | CF=0 跳转 |
| 0x09 | `jok` | imm | OK=1 跳转 |
| 0x0A | `jno` | imm | OK=0 跳转 |
| 0x0B | `cmp` | sA,sB | 设置 ZF=(A==B)、CF=(A<B) |
| 0x0C | `outs` | sA | 输出无符号十进制标量（每项一行） |
| 0x0D | `outb` | bA | 输出 `BigInt::toDec()` |

### 2.2 标量 64 位运算

| Opcode | 助记符 | 操作数 | 语义 / 标志 |
|---|---|---|---|
| 0x10 | `add` | sD,sA,sB | D=A+B；CF=无符号溢出；ZF=(D==0) |
| 0x11 | `sub` | sD,sA,sB | D=A-B；CF=(A<B)；ZF=(D==0) |
| 0x12 | `mul` | sD,sA,sB | D=低64位(A*B)；CF=高64位非0；ZF=(D==0) |
| 0x13 | `mulhi` | sD,sA,sB | D=高64位(A*B)；ZF=(D==0) |
| 0x14 | `muladd` | sD,sA,sB,sC | D=低64位(A*B+C)；CF=结果超出64位；ZF=(D==0) |
| 0x15 | `udivmod` | sQ,sR,sA,sB | Q=A/B，R=A%B；除零时 Q=R=0、OK=0、ZF=1 |
| 0x16 | `shl` | sD,sA,sB | D=A<<(B&63)；ZF=(D==0) |
| 0x17 | `shr` | sD,sA,sB | D=A>>(B&63)；ZF=(D==0) |
| 0x18 | `bitlen` | sD,sA | D=标量有效位长（0→0） |
| 0x19 | `ctz` | sD,sA | D=尾随零数（0→64） |

### 2.3 二进制 limb 缓冲运算（`m` 域）

| Opcode | 助记符 | 操作数 | 语义 / 标志 |
|---|---|---|---|
| 0x20 | `mzero` | mD | 清空为 0（空向量） |
| 0x21 | `mset` | mD,sA | 设为单 limb 标量 A（A=0 时为空） |
| 0x22 | `mcopy` | mD,mA | 复制 |
| 0x23 | `madd` | mD,mA,mB | D=A+B；CF=最高位进位 |
| 0x24 | `msub` | mD,mA,mB | D=A-B（借位时按 2^(64·maxlen) 截断存储）；OK=!(A<B)，CF=借位 |
| 0x25 | `mmul1` | mD,mA,sB | D=A×B（标量乘 limb 向量） |
| 0x26 | `maddmul1` | mD,mA,mB,sC | D=A+B×C；CF=最高位进位 |
| 0x27 | `msubmul1` | mD,mA,mB,sC | D=A-B×C；OK=!(A<B×C)，CF=借位 |
| 0x28 | `mshl` | mD,mA,sB | D=A<<B（任意位数，不取模） |
| 0x29 | `mshr` | mD,mA,sB | D=A>>B（任意位数） |
| 0x2A | `mbitlen` | sD,mA | D=limb 向量有效位长（0→0） |
| 0x2B | `mgetbit` | sD,mA,sB | D=(A>>B)&1；越界为 0 |
| 0x2C | `mcmp` | sD,mA,mB | D=无符号比较结果（-1/0/1，按 u64 存储） |
| 0x2D | `mlow` | sD,mA | D=最低 limb（空向量为 0） |

### 2.4 BigInt 库指令（`b` 域，直接调用生产库）

| Opcode | 助记符 | 操作数 | 语义 / 标志 |
|---|---|---|---|
| 0x30 | `bld` | bD, imm=字符串池下标 | 由十进制字符串构造 `BigInt` |
| 0x31 | `bmov` | bD,bA | 复制 |
| 0x32 | `badd` | bD,bA,bB | `gjbin::add` |
| 0x33 | `bsub` | bD,bA,bB | `gjbin::sub` |
| 0x34 | `bmul` | bD,bA,bB | `gjbin::mul`（大操作数自动走库内 Toom/NTT 及并行路径） |
| 0x35 | `bdiv` | bD,bA,bB | `gjbin::div` |
| 0x36 | `bmod` | bD,bA,bB | `gjbin::mod` |
| 0x37 | `bdivmod` | bQ,bR,bA,bB | `gjbin::divmod` |
| 0x38 | `bgcd` | bD,bA,bB | `gjbin::gcd`（Lehmer 路径） |
| 0x39 | `begcd` | bG,bX,bY,bA,bB | `gjbin::egcd(A,B,X,Y)`，结果 G |
| 0x3A | `bmodinv` | bInv,bA,bM | `gjbin::modInverse`；OK/ZF=成功 |
| 0x3B | `bpowmod` | bR,bA,bE,bM | `gjbin::powMod` |
| 0x3C | `bisprime` | sD,bA | `gjbin::isProbablePrime(A,25)` → 0/1 |
| 0x3D | `bnextprime` | bD,bA | `gjbin::nextPrime` |

## 3. 已实现的验证（本机，2026-12-21）

命令：
```
g++ -O2 -std=c++14 -I.. gj_isa_test.cpp -o _gj_isa_test.exe
.\_gj_isa_test.exe
```
结果：`GJ-ISA ALL OK fails=0`（原始输出在 `_gj_isa_test_run.txt`）。覆盖：

1. **编码往返**：34 条 + 27 条指令逐条 `encode`→`decode` 位域一致。
2. **标量/limb**：`mul/mulhi/udivmod`；构造 `m0=5·2^64+7`，经 `mshl/madd/mmul1/maddmul1/msubmul1/mbitlen/mshr/mgetbit/mcmp` 验证输出 `68,15,35,18446744073709551595,1`，limb 为 `[7,5]` 与 `[21,15]`，借位标志正确。
3. **跳转循环**：10! 输出 `3628800`。
4. **BigInt**：`badd/bmul/bgcd/begcd` 并用 `a·x+b·y` 反验（输出与宿主 `gjbin` 计算逐项一致），`bmodinv(3,17)=6`，`bpowmod(3,10,17)=8`，`bisprime(1000000007)=1`，`bnextprime(1000000007)=1000000009`。

## 4. 明确未实现 / 边界

- 目前只有**内存中的文本汇编器**，没有 `.gjb` 二进制文件读写；`imm16` 限制代码/池各 ≤65535。
- `m` 指令是**语义参考实现**（C++ 循环），还没有下沉到库的 `gjbin_add_n`/`gjbin_mul_1`/`gjbin_addmul1u`/`gjbin_submul_ret`/r6 `gjbin_lehmer2_eq/add_eq`。
- 没有独立的并行/NTT/CRT/Lehmer 指令；`B*` 指令走生产库现有函数，因此大数乘法会自动使用库内并行（这是库自带的，不是本原型新增的）。
- 未改 `dashu_bin.h` production header；无性能宣称，本版本目标是“指令集定义 + 可执行语义 + 正确性对拍”。

## 5. v0.2 预留扩展方向（未实现，不占已实现 opcode）

| 预留 Opcode | 计划助记符 | 计划语义 |
|---|---|---|
| 0x40 | `bnmul` | 直接调用 NTT 路径（绕过通用分派） |
| 0x41 | `btoom3` | 直接调用 Toom-3 任务路径 |
| 0x42 | `bcrt3` | 3 模数 CRT 重组（对应 `todec_5k` 的 I/O 加速器） |
| 0x43 | `blehstep` | Lehmer 窗口一步，对应 r6 融合 `lehmer2_eq/add_eq` |
| 0x44 | `bpar` | 并行域标记 / `GJ_NTT::cpuParFor` 派发 |
| 0x45 | `blowaddmul` | 直接绑定 `gjbin_addmul1u` / `gjbin_submul_ret` |
| 0x46 | `bstat` | 读取步骤计数/系数更新/乘加次数计数 |

接口约定：`v0.2` 只新增 opcode，不改动 v0.1 已有编码与寄存器布局；所有扩展指令保持“显式绑定库实现，失败回退通用路径”的规则。