#!/usr/bin/env bash
# Rebuild the real RV32IM / RV32IM+GJ ELF benchmarks with the GNU RISC-V
# cross toolchain (riscv64-linux-gnu-gcc), then disassemble the custom ops.
set -euo pipefail
cd "$(dirname "$0")"
CC=${RISCV_CC:-riscv64-linux-gnu-gcc}
OBJDUMP=${RISCV_OBJDUMP:-riscv64-linux-gnu-objdump}
mkdir -p riscv_bin
for k in mac addc mul64; do
  for v in base gj; do
    "$CC" -march=rv32im -mabi=ilp32 -nostdlib -nostartfiles -static -no-pie \
      -Wl,--no-relax -Wl,--build-id=none -T rtl/riscv_test.ld -I. \
      -o "riscv_bin/${k}_${v}.elf" "riscv_bench_${k}_${v}.S"
  done
done
"$OBJDUMP" -d riscv_bin/mul64_gj.elf > riscv_bin/mul64_gj.disasm.txt
"$OBJDUMP" -d riscv_bin/mul64_base.elf > riscv_bin/mul64_base.disasm.txt
ls -l riscv_bin/*.elf