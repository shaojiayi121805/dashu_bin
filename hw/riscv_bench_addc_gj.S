# GJ extension: 64-bit accumulate of 32-bit a using gj.addc (one addc + one add).
#include "gj_riscv_ext_asm.h"
    .option norvc
    .text
    .globl _start
_start:
    lui  x1, 0x20
    lw   x10, 16(x1)      # a
    lw   x14, 32(x1)      # acc_lo
    lw   x12, 36(x1)      # acc_hi
    li   x5, 2000
loop_addc_gj:
    GJ_ADDC(x14, x14, x10)  # x14 = lo, x15 = carry
    add  x12, x12, x15
    addi x5, x5, -1
    bne  x5, x0, loop_addc_gj
    sw   x14, 0(x1)
    sw   x12, 4(x1)
    ecall
    .data
    .align 4
result:  .space 16
a_lo:    .word 0xfffffff0
a_hi:    .word 0x01234567
b_lo:    .word 0x12345678
b_hi:    .word 0xfedcba98
acc_lo:  .word 0x11111111
acc_hi:  .word 0x22222222