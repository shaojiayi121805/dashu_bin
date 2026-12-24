# GJ extension: 64-bit MAC loop, one gj.mfma per iteration (same layout/iterations as baseline).
#include "gj_riscv_ext_asm.h"
    .option norvc
    .text
    .globl _start
_start:
    lui  x1, 0x20
    lw   x10, 16(x1)      # a
    lw   x11, 24(x1)      # b
    lw   x14, 32(x1)      # acc_lo
    lw   x15, 36(x1)      # acc_hi
    li   x5, 2000
loop_mac_gj:
    GJ_MFMA(x14, x10, x11)
    addi x5, x5, -1
    bne  x5, x0, loop_mac_gj
    sw   x14, 0(x1)
    sw   x15, 4(x1)
    ecall
    .data
    .align 4
result:  .space 16
a_lo:    .word 0x89abcdef
a_hi:    .word 0x01234567
b_lo:    .word 0x12345678
b_hi:    .word 0xfedcba98
acc_lo:  .word 0x11111111
acc_hi:  .word 0x22222222