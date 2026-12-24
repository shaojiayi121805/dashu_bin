# GJ extension: 64x64 -> 128 multiply loop (1000 iterations) using 4 gj.mfma + 6 gj.addc.
#include "gj_riscv_ext_asm.h"
    .option norvc
    .text
    .globl _start
_start:
    lui  x1, 0x20
    lw   x10, 16(x1)      # a_lo
    lw   x11, 20(x1)      # a_hi
    lw   x12, 24(x1)      # b_lo
    lw   x13, 28(x1)      # b_hi
    li   x5, 1000
loop_mul64_gj:
    sub  x6, x6, x6
    sub  x7, x7, x7
    sub  x8, x8, x8
    sub  x9, x9, x9
    sub  x14, x14, x14
    sub  x15, x15, x15
    sub  x16, x16, x16
    sub  x17, x17, x17
    GJ_MFMA(x6, x10, x12)    # x6:x7   = p0 = a0*b0
    GJ_MFMA(x8, x10, x13)    # x8:x9   = p1 = a0*b1
    GJ_MFMA(x14, x11, x12)   # x14:x15 = p2 = a1*b0
    GJ_MFMA(x16, x11, x13)   # x16:x17 = p3 = a1*b1
    GJ_ADDC(x18, x7, x8)     # s = p0hi + p1lo, carry -> x19
    GJ_ADDC(x20, x18, x14)   # z1 = s + p2lo, carry -> x21
    add  x22, x19, x21       # cc
    GJ_ADDC(x24, x16, x9)    # t1 = p3lo + p1hi, carry -> x25
    GJ_ADDC(x26, x24, x15)   # t2 = t1 + p2hi, carry -> x27
    GJ_ADDC(x28, x26, x22)   # z2 = t2 + cc, carry -> x29
    add  x23, x25, x27
    add  x23, x23, x29       # cz
    add  x30, x17, x23       # z3 = p3hi + cz
    addi x5, x5, -1
    bne  x5, x0, loop_mul64_gj
    sw   x6, 0(x1)           # z0
    sw   x20, 4(x1)          # z1
    sw   x28, 8(x1)          # z2
    sw   x30, 12(x1)         # z3
    ecall
    .data
    .align 4
result:  .space 16
a_lo:    .word 0x89abcdef
a_hi:    .word 0x01234567
b_lo:    .word 0xfedcba98
b_hi:    .word 0x76543210
acc_lo:  .word 0
acc_hi:  .word 0