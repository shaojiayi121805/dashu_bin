# RV32IM baseline: 64-bit MAC loop, 2000 iterations of acc += (u64)(u32 a)*(u32 b) mod 2^64.
# Memory layout: 0x20000 result[4], 0x20010 a_lo, 0x20014 a_hi, 0x20018 b_lo, 0x2001c b_hi, 0x20020 acc_lo, 0x20024 acc_hi.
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
loop_mac_base:
    mul  x6, x10, x11
    mulhu x7, x10, x11
    add  x14, x14, x6
    sltu x8, x14, x6
    add  x15, x15, x7
    add  x15, x15, x8
    addi x5, x5, -1
    bne  x5, x0, loop_mac_base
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