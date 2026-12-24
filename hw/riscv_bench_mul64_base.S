# RV32IM baseline: 64x64 -> 128 multiply loop (1000 iterations), handwritten 2x2 schoolbook.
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
loop_mul64_base:
    mul  x6, x10, x12     # p0lo
    mulhu x7, x10, x12    # p0hi
    mul  x8, x10, x13     # p1lo
    mulhu x9, x10, x13    # p1hi
    mul  x14, x11, x12    # p2lo
    mulhu x15, x11, x12   # p2hi
    mul  x16, x11, x13    # p3lo
    mulhu x17, x11, x13   # p3hi
    add  x18, x7, x8      # s = p0hi + p1lo
    sltu x19, x18, x7     # c0
    add  x20, x18, x14    # z1 = s + p2lo
    sltu x21, x20, x18    # c1
    add  x22, x19, x21    # cc
    add  x23, x16, x9     # t1 = p3lo + p1hi
    sltu x24, x23, x16    # c2
    add  x25, x23, x15    # t2 = t1 + p2hi
    sltu x26, x25, x23    # c3
    add  x27, x25, x22    # z2 = t2 + cc
    sltu x28, x27, x25    # c4
    add  x29, x24, x26
    add  x29, x29, x28    # cz
    add  x30, x17, x29    # z3 = p3hi + cz
    addi x5, x5, -1
    bne  x5, x0, loop_mul64_base
    sw   x6, 0(x1)        # z0
    sw   x20, 4(x1)       # z1
    sw   x27, 8(x1)       # z2
    sw   x30, 12(x1)      # z3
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