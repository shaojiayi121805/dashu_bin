#!/usr/bin/env python3
# GJ-ASM v0.2 generator: emits x86-64 SysV ABI limb kernels (GAS Intel syntax).
# Target: x86-64 Linux (SysV) and Windows MinGW (functions declared sysv_abi).
import os, sys

OUT = ""
def emit(*lines):
    global OUT
    for line in lines:
        OUT += line + "\n"

def comment(s):
    emit("# " + s)

def func_header(name):
    emit(".globl " + name, ".p2align 5", name + ":")

def emit_add_sub_n(op, name):
    # rdi=r, rsi=a, rdx=b, rcx=n ; returns carry/borrow
    adc = "adc" if op == "add" else "sbb"
    carry_capture = "adc rax, 0"  # rax pre-zeroed; CF -> 0/1
    comment("GJ-ASM core: %s_n  rdi=r rsi=a rdx=b rcx=n -> rax carry/borrow" % op)
    func_header(name)
    emit(
        "mov r10, rcx",
        "and r10, 7",
        "shr rcx, 3",
        "xor eax, eax",          # CF=0, rax=0
        "jrcxz .L%s_remchk" % name,
        ".L%s_chunk:" % name,
    )
    for i in range(8):
        off = "" if i == 0 else "+%d" % (i * 8)
        emit(
            "mov r8, qword ptr [rsi%s]" % off,
            "%s r8, qword ptr [rdx%s]" % (adc, off),
            "mov qword ptr [rdi%s], r8" % off,
        )
    emit(
        "lea rdi, [rdi+64]",
        "lea rsi, [rsi+64]",
        "lea rdx, [rdx+64]",
        "dec rcx",
        "jnz .L%s_chunk" % name,
        ".L%s_remchk:" % name,
        "mov rcx, r10",
        "jrcxz .L%s_done" % name,
        ".L%s_rem:" % name,
        "mov r8, qword ptr [rsi]",
        "%s r8, qword ptr [rdx]" % adc,
        "mov qword ptr [rdi], r8",
        "lea rdi, [rdi+8]",
        "lea rsi, [rsi+8]",
        "lea rdx, [rdx+8]",
        "dec rcx",
        "jnz .L%s_rem" % name,
        ".L%s_done:" % name,
        carry_capture,
        "ret",
    )

def emit_add_sub_nc(op, name):
    # rdi=r, rsi=a, rdx=b, rcx=n, r8=cin ; returns carry/borrow
    adc = "adc" if op == "add" else "sbb"
    comment("GJ-ASM core: %s_nc rdi=r rsi=a rdx=b rcx=n r8=cin -> rax carry/borrow" % op)
    func_header(name)
    emit(
        "mov r10, rcx",
        "and r10, 7",
        "shr rcx, 3",
        "xor eax, eax",
        "bt r8, 0",              # CF = cin (0/1)
        "jrcxz .L%s_remchk" % name,
        ".L%s_chunk:" % name,
    )
    for i in range(8):
        off = "" if i == 0 else "+%d" % (i * 8)
        emit(
            "mov r9, qword ptr [rsi%s]" % off,
            "%s r9, qword ptr [rdx%s]" % (adc, off),
            "mov qword ptr [rdi%s], r9" % off,
        )
    emit(
        "lea rdi, [rdi+64]",
        "lea rsi, [rsi+64]",
        "lea rdx, [rdx+64]",
        "dec rcx",
        "jnz .L%s_chunk" % name,
        ".L%s_remchk:" % name,
        "mov rcx, r10",
        "jrcxz .L%s_done" % name,
        ".L%s_rem:" % name,
        "mov r9, qword ptr [rsi]",
        "%s r9, qword ptr [rdx]" % adc,
        "mov qword ptr [rdi], r9",
        "lea rdi, [rdi+8]",
        "lea rsi, [rsi+8]",
        "lea rdx, [rdx+8]",
        "dec rcx",
        "jnz .L%s_rem" % name,
        ".L%s_done:" % name,
        "adc rax, 0",
        "ret",
    )

def emit_cmp():
    comment("GJ-ASM core: cmp rdi=a rsi=b rdx=n -> eax {-1,0,1}")
    func_header("gjmpn_cmp")
    emit(
        "test rdx, rdx",
        "jz .Lcmp_zero",
        "lea rdi, [rdi+rdx*8-8]",
        "lea rsi, [rsi+rdx*8-8]",
        ".Lcmp_loop:",
        "mov rax, qword ptr [rdi]",
        "mov rcx, qword ptr [rsi]",
        "cmp rax, rcx",
        "jne .Lcmp_diff",
        "lea rdi, [rdi-8]",
        "lea rsi, [rsi-8]",
        "dec rdx",
        "jnz .Lcmp_loop",
        ".Lcmp_zero:",
        "xor eax, eax",
        "ret",
        ".Lcmp_diff:",
        "seta al",
        "movzx eax, al",
        "lea eax, [rax*2-1]",
        "ret",
    )

def emit_mul_1_base():
    comment("GJ-ASM base: mul_1 rdi=r rsi=a rdx=n rcx=c -> rax carry")
    func_header("gjmpn_mul_1_base")
    emit(
        "mov r8, rdx",
        "mov r10, rcx",
        "xor r9d, r9d",
        "test r8, r8",
        "jz .Lmul1b_zero",
        ".Lmul1b_loop:",
        "mov rax, qword ptr [rsi]",
        "mul r10",
        "add rax, r9",
        "adc rdx, 0",
        "mov qword ptr [rdi], rax",
        "mov r9, rdx",
        "lea rsi, [rsi+8]",
        "lea rdi, [rdi+8]",
        "dec r8",
        "jnz .Lmul1b_loop",
        "mov rax, r9",
        "ret",
        ".Lmul1b_zero:",
        "xor eax, eax",
        "ret",
    )

def emit_mul_1_bmi2adx():
    comment("GJ-ASM BMI2+ADX: mul_1 (8-limb unrolled, mulx + single adc carry chain)")
    func_header("gjmpn_mul_1_bmi2adx")
    emit(
        "mov r10, rsi",        # a
        "mov r8, rdx",         # n
        "mov rdx, rcx",        # multiplier (mulx implicit)
        "mov rcx, r8",
        "and r8, 7",           # r8 = rem
        "shr rcx, 3",          # rcx = chunks
        "xor r9d, r9d",        # r9 = previous hi = 0, CF = 0
        "test rcx, rcx",       # CF = 0 (mulx does not touch flags)
        "jz .Lmul1x_initrem",
        ".Lmul1x_chunk:",
    )
    for i in range(8):
        off = "" if i == 0 else "+%d" % (i * 8)
        emit(
            "mulx r11, rax, qword ptr [r10%s]" % off,
            "adc rax, r9",
            "mov qword ptr [rdi%s], rax" % off,
            "mov r9, r11",
        )
    emit(
        "lea r10, [r10+64]",
        "lea rdi, [rdi+64]",
        "lea rcx, [rcx-1]",
        "jrcxz .Lmul1x_afterchunks",
        "jmp .Lmul1x_chunk",
        ".Lmul1x_afterchunks:",
        "mov rcx, r8",
        "jrcxz .Lmul1x_finish",
        "jmp .Lmul1x_rem",
        ".Lmul1x_initrem:",
        "mov rcx, r8",
        "jrcxz .Lmul1x_finish",
        ".Lmul1x_rem:",
        "mulx r11, rax, qword ptr [r10]",
        "adc rax, r9",
        "mov qword ptr [rdi], rax",
        "mov r9, r11",
        "lea r10, [r10+8]",
        "lea rdi, [rdi+8]",
        "lea rcx, [rcx-1]",
        "jrcxz .Lmul1x_finish",
        "jmp .Lmul1x_rem",
        ".Lmul1x_finish:",
        "mov rax, r9",
        "adc rax, 0",
        "ret",
    )

def emit_addmul_1(name, bmi2adx):
    if not bmi2adx:
        comment("GJ-ASM base: addmul_1 rdi=r rsi=a rdx=n rcx=b -> rax carry")
        func_header(name)
        emit(
            "mov r8, rdx",
            "mov r10, rcx",
            "xor r9d, r9d",
            "test r8, r8",
            "jz .L" + name + "_zero",
            ".L" + name + "_loop:",
            "mov rax, qword ptr [rsi]",
            "mul r10",
            "add rax, qword ptr [rdi]",
            "adc rdx, 0",
            "add rax, r9",
            "adc rdx, 0",
            "mov qword ptr [rdi], rax",
            "mov r9, rdx",
            "lea rsi, [rsi+8]",
            "lea rdi, [rdi+8]",
            "dec r8",
            "jnz .L" + name + "_loop",
            "mov rax, r9",
            "ret",
            ".L" + name + "_zero:",
            "xor eax, eax",
            "ret",
        )
        return
    comment("GJ-ASM BMI2+ADX: addmul_1 (8-limb unrolled, dual CF/OF carry chain)")
    func_header(name)
    emit(
        "mov r10, rsi",        # a
        "mov r8, rdx",         # n
        "mov rdx, rcx",        # b
        "mov rcx, r8",
        "and r8, 7",           # r8 = rem
        "shr rcx, 3",          # rcx = chunks
        "test rcx, rcx",
        "jz .L" + name + "_init",
        "xor r9d, r9d",
        "xor eax, eax",        # clear CF/OF, rax=0
        ".L" + name + "_chunk:",
    )
    for i in range(8):
        off = "" if i == 0 else "+%d" % (i * 8)
        hi = "r11" if i % 2 == 0 else "r9"
        prev = "r9" if i % 2 == 0 else "r11"
        emit(
            "mulx %s, rax, qword ptr [r10%s]" % (hi, off),
            "adox rax, %s" % prev,
            "adcx rax, qword ptr [rdi%s]" % off,
            "mov qword ptr [rdi%s], rax" % off,
        )
    emit(
        "lea r10, [r10+64]",
        "lea rdi, [rdi+64]",
        "lea rcx, [rcx-1]",
        "jrcxz .L" + name + "_afterchunks",
        "jmp .L" + name + "_chunk",
        ".L" + name + "_afterchunks:",
        "mov rcx, r8",
        "jrcxz .L" + name + "_finish",
        "jmp .L" + name + "_rem",
        ".L" + name + "_init:",
        "xor r9d, r9d",
        "xor eax, eax",
        "mov rcx, r8",
        "jrcxz .L" + name + "_finish",
        ".L" + name + "_rem:",
        "mulx r11, rax, qword ptr [r10]",
        "adox rax, r9",
        "adcx rax, qword ptr [rdi]",
        "mov qword ptr [rdi], rax",
        "mov r9, r11",
        "lea r10, [r10+8]",
        "lea rdi, [rdi+8]",
        "lea rcx, [rcx-1]",
        "jrcxz .L" + name + "_finish",
        "jmp .L" + name + "_rem",
        ".L" + name + "_finish:",
        "mov rax, r9",
        "mov edx, 0",
        "adcx rax, rdx",
        "adox rax, rdx",
        "ret",
    )

def emit_submul_1(name, bmi2adx):
    if not bmi2adx:
        comment("GJ-ASM base: submul_1 rdi=r rsi=a rdx=n rcx=b -> rax borrow limb")
        func_header(name)
        emit(
            "mov r8, rdx",
            "mov r10, rcx",
            "xor r9d, r9d",        # borrow
            "test r8, r8",
            "jz .L" + name + "_zero",
            ".L" + name + "_loop:",
            "mov rax, qword ptr [rsi]",
            "mul r10",             # rdx:rax = a*b (rdx=hi, rax=lo)
            "mov r11, qword ptr [rdi]",
            "sub r11, rax",        # t = r - lo, CF=b1
            "setc cl",
            "sub r11, r9",         # t2 = t - borrow_prev, CF=b2
            "setc al",
            "add al, cl",          # b1+b2 (0..2)
            "mov qword ptr [rdi], r11",
            "movzx rax, al",
            "add rdx, rax",        # borrow_out = hi + b1+b2
            "mov r9, rdx",
            "lea rsi, [rsi+8]",
            "lea rdi, [rdi+8]",
            "dec r8",
            "jnz .L" + name + "_loop",
            "mov rax, r9",
            "ret",
            ".L" + name + "_zero:",
            "xor eax, eax",
            "ret",
        )
        return
    comment("GJ-ASM BMI2+ADX: submul_1 (8-limb unrolled, ~lo + stc borrow chain)")
    func_header(name)
    emit(
        "test rdx, rdx",
        "jz .L" + name + "_zero",
        "mov r10, rsi",        # a
        "mov r8, rdx",         # n
        "mov rdx, rcx",        # b
        "mov rcx, r8",
        "and r8, 7",           # r8 = rem
        "shr rcx, 3",          # rcx = chunks
        "test rcx, rcx",
        "jz .L" + name + "_init",
        "xor r9d, r9d",
        "xor esi, esi",        # rsi is free, keep zero for final borrow
        "stc",                 # CF=1, OF=0
        ".L" + name + "_chunk:",
    )
    for i in range(8):
        off = "" if i == 0 else "+%d" % (i * 8)
        emit(
            "mulx r11, rax, qword ptr [r10%s]" % off,
            "adox rax, r9",
            "mov r9, qword ptr [rdi%s]" % off,
            "not rax",
            "adcx r9, rax",
            "mov qword ptr [rdi%s], r9" % off,
            "mov r9, r11",
        )
    emit(
        "lea r10, [r10+64]",
        "lea rdi, [rdi+64]",
        "lea rcx, [rcx-1]",
        "jrcxz .L" + name + "_afterchunks",
        "jmp .L" + name + "_chunk",
        ".L" + name + "_afterchunks:",
        "mov rcx, r8",
        "jrcxz .L" + name + "_finish",
        "jmp .L" + name + "_rem",
        ".L" + name + "_init:",
        "xor r9d, r9d",
        "xor esi, esi",
        "stc",
        "mov rcx, r8",
        "jrcxz .L" + name + "_finish",
        ".L" + name + "_rem:",
        "mulx r11, rax, qword ptr [r10]",
        "adox rax, r9",
        "mov r9, qword ptr [rdi]",
        "not rax",
        "adcx r9, rax",
        "mov qword ptr [rdi], r9",
        "mov r9, r11",
        "lea r10, [r10+8]",
        "lea rdi, [rdi+8]",
        "lea rcx, [rcx-1]",
        "jrcxz .L" + name + "_finish",
        "jmp .L" + name + "_rem",
        ".L" + name + "_finish:",
        # GMP-compatible return: borrow limb = top product limb + low_borrow(0/1)
        "adox r9, rsi",        # r9 = last_hi + OF; CF preserved
        "cmc",                 # CF = low_borrow (0/1)
        "adc r9, 0",
        "mov rax, r9",
        "ret",
        ".L" + name + "_zero:",
        "xor eax, eax",
        "ret",
    )

def emit_submul1u():
    # rdi=un, rsi=v, rdx=n, rcx=q -> rax final borrow 0/1
    # writes un[0..n) from (un - q*v) mod B^n, then un[n] -= borrow_limb.
    comment("GJ-ASM base: submul1u rdi=un rsi=v rdx=n rcx=q -> rax 0/1 final borrow")
    func_header("gjmpn_submul1u")
    emit(
        "test rdx, rdx",
        "jz .Lsm1u_zero",
        "mov r8, rdx",
        "mov r10, rcx",
        "xor r9d, r9d",
        ".Lsm1u_loop:",
        "mov rax, qword ptr [rsi]",
        "mul r10",
        "mov r11, qword ptr [rdi]",
        "sub r11, rax",
        "setc cl",
        "sub r11, r9",
        "setc al",
        "add al, cl",
        "mov qword ptr [rdi], r11",
        "movzx rax, al",
        "add rdx, rax",
        "mov r9, rdx",
        "lea rsi, [rsi+8]",
        "lea rdi, [rdi+8]",
        "dec r8",
        "jnz .Lsm1u_loop",
        "mov r11, qword ptr [rdi]",
        "mov rax, r11",
        "sub rax, r9",
        "setc dl",
        "mov qword ptr [rdi], rax",
        "movzx eax, dl",
        "ret",
        ".Lsm1u_zero:",
        "xor eax, eax",
        "ret",
    )

def emit_shift_left(name):
    # GMP mpn_lshift(rp, sp, n, cnt): cnt in 1..63; cnt=0 handled as copy.
    comment("GJ-ASM base: lshift rdi=rp rsi=sp rdx=n rcx=cnt -> rax carry limb")
    func_header(name)
    emit(
        "test rdx, rdx",
        "jz .L%s_zero" % name,
        "test rcx, rcx",
        "jz .L%s_copy" % name,
        "mov r8, rdx",
        "mov r11, rcx",
        "xor r9d, r9d",
        ".L%s_loop:" % name,
        "mov r10, qword ptr [rsi]",
        "mov rax, r10",
        "shld rax, r9, cl",
        "mov qword ptr [rdi], rax",
        "mov r9, r10",
        "lea rsi, [rsi+8]",
        "lea rdi, [rdi+8]",
        "dec r8",
        "jnz .L%s_loop" % name,
        "mov rax, r9",
        "mov ecx, 64",
        "sub ecx, r11d",
        "shr rax, cl",
        "ret",
        ".L%s_copy:" % name,
        "mov r8, rdx",
        ".L%s_copy_loop:" % name,
        "mov r10, qword ptr [rsi]",
        "mov qword ptr [rdi], r10",
        "lea rsi, [rsi+8]",
        "lea rdi, [rdi+8]",
        "dec r8",
        "jnz .L%s_copy_loop" % name,
        ".L%s_zero:" % name,
        "xor eax, eax",
        "ret",
    )

def emit_shift_right(name):
    # GMP mpn_rshift(rp, sp, n, cnt): cnt in 1..63; cnt=0 handled as copy.
    comment("GJ-ASM base: rshift rdi=rp rsi=sp rdx=n rcx=cnt -> rax carry limb")
    func_header(name)
    emit(
        "test rdx, rdx",
        "jz .L%s_zero" % name,
        "test rcx, rcx",
        "jz .L%s_copy" % name,
        "mov r8, rdx",
        "mov r11, rcx",
        "mov r9, qword ptr [rsi]",
        "mov rdx, r9",
        "dec r8",
        "jz .L%s_last" % name,
        ".L%s_loop:" % name,
        "mov r10, qword ptr [rsi+8]",
        "mov rax, r9",
        "shrd rax, r10, cl",
        "mov qword ptr [rdi], rax",
        "mov r9, r10",
        "lea rsi, [rsi+8]",
        "lea rdi, [rdi+8]",
        "dec r8",
        "jnz .L%s_loop" % name,
        ".L%s_last:" % name,
        "mov rax, r9",
        "shr rax, cl",
        "mov qword ptr [rdi], rax",
        "mov rax, rdx",
        "mov ecx, 64",
        "sub ecx, r11d",
        "shl rax, cl",
        "ret",
        ".L%s_copy:" % name,
        "mov r8, rdx",
        ".L%s_copy_loop:" % name,
        "mov r10, qword ptr [rsi]",
        "mov qword ptr [rdi], r10",
        "lea rsi, [rsi+8]",
        "lea rdi, [rdi+8]",
        "dec r8",
        "jnz .L%s_copy_loop" % name,
        ".L%s_zero:" % name,
        "xor eax, eax",
        "ret",
    )

def emit_divrem_1(name):
    # GMP-like divrem_1: rdi=qp, rsi=up, rdx=n, rcx=d -> rax remainder
    comment("GJ-ASM base: divrem_1 rdi=qp rsi=up rdx=n rcx=d -> rax remainder")
    func_header(name)
    emit(
        "test rdx, rdx",
        "jz .L%s_zero" % name,
        "test rcx, rcx",
        "jz .L%s_zero" % name,
        "mov r8, rcx",          # divisor
        "mov r9, rdx",          # n
        "xor edx, edx",         # remainder = 0 (high half for div)
        "lea rsi, [rsi+r9*8-8]",
        "lea rdi, [rdi+r9*8-8]",
        ".L%s_loop:" % name,
        "mov rax, qword ptr [rsi]",
        "div r8",
        "mov qword ptr [rdi], rax",
        "lea rsi, [rsi-8]",
        "lea rdi, [rdi-8]",
        "dec r9",
        "jnz .L%s_loop" % name,
        "mov rax, rdx",
        "ret",
        ".L%s_zero:" % name,
        "xor eax, eax",
        "ret",
    )

def build():
    global OUT
    OUT = ""
    emit("/* GJ-ASM v0.2 generated by gj_asm_gen.py -- do not edit by hand */")
    emit(".intel_syntax noprefix")
    emit(".text")
    emit_add_sub_n("add", "gjmpn_add_n")
    emit_add_sub_n("sub", "gjmpn_sub_n")
    emit_add_sub_nc("add", "gjmpn_add_nc")
    emit_add_sub_nc("sub", "gjmpn_sub_nc")
    emit_cmp()
    emit_mul_1_base()
    emit_mul_1_bmi2adx()
    emit_addmul_1("gjmpn_addmul_1_base", False)
    emit_addmul_1("gjmpn_addmul_1_bmi2adx", True)
    emit_submul_1("gjmpn_submul_1_base", False)
    emit_submul_1("gjmpn_submul_1_bmi2adx", True)
    emit_submul1u()
    emit_shift_left("gjmpn_lshift")
    emit_shift_right("gjmpn_rshift")
    emit_divrem_1("gjmpn_divrem_1")

    # Lehmer 2x2 eq / add_eq: SysV 9 args; after 6 pushes stack args at +56/+64/+72
    for name, is_add in (("gjmpn_lehmer2_eq", False), ("gjmpn_lehmer2_add_eq", True)):
        comment("GJ-ASM Lehmer 2x2 %s (SysV 9-arg ABI)" % ("add_eq" if is_add else "eq"))
        func_header(name)
        emit(
            "push rbx", "push rbp", "push r12", "push r13", "push r14", "push r15",
            # Save args from SysV regs before clobbering:
            # rdi=ox, rsi=oy, rdx=x, rcx=y, r8=n, r9=a00
            "mov r10, r9",              # a00
            "mov r9, rcx",              # y -> r9
            "mov rcx, r8",              # n -> rcx
            "mov r8, rdx",              # x -> r8
            "mov r11, qword ptr [rsp+56]",  # a01
            "mov r12, qword ptr [rsp+64]",  # a10
            # a11 read from [rsp+72] inside loop (r13 scratch, no spare callee reg)
            "xor r14d, r14d",
            "xor r15d, r15d",
            ".L%s_loop:" % name,
            "mov rdx, r10",
            "mulx rbx, rax, qword ptr [r8]",
            "mov rdx, r11",
            "mulx r13, rbp, qword ptr [r9]",
        )
        if is_add:
            emit(
                "add rax, rbp",
                "adc rbx, r13",
                "add rax, r14",
                "adc rbx, 0",
                "mov r14, rbx",
                "mov qword ptr [rdi], rax",
                "mov rdx, qword ptr [rsp+72]",   # a11
                "mulx rbx, rax, qword ptr [r9]",
                "mov rdx, r12",                  # a10
                "mulx r13, rbp, qword ptr [r8]",
                "add rax, rbp",
                "adc rbx, r13",
                "add rax, r15",
                "adc rbx, 0",
                "mov r15, rbx",
                "mov qword ptr [rsi], rax",
            )
        else:
            emit(
                "sub rax, rbp",
                "sbb rbx, r13",
                "mov r13, r14",
                "sar r13, 63",
                "add rax, r14",
                "adc rbx, r13",
                "mov r14, rbx",
                "mov qword ptr [rdi], rax",
                "mov rdx, qword ptr [rsp+72]",   # a11
                "mulx rbx, rax, qword ptr [r9]",
                "mov rdx, r12",                  # a10
                "mulx r13, rbp, qword ptr [r8]",
                "sub rax, rbp",
                "sbb rbx, r13",
                "mov r13, r15",
                "sar r13, 63",
                "add rax, r15",
                "adc rbx, r13",
                "mov r15, rbx",
                "mov qword ptr [rsi], rax",
            )
        emit(
            "lea r8, [r8+8]",
            "lea r9, [r9+8]",
            "lea rdi, [rdi+8]",
            "lea rsi, [rsi+8]",
            "dec rcx",
            "jnz .L%s_loop" % name,
            "mov qword ptr [rdi], r14",
            "mov qword ptr [rsi], r15",
        )
        if is_add:
            emit("mov eax, 1")
        else:
            emit(
                "test r14, r14",
                "js .L%s_fail" % name,
                "test r15, r15",
                "js .L%s_fail" % name,
                "mov eax, 1",
                "jmp .L%s_done" % name,
                ".L%s_fail:" % name,
                "xor eax, eax",
                ".L%s_done:" % name,
            )
        emit(
            "pop r15", "pop r14", "pop r13", "pop r12", "pop rbp", "pop rbx",
            "ret",
        )
    emit("#ifndef _WIN32", '.section .note.GNU-stack,"",@progbits', "#endif")
    return OUT

if __name__ == "__main__":
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gj_asm_x86_64.S")
    text = build()
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote", out_path, len(text), "bytes")