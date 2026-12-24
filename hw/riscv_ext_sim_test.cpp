#include "riscv_ext_sim.h"
#include "riscv_cycle.h"
#include <cstdio>
#include <random>

using namespace gjrv;

static u32 liProg(Core &c, u32 addr, u32 rd, u32 val) {
    // li rd, val via lui+addi (always two instructions for simplicity)
    u32 hi = (val + 0x800u) >> 12;
    u32 lo = (val - (hi << 12)) & 0xfff;
    c.putWord(addr, encodeU(0x37, rd, hi));
    c.putWord(addr + 4, encodeI(0x13, rd, 0, rd, (int)(int32_t)(lo << 20) >> 20));
    return addr + 8;
}

int main() {
    int fails = 0, checks = 0;
    // 1) canonical encoding checks against known RV32 words
    auto chk = [&](u32 got, u32 want, const char *what) {
        checks++;
        if (got != want) { fails++; std::printf("ENC_FAIL %s got=%08x want=%08x\n", what, got, want); }
    };
    chk(encodeI(0x13, 1, 0, 0, 1), 0x00100093u, "addi x1,x0,1");
    chk(encodeI(0x13, 0, 0, 0, 0), 0x00000013u, "nop");
    chk(encodeR(0x33, 2, 0, 1, 0, 0), 0x00008133u, "add x2,x1,x0");
    chk(encodeI(0x67, 0, 0, 1, 0), 0x00008067u, "ret");
    chk(encodeGj(0, 4, 1, 2), 0x0020820bu, "gj.mfma x4,x1,x2");
    chk(encodeGj(1, 6, 1, 2), 0x0020930bu, "gj.mulhu x6,x1,x2");
    chk(encodeGj(2, 8, 1, 2), 0x0020a40bu, "gj.addc x8,x1,x2");

    // 2) direct custom random oracle (old API compatibility)
    Core c0;
    std::mt19937_64 rng(0xC0FFEEULL);
    for (int i = 0; i < 20000 && !fails; ++i) {
        u32 a = (u32)rng(), b = (u32)rng();
        u64 acc = rng();
        c0.x[1] = a; c0.x[2] = b;
        c0.x[3] = (u32)acc; c0.x[4] = (u32)(acc >> 32);
        c0.execGj(0, 3, 1, 2);
        u64 want = (u64)a * b + acc;
        u64 got = ((u64)c0.x[4] << 32) | c0.x[3];
        checks++;
        if (got != want) { fails++; std::printf("DIRECT_MFMA_FAIL\n"); break; }
        c0.x[5] = a; c0.x[6] = b;
        c0.execGj(1, 7, 5, 6);
        checks++;
        if (c0.x[7] != (u32)(((u64)a * b) >> 32)) { fails++; break; }
        c0.x[8] = 0xffffffffu; c0.x[9] = 1;
        c0.execGj(2, 10, 8, 9);
        checks += 2;
        if (c0.x[10] != 0 || c0.x[11] != 1) { fails++; break; }
    }

    // 3) execute custom instructions through real fetch/decode/step
    for (int i = 0; i < 20000 && !fails; ++i) {
        Core c;
        u32 a = (u32)rng(), b = (u32)rng();
        u64 acc = rng();
        c.pc = 0x1000;
        u32 p = 0x1000;
        p = liProg(c, p, 1, a);
        p = liProg(c, p, 2, b);
        p = liProg(c, p, 4, (u32)acc);
        p = liProg(c, p, 5, (u32)(acc >> 32));
        c.putWord(p, encodeGj(0, 4, 1, 2)); p += 4;
        c.putWord(p, encodeGj(1, 6, 1, 2)); p += 4;
        c.putWord(p, encodeGj(2, 8, 1, 2)); p += 4;
        c.putWord(p, 0x00000073u); p += 4; // ecall
        std::string err;
        if (!c.run(100, &err)) { fails++; std::printf("STEP_FAIL %s\n", err.c_str()); break; }
        u64 got = ((u64)c.x[5] << 32) | c.x[4];
        u64 want = (u64)a * b + acc;
        checks++;
        if (got != want) { fails++; std::printf("STEP_MFMA_FAIL a=%08x b=%08x\n", a, b); break; }
        checks++;
        if (c.x[6] != (u32)(((u64)a * b) >> 32)) { fails++; std::printf("STEP_MULHU_FAIL\n"); break; }
        u64 s = (u64)a + b;
        checks += 2;
        if ((((u64)c.x[9] << 32) | c.x[8]) != s) { fails++; std::printf("STEP_ADDC_FAIL\n"); break; }
        if (c.instret != 12) { fails++; std::printf("RETIRE_FAIL %llu\n", (unsigned long long)c.instret); break; }
    }

    // 4) RV32I/M base program with a taken-branch loop
    {
        Core c;
        c.pc = 0x1000;
        u32 p = 0x1000;
        c.putWord(p, encodeI(0x13, 1, 0, 0, 10)); p += 4;  // addi x1,x0,10
        c.putWord(p, encodeI(0x13, 2, 0, 0, 0)); p += 4;   // addi x2,x0,0
        u32 loop = p;
        c.putWord(p, encodeR(0x33, 2, 0, 2, 1, 0)); p += 4; // add x2,x2,x1
        c.putWord(p, encodeI(0x13, 1, 0, 1, -1)); p += 4;  // addi x1,x1,-1
        c.putWord(p, encodeB(0x63, 1, 1, 0, (int)(loop - p))); p += 4; // bne x1,x0,loop
        c.putWord(p, 0x00000073u); p += 4; // ecall
        Rv32CycleResult r = runRv32Cycles(c, 1000);
        checks += 2;
        if (!r.ok || c.x[2] != 55) { fails++; std::printf("RV_BASE_FAIL x2=%u %s\n", c.x[2], r.error.c_str()); }
        if (r.instret != 2 + 10 * 3 + 1) { fails++; std::printf("RV_RETIRE_FAIL %llu\n", (unsigned long long)r.instret); }
    }

    // 5) RV32M baseline mul/mulhu/div
    {
        Core c;
        c.pc = 0x1000;
        u32 p = 0x1000;
        p = liProg(c, p, 1, 0x89abcdefu);
        p = liProg(c, p, 2, 0x12345678u);
        c.putWord(p, encodeR(0x33, 3, 0, 1, 2, 1)); p += 4; // mul
        c.putWord(p, encodeR(0x33, 4, 3, 1, 2, 1)); p += 4; // mulhu
        c.putWord(p, encodeR(0x33, 5, 5, 1, 2, 1)); p += 4; // div
        c.putWord(p, encodeR(0x33, 6, 7, 1, 2, 1)); p += 4; // remu
        c.putWord(p, 0x00000073u); p += 4;
        std::string err;
        bool ok = c.run(100, &err);
        u64 prod = (u64)0x89abcdefu * 0x12345678u;
        checks += 4;
        if (!ok) { fails++; std::printf("RV_M_FAIL %s\n", err.c_str()); }
        if (c.x[3] != (u32)prod) { fails++; std::printf("RV_MUL_FAIL\n"); }
        if (c.x[4] != (u32)(prod >> 32)) { fails++; std::printf("RV_MULHU_FAIL\n"); }
        if (c.x[5] != 0x89abcdefu / 0x12345678u) { fails++; std::printf("RV_DIV_FAIL\n"); }
        if (c.x[6] != 0x89abcdefu % 0x12345678u) { fails++; std::printf("RV_REM_FAIL\n"); }
    }

    // 6) decoder/disassembler and odd-rd rejection
    {
        checks++;
        if (disasm(encodeGj(0, 4, 1, 2)) != "gj.mfma x4,x1,x2") { fails++; std::printf("DISASM_FAIL %s\n", disasm(encodeGj(0, 4, 1, 2)).c_str()); }
        Core c; c.pc = 0x1000; c.putWord(0x1000, encodeGj(0, 5, 1, 2));
        std::string err;
        checks++;
        if (c.step(nullptr, &err)) { fails++; std::printf("ODD_RD_NOT_REJECTED\n"); }
    }

    std::printf("RISCV_EXT_TEST fails=%d checks=%d\n", fails, checks);
    return fails ? 1 : 0;
}

