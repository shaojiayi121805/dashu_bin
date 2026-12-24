// HW-03 performance evaluation harness: runs real cross-compiled RV32IM ELF
// binaries (baseline) and RV32IM+GJ ELF binaries on the same simulator and the
// same cycle-level pipeline model, checks outputs against C++ oracles for
// random inputs, and reports instruction/cycle speedups.
#include "riscv_ext_sim.h"
#include "riscv_cycle.h"
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace gjrv;
using gjhw::PipelineResult;

static const u32 RESULT = 0x20000;
static const u32 A_LO = 0x20010, A_HI = 0x20014, B_LO = 0x20018, B_HI = 0x2001c;
static const u32 ACC_LO = 0x20020, ACC_HI = 0x20024;

struct Inputs {
    u32 a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0, acc_lo = 0, acc_hi = 0;
};
struct RunOut {
    bool ok = false;
    std::string err;
    std::uint64_t instret = 0, cycles = 0, custom = 0, mulOps = 0;
    std::uint64_t dataStall = 0, structStall = 0, branchStall = 0;
    u32 r[4] = {}, x[32] = {};
    double cpi = 0;
};

static bool patchInputs(Core &c, const Inputs &in) {
    c.write32(A_LO, in.a_lo); c.write32(A_HI, in.a_hi);
    c.write32(B_LO, in.b_lo); c.write32(B_HI, in.b_hi);
    c.write32(ACC_LO, in.acc_lo); c.write32(ACC_HI, in.acc_hi);
    return true;
}

static RunOut runOne(const std::string &elf, const Inputs &in, std::uint64_t maxSteps = 2000000) {
    RunOut o;
    Core c;
    if (!c.loadElf(elf, &o.err)) return o;
    patchInputs(c, in);
    Rv32CycleResult r = runRv32Cycles(c, maxSteps);
    if (!r.ok) { o.err = r.error; return o; }
    o.ok = true;
    o.instret = r.instret;
    o.cycles = (std::uint64_t)r.pipe.cycles;
    o.custom = r.customOps;
    o.mulOps = r.mulOps;
    o.dataStall = r.pipe.dataStallCycles;
    o.structStall = r.pipe.structStallCycles;
    o.branchStall = r.pipe.branchStallCycles;
    o.cpi = r.instret ? (double)r.pipe.cycles / (double)r.instret : 0.0;
    for (int i = 0; i < 4; ++i) o.r[i] = c.read32(RESULT + 4 * i);
    for (int i = 0; i < 32; ++i) o.x[i] = c.x[i];
    return o;
}

static void expected(const std::string &kernel, int iters, const Inputs &in, u32 want[4]) {
    want[0] = want[1] = want[2] = want[3] = 0;
    if (kernel == "mac") {
        u64 acc = ((u64)in.acc_hi << 32) | in.acc_lo;
        u64 prod = (u64)in.a_lo * in.b_lo;
        u64 res = acc + prod * (u64)iters;
        want[0] = (u32)res; want[1] = (u32)(res >> 32);
    } else if (kernel == "addc") {
        u64 acc = ((u64)in.acc_hi << 32) | in.acc_lo;
        u64 res = acc + (u64)in.a_lo * (u64)iters;
        want[0] = (u32)res; want[1] = (u32)(res >> 32);
    } else if (kernel == "mul64") {
        u64 av = ((u64)in.a_hi << 32) | in.a_lo;
        u64 bv = ((u64)in.b_hi << 32) | in.b_lo;
        unsigned __int128 p = (unsigned __int128)av * bv;
        for (int i = 0; i < 4; ++i) want[i] = (u32)(p >> (32 * i));
    }
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::printf("usage: %s <base.elf> <gj.elf> <mac|addc|mul64> [trials]\n", argv[0]);
        return 2;
    }
    std::string baseElf = argv[1], gjElf = argv[2], kernel = argv[3];
    int trials = argc > 4 ? std::atoi(argv[4]) : 20;
    int iters = kernel == "mul64" ? 1000 : 2000;
    if (kernel != "mac" && kernel != "addc" && kernel != "mul64") {
        std::printf("unknown kernel %s\n", kernel.c_str()); return 2;
    }
    std::mt19937_64 rng(0x1234ABCD9876ULL);
    int fails = 0;
    RunOut lastBase, lastGj;
    for (int t = 0; t < trials; ++t) {
        Inputs in;
        in.a_lo = (u32)rng(); in.a_hi = (u32)rng();
        in.b_lo = (u32)rng(); in.b_hi = (u32)rng();
        in.acc_lo = (u32)rng(); in.acc_hi = (u32)rng();
        if (t == 0) { // boundary-ish deterministic case
            in.a_lo = 0xffffffffu; in.a_hi = 0xffffffffu;
            in.b_lo = 0xffffffffu; in.b_hi = 0xffffffffu;
            in.acc_lo = 0xffffffffu; in.acc_hi = 0xffffffffu;
        }
        RunOut rb = runOne(baseElf, in);
        RunOut rg = runOne(gjElf, in);
        if (!rb.ok || !rg.ok) {
            std::printf("RUN_FAIL trial=%d base=%s gj=%s\n", t, rb.err.c_str(), rg.err.c_str());
            fails++; break;
        }
        u32 want[4]; expected(kernel, iters, in, want);
        for (int i = 0; i < 4; ++i) {
            if (rb.r[i] != want[i] || rg.r[i] != want[i]) {
                std::printf("MISMATCH trial=%d limb=%d base=%08x gj=%08x want=%08x a=%08x b=%08x\n",
                            t, i, rb.r[i], rg.r[i], want[i], in.a_lo, in.b_lo);
                fails++; i = 4;
            }
        }
        if (t == trials - 1) { lastBase = rb; lastGj = rg; }
    }
    if (fails == 0) {
        double spCyc = lastGj.cycles ? (double)lastBase.cycles / (double)lastGj.cycles : 0.0;
        double spIns = lastGj.instret ? (double)lastBase.instret / (double)lastGj.instret : 0.0;
        std::printf("RISCV_PERF kernel=%s iters=%d trials=%d fails=%d\n", kernel.c_str(), iters, trials, fails);
        std::printf("  base: inst=%" PRIu64 " cycles=%" PRIu64 " cpi=%.3f custom=%" PRIu64 " mulOps=%" PRIu64
                    " dataStall=%" PRIu64 " structStall=%" PRIu64 " branchStall=%" PRIu64 "\n",
                    lastBase.instret, lastBase.cycles, lastBase.cpi, lastBase.custom, lastBase.mulOps,
                    lastBase.dataStall, lastBase.structStall, lastBase.branchStall);
        std::printf("  gj  : inst=%" PRIu64 " cycles=%" PRIu64 " cpi=%.3f custom=%" PRIu64 " mulOps=%" PRIu64
                    " dataStall=%" PRIu64 " structStall=%" PRIu64 " branchStall=%" PRIu64 "\n",
                    lastGj.instret, lastGj.cycles, lastGj.cpi, lastGj.custom, lastGj.mulOps,
                    lastGj.dataStall, lastGj.structStall, lastGj.branchStall);
        std::printf("  speedup: cycles=%.3fx inst=%.3fx  result=%08x:%08x:%08x:%08x\n",
                    spCyc, spIns, lastGj.r[3], lastGj.r[2], lastGj.r[1], lastGj.r[0]);
    }
    return fails ? 1 : 0;
}