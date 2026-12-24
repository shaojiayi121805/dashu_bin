// HW-02: complete cycle-level instruction-stream simulator for GJ-ISA.
// Executes a real gjisa::Module on the GJ-ISA VM (architectural truth) and
// feeds every retired instruction into the in-order scoreboarded pipeline
// (hw02_pipeline.h).  Every known GJ-ISA opcode is classified with its
// register-domain/flag reads and writes, latency and functional unit.
#ifndef GJ_HW02_CYCLE_SIM_H
#define GJ_HW02_CYCLE_SIM_H

#include "../isa/gj_isa.h"
#include "hw02_pipeline.h"

namespace gjhw {

inline int sKey(int i) { return 0x100 + i; }
inline int bKey(int i) { return 0x200 + i; }
inline int mKey(int i) { return 0x300 + i; }
constexpr int K_ZF = 0x401, K_CF = 0x402, K_OK = 0x403;

inline std::string gjOpName(gjisa::u8 op) {
    switch (op) {
        case gjisa::OP_NOP: return "nop";
        case gjisa::OP_HALT: return "halt";
        case gjisa::OP_MOV: return "mov";
        case gjisa::OP_LDI: return "ldi";
        case gjisa::OP_JMP: return "jmp";
        case gjisa::OP_JZ: return "jz";
        case gjisa::OP_JNZ: return "jnz";
        case gjisa::OP_JC: return "jc";
        case gjisa::OP_JNC: return "jnc";
        case gjisa::OP_JOK: return "jok";
        case gjisa::OP_JNO: return "jno";
        case gjisa::OP_CMP: return "cmp";
        case gjisa::OP_ADD: return "add";
        case gjisa::OP_SUB: return "sub";
        case gjisa::OP_MUL: return "mul";
        case gjisa::OP_MULHI: return "mulhi";
        case gjisa::OP_MULADD: return "muladd";
        case gjisa::OP_UDIVMOD: return "udivmod";
        case gjisa::OP_SHL: return "shl";
        case gjisa::OP_SHR: return "shr";
        case gjisa::OP_MFMA: return "mfma";
        case gjisa::OP_MFMA2: return "mfma2";
        case gjisa::OP_NTT_BUTTERFLY: return "ntt_butterfly";
        case gjisa::OP_JSCHOOL: return "jschool";
        case gjisa::OP_JADDC: return "jaddc";
        case gjisa::OP_JNTT: return "jntt";
        case gjisa::OP_JSUBC: return "jsubc";
        case gjisa::OP_BLD: return "bld";
        case gjisa::OP_BMOV: return "bmov";
        case gjisa::OP_BADD: return "badd";
        case gjisa::OP_BSUB: return "bsub";
        case gjisa::OP_BMUL: return "bmul";
        case gjisa::OP_BDIV: return "bdiv";
        case gjisa::OP_BMOD: return "bmod";
        case gjisa::OP_BDIVMOD: return "bdivmod";
        case gjisa::OP_BGCD: return "bgcd";
        case gjisa::OP_BEGCD: return "begcd";
        case gjisa::OP_BMODINV: return "bmodinv";
        case gjisa::OP_BPOWMOD: return "bpowmod";
        case gjisa::OP_BISPRIME: return "bisprime";
        case gjisa::OP_BNEXTPRIME: return "bnextprime";
        case gjisa::OP_BCMP: return "bcmp";
        case gjisa::OP_BSHL: return "bshl";
        case gjisa::OP_BSHR: return "bshr";
        case gjisa::OP_BNEG: return "bneg";
        case gjisa::OP_BADD3: return "badd3";
        case gjisa::OP_BMONT: return "bmont";
        default: return "op" + std::to_string((int)op);
    }
}

inline void addKey(std::vector<int> &v, int k) { v.push_back(k); }

inline PipeOp classifyGj(const gjisa::Instr &in, gjisa::u32 pc) {
    using namespace gjisa;
    PipeOp p; p.pc = (std::uint32_t)pc; p.name = gjOpName(in.op);
    auto R = [&](int k) { p.reads.push_back(k); };
    auto W = [&](int k) { p.writes.push_back(k); };
    auto rS = [&](int i) { R(sKey(i)); };
    auto wS = [&](int i) { W(sKey(i)); };
    auto rB = [&](int i) { R(bKey(i)); };
    auto wB = [&](int i) { W(bKey(i)); };
    auto rM = [&](int i) { R(mKey(i)); };
    auto wM = [&](int i) { W(mKey(i)); };
    auto wFlags = [&]() { W(K_ZF); W(K_CF); W(K_OK); };
    auto lat = [&](int l, int unit, int ii = 1) { p.latency = l; p.unit = unit; p.ii = ii; };

    switch (in.op) {
        case OP_NOP: case OP_HALT: break;
        case OP_MOV: rS(in.x1); wS(in.x0); break;
        case OP_LDI: wS(in.x0); break;
        case OP_JMP: p.branch = true; p.taken = true; p.unit = 3; break;
        case OP_JZ: case OP_JNZ: p.branch = true; R(K_ZF); p.unit = 3; break;
        case OP_JC: case OP_JNC: p.branch = true; R(K_CF); p.unit = 3; break;
        case OP_JOK: case OP_JNO: p.branch = true; R(K_OK); p.unit = 3; break;
        case OP_CMP: rS(in.x0); rS(in.x1); W(K_ZF); W(K_CF); break;
        case OP_OUTS: rS(in.x0); break;
        case OP_OUTB: rB(in.x0); break;
        case OP_ADD: case OP_SUB: rS(in.x1); rS(in.x2); wS(in.x0); W(K_ZF); W(K_CF); break;
        case OP_MUL: rS(in.x1); rS(in.x2); wS(in.x0); W(K_ZF); W(K_CF); lat(3, 1); break;
        case OP_MULHI: rS(in.x1); rS(in.x2); wS(in.x0); W(K_ZF); lat(3, 1); break;
        case OP_MULADD: rS(in.x1); rS(in.x2); rS(in.x3); wS(in.x0); W(K_ZF); W(K_CF); lat(3, 1); break;
        case OP_UDIVMOD: rS(in.x2); rS(in.x3); wS(in.x0); wS(in.x1); W(K_ZF); W(K_OK); lat(16, 2, 16); break;
        case OP_SHL: case OP_SHR: rS(in.x1); rS(in.x2); wS(in.x0); W(K_ZF); break;
        case OP_BITLEN: case OP_CTZ: rS(in.x1); wS(in.x0); break;

        case OP_MZERO: wM(in.x0); lat(2, 4); break;
        case OP_MSET: rS(in.x1); wM(in.x0); lat(2, 4); break;
        case OP_MCOPY: rM(in.x1); wM(in.x0); lat(2, 4); break;
        case OP_MADD: rM(in.x1); rM(in.x2); wM(in.x0); W(K_CF); lat(4, 4); break;
        case OP_MSUB: rM(in.x1); rM(in.x2); wM(in.x0); W(K_OK); W(K_CF); lat(4, 4); break;
        case OP_MMUL1: rM(in.x1); rS(in.x2); wM(in.x0); lat(4, 4); break;
        case OP_MADDMUL1: rM(in.x1); rM(in.x2); rS(in.x3); wM(in.x0); W(K_CF); lat(4, 4); break;
        case OP_MSUBMUL1: rM(in.x1); rM(in.x2); rS(in.x3); wM(in.x0); W(K_OK); W(K_CF); lat(4, 4); break;
        case OP_MSHL: case OP_MSHR: rM(in.x1); rS(in.x2); wM(in.x0); lat(4, 4); break;
        case OP_MBITLEN: rM(in.x1); wS(in.x0); lat(4, 4); break;
        case OP_MGETBIT: rM(in.x1); rS(in.x2); wS(in.x0); lat(4, 4); break;
        case OP_MCMP: rM(in.x1); rM(in.x2); wS(in.x0); lat(4, 4); break;
        case OP_MLOW: rM(in.x1); wS(in.x0); lat(4, 4); break;
        case OP_MLEH2: case OP_MLEH2ADD:
            rM(in.x2); rM(in.x3);
            for (int i = 8; i <= 11; ++i) rS(i);
            wM(in.x0); wM(in.x1); wFlags(); lat(16, 4, 16); break;
        case OP_BLOWADDMUL: rM(in.x1); rM(in.x2); rS(in.x3); wM(in.x0); W(K_CF); lat(4, 4); break;

        case OP_MFMA:
            rS(in.x1); rS(in.x2); rS(in.x3); R(K_CF);
            wS(in.x0); W(K_CF); W(K_ZF); lat(3, 1); break;
        case OP_MFMA2:
            rS(in.x2); rS(in.x3); rS(in.x4); R(K_CF);
            wS(in.x0); wS(in.x1); W(K_CF); W(K_ZF); lat(3, 1); break;
        case OP_LEHMER_EST:
            rM(in.x1); rM(in.x2); wS(in.x0); W(K_OK); W(K_CF); W(K_ZF); lat(16, 4); break;
        case OP_LEHMER_STEP: case OP_LEHMER_BACK:
            rM(in.x2); rM(in.x3);
            for (int i = 8; i <= 11; ++i) rS(i);
            wM(in.x0); wM(in.x1); W(K_OK); W(K_CF); W(K_ZF); lat(24, 4, 16); break;
        case OP_NTT_BUTTERFLY:
            rM(in.x0); rM(in.x1); rM(in.x2); rS(15);
            wM(in.x0); wM(in.x1); W(K_OK); W(K_CF); W(K_ZF); lat(8, 4); break;
        case OP_JSCHOOL:
            rM(in.x1); rM(in.x2); wM(in.x0); wFlags(); lat(8, 4); break;
        case OP_JADDC: case OP_JSUBC:
            rM(in.x1); rM(in.x2); R(K_CF); wM(in.x0); W(K_CF); W(K_ZF); lat(4, 4); break;
        case OP_JNTT:
            rM(in.x0); rM(in.x1); rM(in.x2); rS(15);
            wM(in.x0); wM(in.x1); W(K_OK); W(K_CF); W(K_ZF); lat(4, 4); break;

        case OP_BLD: wB(in.x0); lat(2, 5); break;
        case OP_BMOV: rB(in.x1); wB(in.x0); lat(2, 5); break;
        case OP_BADD: case OP_BSUB: case OP_BMUL: case OP_BDIV: case OP_BMOD: case OP_BGCD:
            rB(in.x1); rB(in.x2); wB(in.x0);
            if (in.op == OP_BMUL) lat(32, 5, 16);
            else if (in.op == OP_BDIV || in.op == OP_BMOD) lat(64, 5, 32);
            else if (in.op == OP_BGCD) lat(256, 5, 128);
            else lat(8, 5, 2);
            break;
        case OP_BDIVMOD: rB(in.x2); rB(in.x3); wB(in.x0); wB(in.x1); lat(64, 5, 32); break;
        case OP_BEGCD: rB(in.x3); rB(in.x4); wB(in.x0); wB(in.x1); wB(in.x2); lat(256, 5, 128); break;
        case OP_BMODINV: rB(in.x1); rB(in.x2); wB(in.x0); W(K_OK); W(K_ZF); lat(128, 5, 64); break;
        case OP_BPOWMOD: rB(in.x1); rB(in.x2); rB(in.x3); wB(in.x0); lat(512, 5, 256); break;
        case OP_BISPRIME: rB(in.x1); wS(in.x0); lat(128, 5, 64); break;
        case OP_BNEXTPRIME: rB(in.x1); wB(in.x0); lat(256, 5, 128); break;
        case OP_BCMP: rB(in.x1); rB(in.x2); wS(in.x0); W(K_ZF); lat(8, 5, 2); break;
        case OP_BSHL: case OP_BSHR: rB(in.x1); rS(in.x2); wB(in.x0); lat(8, 5, 2); break;
        case OP_BNEG: rB(in.x1); wB(in.x0); lat(4, 5, 1); break;
        case OP_BADD3: rB(in.x1); rB(in.x2); rB(in.x3); wB(in.x0); lat(12, 5, 2); break;
        case OP_BMONT: rB(in.x1); rB(in.x2); rB(in.x3); wB(in.x0); W(K_OK); W(K_CF); W(K_ZF); lat(64, 5, 32); break;
        default: break;
    }
    return p;
}

struct GjCycleResult {
    PipelineResult pipe;
    bool halted = false;
    bool ok = true;
    std::string error;
    std::vector<gjisa::u64> finalS;
    std::vector<std::vector<gjisa::u64>> finalM;
    std::vector<std::string> out;
};

inline GjCycleResult runGjCycles(const gjisa::Module &mod, size_t maxSteps = 1000000,
                                 PipelineConfig cfg = {}) {
    GjCycleResult res;
    gjisa::VM vm;
    vm.maxSteps = maxSteps;
    std::string verr;
    if (!vm.loadVerified(mod, verr)) { res.ok = false; res.error = verr; return res; }
    PipelineSim sim(cfg);
    while (!vm.halted) {
        if (vm.pc >= mod.code.size()) { vm.halted = true; break; }
        if (vm.steps >= maxSteps) { res.ok = false; res.error = "step limit"; break; }
        size_t pc = vm.pc;
        gjisa::Instr in = mod.code[pc];
        PipeOp op = classifyGj(in, (gjisa::u32)pc);
        vm.step();
        if (op.branch && in.op != gjisa::OP_JMP) op.taken = (vm.pc != pc + 1);
        if (in.op == gjisa::OP_HALT) op.taken = false;
        sim.schedule(op);
        if (sim.maxRetire > cfg.maxCycles) { res.ok = false; res.error = "cycle limit"; break; }
    }
    res.pipe = sim.result();
    res.halted = vm.halted;
    res.finalS = vm.s;
    res.finalM = vm.m;
    res.out = vm.out;
    return res;
}

// Convenience: schedule a static MFMA2-only sequence (no VM) for analytic checks.
inline PipelineResult runMfma2Sequence(int ops, bool dependent, int latency = 3) {
    PipelineConfig cfg;
    PipelineSim sim(cfg);
    for (int i = 0; i < ops; ++i) {
        PipeOp p; p.name = "mfma2"; p.latency = latency; p.unit = 1; p.ii = 1;
        p.writes.push_back(sKey(0)); p.writes.push_back(sKey(1));
        if (dependent) {
            p.reads.push_back(sKey(0)); p.reads.push_back(sKey(1));
        }
        sim.schedule(p);
    }
    return sim.result();
}

} // namespace gjhw

#endif