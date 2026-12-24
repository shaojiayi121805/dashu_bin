#include "hw02_cycle_sim.h"
#include "hw02_cycle.h"
#include <cstdio>
#include <string>

using namespace gjhw;
using namespace gjisa;

static int fails = 0;
static void chk(bool ok, const char *msg) {
    if (!ok) { fails++; std::printf("FAIL %s\n", msg); }
}

int main() {
    // 1) synthetic MFMA2 sequence must reproduce the analytic cycle model
    CycleModel cm;
    PipelineResult dep = runMfma2Sequence(10, true, cm.pipelineLatency());
    PipelineResult ind = runMfma2Sequence(10, false, cm.pipelineLatency());
    std::printf("HW02_SIM synthetic: dep10=%lld indep10=%lld\n", (long long)dep.cycles, (long long)ind.cycles);
    chk(dep.cycles == cm.dependentChain(10), "dependent chain 10 != analytic");
    chk(ind.cycles == cm.independentOps(10), "independent 10 != analytic");

    // 2) real GJ-ISA 2x2 MFMA2 schoolbook program: architecture vs standalone VM, cycles vs instret
    {
        std::string src =
            "ldi s0, 4294967295\nldi s1, 3\nldi s2, 123456789\nldi s3, 7\nldi s14, 0\n"
            "cmp s15, s15\nmfma2 s4, s5, s0, s2, s14\n"
            "cmp s15, s15\nmfma2 s6, s7, s1, s2, s5\n"
            "cmp s15, s15\nmfma2 s8, s9, s0, s3, s6\n"
            "add s12, s7, s9\n"
            "cmp s15, s15\nmfma2 s10, s11, s1, s3, s12\n"
            "halt\n";
        Module mod = assemble(src);
        GjCycleResult r = runGjCycles(mod);
        chk(r.ok && r.halted, "schoolbook run ok");
        // independent reference VM
        VM vm; vm.mod = &mod; vm.run();
        for (int i = 0; i < 16; ++i) chk(r.finalS[i] == vm.s[i], "schoolbook register mismatch");
        chk(r.pipe.cycles > (long long)r.pipe.retired, "schoolbook has data/struct stalls");
        std::printf("HW02_SIM schoolbook: inst=%llu cycles=%lld cpi=%.3f dataStall=%llu structStall=%llu\n",
                    (unsigned long long)r.pipe.retired, (long long)r.pipe.cycles,
                    (double)r.pipe.cycles / (double)r.pipe.retired,
                    (unsigned long long)r.pipe.dataStallCycles, (unsigned long long)r.pipe.structStallCycles);
    }

    // 3) real GJ-ISA dependent MFMA2 chain: 10 in a row + loads + halt
    {
        std::string src = "ldi s0, 2\nldi s1, 3\nldi s2, 1\nldi s3, 0\ncmp s15, s15\n";
        for (int i = 0; i < 10; ++i) src += "mfma2 s2, s3, s0, s1, s2\n";
        src += "halt\n";
        Module mod = assemble(src);
        GjCycleResult r = runGjCycles(mod);
        chk(r.ok && r.halted, "dependent run ok");
        VM vm; vm.mod = &mod; vm.run();
        chk(r.finalS[2] == vm.s[2] && r.finalS[3] == vm.s[3], "dependent result match");
        chk(r.pipe.cycles >= 10 * 3, "dependent chain cycle floor");
        std::printf("HW02_SIM dep_chain: inst=%llu cycles=%lld cpi=%.3f dataStall=%llu\n",
                    (unsigned long long)r.pipe.retired, (long long)r.pipe.cycles,
                    (double)r.pipe.cycles / (double)r.pipe.retired,
                    (unsigned long long)r.pipe.dataStallCycles);
    }

    // 4) m-domain program (mset / madd / maddmul1 / mfma) plus trace sanity
    {
        std::string src =
            "ldi s0, 100\nmset m0, s0\nldi s1, 23\nldi s2, 7\n"
            "madd m1, m0, m0\n"
            "maddmul1 m2, m1, m0, s2\n"
            "mmul1 m3, m2, s1\n"
            "halt\n";
        Module mod = assemble(src);
        GjCycleResult r = runGjCycles(mod);
        chk(r.ok && r.halted, "m-domain run ok");
        VM vm; vm.mod = &mod; vm.bindProd = false; vm.run();
        for (int i = 0; i < 4; ++i) chk(r.finalM[i] == vm.m[i], "m-domain result mismatch");
        chk(r.pipe.trace.size() == r.pipe.retired, "trace size");
        bool monotonic = true;
        for (size_t i = 1; i < r.pipe.trace.size(); ++i)
            if (r.pipe.trace[i].issue < r.pipe.trace[i - 1].issue) monotonic = false;
        chk(monotonic, "in-order issue monotonic");
        std::printf("HW02_SIM mdomain: inst=%llu cycles=%lld dataStall=%llu structStall=%llu\n",
                    (unsigned long long)r.pipe.retired, (long long)r.pipe.cycles,
                    (unsigned long long)r.pipe.dataStallCycles, (unsigned long long)r.pipe.structStallCycles);
    }

    // 5) opcode coverage: every known opcode classifies without throwing
    {
        int known = 0;
        for (int op = 0; op <= 0x59; ++op) {
            if (!isKnownOpcode((u8)op)) continue;
            known++;
            Instr in; in.op = (u8)op; in.x0 = 1; in.x1 = 2; in.x2 = 3; in.x3 = 4; in.x4 = 5; in.imm = 0;
            PipeOp p = classifyGj(in, 0);
            if (p.name.empty()) { fails++; std::printf("FAIL empty name op=%02x\n", op); }
            chk(p.latency >= 1 && p.ii >= 1, "latency/ii >= 1");
        }
        std::printf("HW02_SIM coverage: known_opcodes=%d\n", known);
        chk(known >= 70, "known opcode count");
    }

    std::printf("HW02_CYCLE_SIM_TEST fails=%d\n", fails);
    return fails ? 1 : 0;
}