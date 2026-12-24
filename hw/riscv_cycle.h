// HW-02/HW-03: drive the in-order pipeline model with real RV32IM+GJ execution.
#ifndef GJ_RISCV_CYCLE_H
#define GJ_RISCV_CYCLE_H

#include "riscv_ext_sim.h"
#include "hw02_pipeline.h"

namespace gjrv {

struct Rv32CycleResult {
    gjhw::PipelineResult pipe;
    std::uint64_t instret = 0;
    std::uint64_t customOps = 0;
    std::uint64_t mulOps = 0;
    bool halted = false;
    bool ok = true;
    std::string error;
};

inline Rv32CycleResult runRv32Cycles(Core &c, std::uint64_t maxSteps = 2000000,
                                     gjhw::PipelineConfig cfg = {}) {
    Rv32CycleResult res;
    gjhw::PipelineSim sim(cfg);
    while (!c.halted) {
        if (c.instret >= maxSteps) { res.ok = false; res.error = "step limit"; break; }
        std::uint32_t pc = c.pc;
        std::uint32_t w = c.read32(pc);
        gjrv::RegUse ru = gjrv::regUseOf(w);
        gjrv::StepInfo info;
        std::string err;
        if (!c.step(&info, &err)) {
            if (!c.halted) { res.ok = false; res.error = err.empty() ? "illegal instruction" : err; break; }
        }
        if (info.custom) res.customOps++;
        if (!info.custom && gjrv::isMulWord(w)) res.mulOps++;
        gjhw::PipeOp op;
        op.pc = pc;
        op.name = info.name;
        for (int i = 1; i < 32; ++i) {
            if (ru.readMask & (1ULL << i)) op.reads.push_back(i);
            if (ru.writeMask & (1ULL << i)) op.writes.push_back(i);
        }
        op.latency = ru.latency;
        op.unit = ru.unit;
        op.ii = ru.ii;
        op.branch = ru.branch;
        op.taken = info.branch && info.taken;
        sim.schedule(op);
        if (sim.maxRetire > cfg.maxCycles) { res.ok = false; res.error = "cycle limit"; break; }
    }
    res.pipe = sim.result();
    res.instret = c.instret;
    res.halted = c.halted;
    return res;
}

} // namespace gjrv

#endif