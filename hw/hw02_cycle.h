// HW-02: cycle-level model for the hot MFMA2 micro-sequence.
// Models 4 parallel 32x32 multipliers feeding a 3-cycle add/accumulate pipe:
//   - dependent MFMA2 chain: result ready 3 cycles later -> 3 cycles/op steady
//   - independent MFMA2 stream: 1 op/cycle throughput, latency 3 -> N+2 cycles
// This is an analytic cycle model (not a gate-level simulator); it complements
// hw_sim.h's instruction-level arithmetic model.
#ifndef GJ_HW02_CYCLE_H
#define GJ_HW02_CYCLE_H

#include <cstdint>

namespace gjhw {

struct CycleModel {
    int mulLatency = 1;      // 32x32 products available after 1 cycle
    int accLatency = 2;      // partial-product reduction + accumulate
    int throughput = 1;      // one MFMA2 issue per cycle (4 multipliers used together)

    int pipelineLatency() const { return mulLatency + accLatency; }

    // Cycles to issue and drain `ops` MFMA2 operations.
    int independentOps(int ops) const {
        if (ops <= 0) return 0;
        return (ops - 1) / throughput + pipelineLatency();
    }
    // Cycles for a chain where each op consumes the previous result.
    int dependentChain(int ops) const {
        if (ops <= 0) return 0;
        return ops * pipelineLatency();
    }
    // Cycles for `ops` split into `lanes` independent dependency chains.
    int parallelChains(int ops, int lanes) const {
        if (ops <= 0) return 0;
        if (lanes <= 0) lanes = 1;
        int maxLen = (ops + lanes - 1) / lanes;
        return maxLen * pipelineLatency();
    }
};

} // namespace gjhw

#endif