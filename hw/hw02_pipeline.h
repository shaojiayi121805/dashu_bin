// HW-02: cycle-level in-order instruction-stream pipeline scheduler.
// Shared by the GJ-ISA trace runner (hw02_cycle_sim.h) and the RV32IM+GJ
// performance harness (riscv_perf.cpp).
//
// Model: single in-order issue, full forwarding, scoreboarded RAW hazards,
// one functional unit per class with configurable latency/initiation-interval,
// and a configurable taken-branch front-end penalty.  It is a cycle-level
// pipeline model (not gate-level); the architectural state is produced by the
// real ISA simulator and this engine states exactly where every stall cycle goes.
#ifndef GJ_HW02_PIPELINE_H
#define GJ_HW02_PIPELINE_H

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace gjhw {

struct PipeOp {
    std::uint32_t pc = 0;
    std::string name;
    std::vector<int> reads;   // hazard keys (register / flag IDs)
    std::vector<int> writes;
    int latency = 1;          // producer issue c -> consumer issue c+latency
    int unit = 0;             // functional unit id
    int ii = 1;               // initiation interval (occupancy of unit)
    bool branch = false;
    bool taken = false;
};

struct IssueRecord {
    std::uint32_t pc = 0;
    std::string name;
    std::uint64_t seq = 0;    // dynamic instruction index
    long long issue = 0;      // cycle issued (EX start with forwarding)
    long long retire = 0;     // result available cycle
    int latency = 1;
    int dataStall = 0;
    int structStall = 0;
    int branchStall = 0;
    bool branch = false;
    bool taken = false;
};

struct PipelineConfig {
    int takenBranchPenalty = 2; // front-end bubbles on a taken branch
    long long maxCycles = 1LL << 60;
};

struct PipelineResult {
    long long cycles = 0;
    std::uint64_t retired = 0;
    std::uint64_t dataStallCycles = 0;
    std::uint64_t structStallCycles = 0;
    std::uint64_t branchStallCycles = 0;
    std::vector<IssueRecord> trace;
};

class PipelineSim {
public:
    PipelineConfig cfg;
    std::unordered_map<int, long long> ready;      // key -> cycle result available
    std::unordered_map<int, long long> unitFree;   // unit -> next free cycle
    long long nextIssue = 0;
    long long maxRetire = 0;
    std::uint64_t retired = 0;
    std::uint64_t dataStallCycles = 0, structStallCycles = 0, branchStallCycles = 0;
    std::vector<IssueRecord> trace;

    explicit PipelineSim(PipelineConfig c = {}) : cfg(c) {}

    IssueRecord schedule(const PipeOp &op) {
        long long base = nextIssue;
        long long operandsReady = base;
        for (int k : op.reads) {
            auto it = ready.find(k);
            if (it != ready.end() && it->second > operandsReady) operandsReady = it->second;
        }
        long long unitReady = operandsReady;
        auto uit = unitFree.find(op.unit);
        if (uit != unitFree.end() && uit->second > unitReady) unitReady = uit->second;

        long long issue = std::max(operandsReady, unitReady);
        long long retire = issue + std::max(1, op.latency);
        IssueRecord rec;
        rec.pc = op.pc; rec.name = op.name; rec.seq = retired;
        rec.issue = issue; rec.retire = retire; rec.latency = std::max(1, op.latency);
        rec.dataStall = (int)std::max(0LL, operandsReady - base);
        rec.structStall = (int)std::max(0LL, unitReady - operandsReady);
        rec.branch = op.branch; rec.taken = op.taken;
        rec.branchStall = (op.branch && op.taken) ? cfg.takenBranchPenalty : 0;

        for (int w : op.writes) ready[w] = std::max(ready[w], retire);
        unitFree[op.unit] = issue + std::max(1, op.ii);
        nextIssue = issue + 1;
        if (op.branch && op.taken) {
            nextIssue = std::max(nextIssue, issue + 1 + cfg.takenBranchPenalty);
            branchStallCycles += (std::uint64_t)cfg.takenBranchPenalty;
        }
        dataStallCycles += (std::uint64_t)rec.dataStall;
        structStallCycles += (std::uint64_t)rec.structStall;
        maxRetire = std::max(maxRetire, retire);
        retired++;
        trace.push_back(rec);
        return rec;
    }

    PipelineResult result() const {
        PipelineResult r;
        r.cycles = maxRetire;
        r.retired = retired;
        r.dataStallCycles = dataStallCycles;
        r.structStallCycles = structStallCycles;
        r.branchStallCycles = branchStallCycles;
        r.trace = trace;
        return r;
    }
};

} // namespace gjhw

#endif