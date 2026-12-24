#include "hw02_cycle.h"
#include <cstdio>

int main() {
    gjhw::CycleModel m;
    int fails = 0;
    if (m.pipelineLatency() != 3) fails++;
    if (m.independentOps(1) != 3) fails++;
    if (m.independentOps(10) != 12) fails++;
    if (m.dependentChain(10) != 30) fails++;
    if (m.parallelChains(10, 2) != 15) fails++;
    if (m.parallelChains(0, 4) != 0) fails++;
    std::printf("HW02_CYCLE_TEST fails=%d latency=%d indep10=%d dep10=%d\n",
                fails, m.pipelineLatency(), m.independentOps(10), m.dependentChain(10));
    return fails ? 1 : 0;
}