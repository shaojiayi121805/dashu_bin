#include "gj_jit.h"
#include <cstdio>
#include <vector>
#include <random>
using namespace gjjit;
int main() {
    printf("supported=%d arch=%s policy=%s\n", (int)Engine::supported(), Engine::archName(), memoryPolicyName());
    Engine e;
    std::vector<u64> a = {0xFFFFFFFFFFFFFFFFULL, 0x123456789ABCDEF0ULL};
    std::vector<u64> b = {0xFFFFFFFFFFFFFFFFULL, 2};
    std::vector<u64> out;
    bool ok = e.executeMul(a, b, out);
    printf("mul ok=%d out=", (int)ok);
    for (auto x : out) printf("%llx ", (unsigned long long)x);
    printf("\n");
    bool cout = false;
    ok = e.executeAddc(a, b, true, out, cout);
    printf("addc ok=%d cout=%d out=", (int)ok, (int)cout);
    for (auto x : out) printf("%llx ", (unsigned long long)x);
    printf("\n");
    u64 nu=0,nv=0;
    ok = e.executeNtt(3, 4, 5, 97, nu, nv);
    printf("ntt ok=%d nu=%llu nv=%llu\n", (int)ok, (unsigned long long)nu, (unsigned long long)nv);
    printf("stats calls=%llu fb=%llu cf=%llu err=%s\n", (unsigned long long)e.stats().jitCalls, (unsigned long long)e.stats().fallbacks, (unsigned long long)e.stats().compileFailures, e.kernelErrors().c_str());
    return 0;
}