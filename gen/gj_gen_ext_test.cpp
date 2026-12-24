#include "gj_gen.h"
#include <iostream>
using namespace gjgen;
int main() {
    int fails = 0, checks = 0;
    for (int n : {16, 32, 64}) {
        for (int inv = 0; inv < 2; ++inv) {
            NttParams p;
            p.n = n; p.mod = 998244353ULL; p.omega = 3; // 3 is a primitive root mod 998244353
            p.inverse = (inv != 0);
            // find omega of exact order n: g^((mod-1)/n)
            uint64_t g = 3;
            p.omega = powMod(g, (998244352ULL) / (uint64_t)n, p.mod);
            std::vector<uint64_t> in((size_t)n);
            for (int i = 0; i < n; ++i) in[(size_t)i] = (uint64_t)(i * 1234567 + 89) % p.mod;
            Error err;
            NttResult r = generateNtt(p, in, n / 3, err);
            checks++;
            if (!err.ok()) { fails++; std::cout << "FAIL err n=" << n << " inv=" << inv << ": " << err.message << "\n"; continue; }
            std::string e;
            std::string got = gjir::evalToDec(r.module, "main", e);
            checks++;
            if (!e.empty() || got != std::to_string(r.selected)) {
                fails++; std::cout << "FAIL n=" << n << " inv=" << inv << " eval=" << e << " got=" << got << " want=" << r.selected << "\n";
            }
            checks++;
            if (r.irInstrCount <= 0) { fails++; std::cout << "FAIL empty ir\n"; }
        }
    }
    std::cout << "GJ_GEN_EXT_TEST checks=" << checks << " fails=" << fails << "\n";
    return fails ? 1 : 0;
}