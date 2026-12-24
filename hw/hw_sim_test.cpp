// HW-02 prototype oracle test: software model vs __int128 and GJ-ISA VM.
#include "hw_sim.h"
#include "../isa/gj_isa.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using u64 = std::uint64_t;
using u128 = unsigned __int128;
using namespace gjhw;

static int checks = 0, fails = 0;

static void expect(bool ok, const char* what) {
    checks++;
    if (!ok) { fails++; std::printf("FAIL: %s\n", what); }
}

static void checkMfma2(u64 a, u64 b, u64 acc, bool cin) {
    Mfma2Result got = mfma2(a, b, acc, cin);
    u128 z = (u128)a * b + acc + (cin ? 1u : 0u);
    const u64 lo = (u64)z, hi = (u64)(z >> 64);
    expect(got.lo == lo && got.hi == hi && got.cf == (hi != 0), "mfma2");
}

static void checkGjisa(const char* prog, u64 expectLo, u64 expectHi) {
    gjisa::Module m = gjisa::assemble(prog);
    gjisa::VM vm; vm.mod = &m; vm.run();
    expect(vm.ok && vm.out.size() == 2 &&
           vm.out[0] == std::to_string(expectLo) &&
           vm.out[1] == std::to_string(expectHi), "gjisa mfma2 oracle");
}

int main() {
    const u64 edges[] = {0ULL, 1ULL, 2ULL, 0xffffffffULL, 0x100000000ULL,
                         0xffffffffffffffffULL, 0xfffffffffffffffeULL,
                         0x8000000000000000ULL, 0x7fffffffffffffffULL};
    for (u64 a : edges) for (u64 b : edges) for (u64 acc : edges)
        for (int ci = 0; ci < 2; ++ci) checkMfma2(a, b, acc, ci != 0);

    std::mt19937_64 rng(0x5eed1234ULL);
    for (int i = 0; i < 20000; ++i) {
        u64 a = rng(), b = rng(), acc = rng();
        if ((i & 7) == 0) a >>= 32;
        if ((i & 15) == 0) b = ~b;
        if ((i & 31) == 0) acc = ~acc;
        checkMfma2(a, b, acc, (i & 1) != 0);
    }

    // mmul1 / maddmul1 vs a 32-bit-limb schoolbook oracle, independent of the
    // simulator's own 32x32 partial-product split.
    for (int t = 0; t < 2000; ++t) {
        size_t n = 1 + rng() % 12;
        std::vector<u64> a(n), b(n);
        for (auto& x : a) x = rng();
        for (auto& x : b) x = rng();
        u64 k = (t % 17 == 0) ? ~0ULL : rng();
        if (t == 0) { a.assign(1, ~0ULL); k = ~0ULL; }
        std::vector<u64> g1 = mmul1(a, k);
        std::vector<u64> o1; u128 c = 0;
        for (size_t i = 0; i < a.size(); ++i) { u128 z = (u128)a[i] * k + c; o1.push_back((u64)z); c = z >> 64; }
        if (c) o1.push_back((u64)c); o1 = trim(o1);
        expect(g1 == o1, "mmul1 vs schoolbook");

        std::vector<u64> g2 = maddmul1(a, b, k);
        std::vector<u64> o2(a.size() + b.size() + 2, 0);
        for (size_t i = 0; i < b.size(); ++i) {
            u128 z = (u128)b[i] * k + o2[i]; o2[i] = (u64)z;
            u64 cy = (u64)(z >> 64); size_t j = i + 1;
            while (cy) { if (j >= o2.size()) o2.push_back(0); u128 zz = (u128)o2[j] + cy; o2[j] = (u64)zz; cy = (u64)(zz >> 64); ++j; }
        }
        for (size_t i = 0; i < a.size(); ++i) {
            u128 z = (u128)o2[i] + a[i]; o2[i] = (u64)z;
            u64 cy = (u64)(z >> 64); size_t j = i + 1;
            while (cy) { if (j >= o2.size()) o2.push_back(0); u128 zz = (u128)o2[j] + cy; o2[j] = (u64)zz; cy = (u64)(zz >> 64); ++j; }
        }
        o2 = trim(o2);
        expect(g2 == o2, "maddmul1 vs schoolbook");
    }

    // Cross-check MFMA2 against the actual GJ-ISA VM instruction.
    {
        Mfma2Result r = mfma2(0xffffffffffffffffULL, 0xffffffffffffffffULL,
                              0xffffffffffffffffULL, true);
        std::string prog = "ldi s1, 18446744073709551615\n"
                           "ldi s2, 18446744073709551615\n"
                           "ldi s3, 18446744073709551615\n"
                           "ldi s4, 0\n"
                           "ldi s5, 1\n"
                           "cmp s4, s5\n"
                           "mfma2 s6, s7, s1, s2, s3\n"
                           "outs s6\nouts s7\nhalt\n";
        gjisa::Module m = gjisa::assemble(prog);
        gjisa::VM vm; vm.mod = &m; vm.run();
        expect(vm.ok && vm.out.size() == 2 &&
               vm.out[0] == std::to_string(r.lo) &&
               vm.out[1] == std::to_string(r.hi),
               "mfma2 vs GJ-ISA VM (edge)");
    }
    std::printf("hw_sim checks=%d fails=%d\n", checks, fails);
    return fails ? 1 : 0; }