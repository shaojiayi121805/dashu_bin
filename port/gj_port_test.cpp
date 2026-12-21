#include "gj_port.h"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <random>

int main() {
    using namespace gjport;
    const CpuCaps &c = cpuCaps();
    std::cout << "caps: " << capsString() << "\n";
    size_t cnt = 0;
    const XorBackend *tab = xorBackends(cnt);
    int fails = 0;
    const size_t sizes[] = {0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 33, 255, 256, 257, 1024, 4097};
    std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
    for (size_t bi = 0; bi < cnt; bi++) {
        if (!(c.mask & tab[bi].need)) {
            std::cout << "skip backend " << tab[bi].name << " (unsupported on this CPU)\n";
            continue;
        }
        bool ok = true;
        for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
            size_t n = sizes[si];
            std::vector<u64> a(n), b(n), out(n + 2, 0xdeadbeefULL), ref(n);
            for (size_t i = 0; i < n; i++) { a[i] = rng(); b[i] = rng(); ref[i] = a[i] ^ b[i]; }
            tab[bi].fn(out.data() + 1, a.data(), b.data(), n);
            if (out[0] != 0xdeadbeefULL || out[n + 1] != 0xdeadbeefULL) ok = false;
            for (size_t i = 0; i < n; i++) if (out[i + 1] != ref[i]) ok = false;
        }
        std::cout << (ok ? "ok: " : "FAIL: ") << "backend " << tab[bi].name << "\n";
        if (!ok) fails++;
    }
    const char *picked = nullptr;
    XorFn autoFn = selectXor(&picked);
    std::cout << "auto selected: " << picked << "\n";
    // 正确性再测 auto 路径
    {
        size_t n = 333;
        std::vector<u64> a(n), b(n), o(n);
        for (size_t i = 0; i < n; i++) { a[i] = rng(); b[i] = rng(); }
        autoFn(o.data(), a.data(), b.data(), n);
        for (size_t i = 0; i < n; i++) if (o[i] != (a[i] ^ b[i])) fails++;
    }
    // 性能对比（4096 limbs，重复 20000 次）
    const size_t N = 4096;
    std::vector<u64> a(N), b(N), o(N);
    for (size_t i = 0; i < N; i++) { a[i] = rng(); b[i] = rng(); }
    for (size_t bi = 0; bi < cnt; bi++) {
        if (!(c.mask & tab[bi].need)) continue;
        const int reps = 20000;
        for (int w = 0; w < 100; w++) tab[bi].fn(o.data(), a.data(), b.data(), N);
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; r++) tab[bi].fn(o.data(), a.data(), b.data(), N);
        auto t1 = std::chrono::steady_clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
        double gbs = (double)N * sizeof(u64) * 3.0 / ns; // 读2写1
        std::cout << "perf " << tab[bi].name << ": " << ns << " ns/call, " << gbs << " GB/s\n";
    }
    std::cout << (fails == 0 ? "GJ-PORT ALL OK" : "GJ-PORT FAILED") << " fails=" << fails << "\n";
    return fails ? 1 : 0;
}