#include "gj_par_steal.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <vector>

int main() {
    gjpar::WorkStealingPool pool(4);
    int fails = 0;
    // 1) work-stealing smoke: 1000 tiny tasks, atomic counter must equal 1000
    std::atomic<int> cnt{0};
    std::vector<int> hit(1000, 0);
    pool.parallelFor(1000, [&](unsigned i) { hit[i] = 1; cnt.fetch_add(1); });
    if (cnt.load() != 1000) fails++;
    for (int v : hit) if (!v) fails++;
    // 2) nested parallel must not deadlock; inner tasks sum correctly
    std::atomic<long long> nested{0};
    pool.parallelFor(8, [&](unsigned i) {
        pool.parallelFor(8, [&](unsigned j) {
            nested.fetch_add((long long)(i * 10 + j), std::memory_order_relaxed);
        });
    });
    long long expect = 0;
    for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) expect += i * 10 + j;
    if (nested.load() != expect) fails++;
    // 3) parallel chunk sum
    auto s = gjpar::parallelChunkSum(pool, 1000000, 32);
    if (s != 999999ULL * 1000000ULL / 2) fails++;
    // 4) SIMD add correctness
    const std::size_t N = 1 << 16;
    std::vector<std::uint64_t> a(N), b(N), c(N);
    for (std::size_t i = 0; i < N; i++) { a[i] = i * 3; b[i] = i * 5 + 1; }
    gjpar::simdAdd(a.data(), b.data(), c.data(), N);
    for (std::size_t i = 0; i < N; i++) if (c[i] != a[i] + b[i]) { fails++; break; }
    auto t0 = std::chrono::steady_clock::now();
    auto s2 = gjpar::parallelChunkSum(pool, 20000000, 64);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("STEAL_TEST fails=%d tasks=%d stolen=%llu join_ms=%.3f sum_ok=%d\n",
                fails, cnt.load(), (unsigned long long)pool.stolen(), ms,
                s2 == 19999999ULL * 20000000ULL / 2 ? 1 : 0);
    return fails ? 1 : 0;
}