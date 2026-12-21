// v0.5 GJ-PAR benchmark: Karatsuba serial vs parallel and NTT serial vs parallel.
// Usage: gj_par_bench [--csv path] [--json path]
#include "gj_par.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace gjpar;

struct Row {
    std::string op;
    std::size_t n = 0;
    unsigned threads = 1;
    double ns = 0.0;
    double ratio = 1.0;
    std::string note;
};

static std::uint64_t gRng = 0xfeedfacecafebeefULL;
static u64 nextRand() {
    gRng += 0x9e3779b97f4a7c15ULL;
    u64 z = gRng;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static Limbs randomLimbs(std::size_t n) {
    Limbs v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = nextRand();
    v.back() |= 1ULL;
    return v;
}

template <class F>
static double timeIters(F &fn, std::size_t iters) {
    volatile u64 sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iters; ++i) sink = sink ^ fn();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / (double)iters;
}
template <class F>
static std::size_t calibrateIters(F &fn) {
    std::size_t iters = 1;
    double per = timeIters(fn, iters);
    while (per * (double)iters < 1.0e6 && iters < (1u << 22)) {
        iters <<= 1;
        per = timeIters(fn, iters);
    }
    return iters;
}
// Interleaved measurement: each round times serial, auto, t1 back to back so
// host frequency/load drift affects all three similarly; keep best of 5 rounds.
template <class FS, class FA, class FT>
static void bench3(FS &fs, FA &fa, FT &ft, double &nsS, double &nsA, double &nsT) {
    std::size_t iters = calibrateIters(fs);
    nsS = 1e300; nsA = 1e300; nsT = 1e300;
    for (int r = 0; r < 5; ++r) {
        nsS = std::min(nsS, timeIters(fs, iters));
        nsA = std::min(nsA, timeIters(fa, iters));
        nsT = std::min(nsT, timeIters(ft, iters));
    }
}

static std::string platformName() {
#if defined(_WIN32)
    return "windows-x64";
#elif defined(__aarch64__)
    return "linux-arm64";
#elif defined(__x86_64__)
    return "linux-x64";
#else
    return "unknown";
#endif
}

static std::string fmt(double v, int prec = 3) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(prec) << v;
    return o.str();
}

int main(int argc, char **argv) {
    std::string csvPath, jsonPath;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--csv" && i + 1 < argc) csvPath = argv[++i];
        else if (a == "--json" && i + 1 < argc) jsonPath = argv[++i];
    }
    ParallelPolicy policy;
    policy.hardwareThreads = 0; // runtime hardware
    unsigned hw = ParallelPolicy::runtimeHardware();
    unsigned autoThreads = policy.allowedThreads(0);
    std::vector<Row> rows;
    std::cout << "GJ_PAR_BENCH platform=" << platformName() << " hw_threads=" << hw
              << " policy_cap=" << policy.maxThreadsCap << " auto_threads=" << autoThreads
              << " kara_min_limbs=" << policy.karaMinLimbs << " ntt_min_len=" << policy.nttMinLen << "\n";

    // ---------------- Karatsuba ----------------
    for (std::size_t n : {std::size_t(64), std::size_t(128), std::size_t(256), std::size_t(512),
                          std::size_t(1024), std::size_t(2048), std::size_t(4096)}) {
        Limbs a = randomLimbs(n), b = randomLimbs(n);
        Limbs ref = karatsubaSerial(a, b, policy);
        ParallelContext ctx(policy, 0);
        Limbs par = karatsubaParallel(a, b, ctx);
        if (cmpLimbs(ref, par) != 0) {
            std::cout << "BENCH_MISMATCH op=karatsuba n=" << n << "\n";
            return 2;
        }
        unsigned effThreads = policy.chooseKaraThreads(n, 0);
        auto fs = [&]() -> u64 {
            Limbs r = karatsubaSerial(a, b, policy);
            return r.empty() ? 0ULL : (r[0] ^ r.back());
        };
        ctx.counters.reset();
        auto fa = [&]() -> u64 {
            Limbs r = karatsubaParallel(a, b, ctx);
            return r.empty() ? 0ULL : (r[0] ^ r.back());
        };
        ParallelContext ctx1(policy, 1);
        auto ft = [&]() -> u64 {
            Limbs r = karatsubaParallel(a, b, ctx1);
            return r.empty() ? 0ULL : (r[0] ^ r.back());
        };
        double serialNs = 0.0, parNs = 0.0, t1Ns = 0.0;
        bench3(fs, fa, ft, serialNs, parNs, t1Ns);
        std::uint64_t parCalls = ctx.counters.parallelKaraCalls.load();
        Row rs{"karatsuba_serial", n, 1, serialNs, 1.0, "baseline"};
        Row rp{"karatsuba_auto", n, effThreads, parNs, parNs / serialNs,
               effThreads <= 1 ? "below threshold; serial fallback" : "auto parallel"};
        Row r1{"karatsuba_t1", n, 1, t1Ns, t1Ns / serialNs, "single-thread fallback"};
        rows.push_back(rs);
        rows.push_back(rp);
        rows.push_back(r1);
        std::cout << "KARA n=" << n << " eff_threads=" << effThreads
                  << " parallel_kara_calls=" << parCalls
                  << " serial_ns=" << fmt(serialNs) << " auto_ns=" << fmt(parNs)
                  << " speedup=" << fmt(serialNs / parNs) << " t1_speedup=" << fmt(serialNs / t1Ns) << "\n";
    }

    // ---------------- NTT ----------------
    for (std::size_t n : {std::size_t(65536), std::size_t(131072), std::size_t(262144), std::size_t(1048576)}) {
        std::vector<u32> src(n);
        for (std::size_t i = 0; i < n; ++i) src[i] = (u32)(nextRand() % kDefaultNttMod);
        std::vector<u32> sp = src, pp = src;
        nttSerial(sp, false);
        ParallelContext ctx(policy, 0);
        nttParallel(pp, false, ctx);
        if (sp != pp) {
            std::cout << "BENCH_MISMATCH op=ntt n=" << n << "\n";
            return 2;
        }
        unsigned effThreads = policy.chooseNttThreads(n, 0);
        auto fs = [&]() -> u64 {
            auto w = src;
            nttSerial(w, false);
            return (u64)w[0] ^ (u64)w[n - 1];
        };
        ctx.counters.reset();
        auto fa = [&]() -> u64 {
            auto w = src;
            nttParallel(w, false, ctx);
            return (u64)w[0] ^ (u64)w[n - 1];
        };
        ParallelContext ctx1(policy, 1);
        auto ft = [&]() -> u64 {
            auto w = src;
            nttParallel(w, false, ctx1);
            return (u64)w[0] ^ (u64)w[n - 1];
        };
        double serialNs = 0.0, parNs = 0.0, t1Ns = 0.0;
        bench3(fs, fa, ft, serialNs, parNs, t1Ns);
        std::uint64_t parStages = ctx.counters.parallelNttStages.load();
        Row rs{"ntt_serial", n, 1, serialNs, 1.0, "baseline"};
        Row rp{"ntt_auto", n, effThreads, parNs, parNs / serialNs,
               effThreads <= 1 ? "below threshold; serial fallback" : "auto parallel"};
        Row r1{"ntt_t1", n, 1, t1Ns, t1Ns / serialNs, "single-thread fallback"};
        rows.push_back(rs);
        rows.push_back(rp);
        rows.push_back(r1);
        std::cout << "NTT n=" << n << " eff_threads=" << effThreads
                  << " parallel_stages=" << parStages
                  << " serial_ns=" << fmt(serialNs) << " auto_ns=" << fmt(parNs)
                  << " speedup=" << fmt(serialNs / parNs) << " t1_speedup=" << fmt(serialNs / t1Ns) << "\n";
    }

    // ---------------- outputs ----------------
    std::ostringstream csv;
    csv << "platform,op,n,threads,ns_per_call,ratio_vs_serial,note\n";
    for (const auto &r : rows) {
        csv << platformName() << "," << r.op << "," << r.n << "," << r.threads << ","
            << fmt(r.ns, 1) << "," << fmt(r.ratio, 4) << "," << r.note << "\n";
    }
    std::cout << csv.str();
    if (!csvPath.empty()) {
        std::ofstream f(csvPath, std::ios::binary);
        f << csv.str();
        if (!f) { std::cout << "BENCH_ERROR cannot write " << csvPath << "\n"; return 3; }
    }
    std::ostringstream js;
    js << "{\n  \"tool\": \"gj_par_bench\",\n  \"version\": \"0.5\",\n"
       << "  \"platform\": \"" << platformName() << "\",\n"
       << "  \"hw_threads\": " << hw << ",\n"
       << "  \"policy_cap\": " << policy.maxThreadsCap << ",\n"
       << "  \"auto_threads\": " << autoThreads << ",\n"
       << "  \"kara_min_limbs\": " << policy.karaMinLimbs << ",\n"
       << "  \"ntt_min_len\": " << policy.nttMinLen << ",\n  \"rows\": [\n";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto &r = rows[i];
        js << "    {\"op\": \"" << r.op << "\", \"n\": " << r.n << ", \"threads\": " << r.threads
           << ", \"ns_per_call\": " << fmt(r.ns, 1) << ", \"ratio_vs_serial\": " << fmt(r.ratio, 4)
           << ", \"note\": \"" << r.note << "\"}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    if (!jsonPath.empty()) {
        std::ofstream f(jsonPath, std::ios::binary);
        f << js.str();
        if (!f) { std::cout << "BENCH_ERROR cannot write " << jsonPath << "\n"; return 3; }
    }
    std::cout << "GJ_PAR_BENCH_DONE rows=" << rows.size() << "\n";
    return 0;
}