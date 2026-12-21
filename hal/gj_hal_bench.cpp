// GJ-HAL v0.4 microbenchmark (HAL-06).
// Compares HAL backends (scalar/bmi2adx/avx2/avx512) and direct gjbin vs GMP mpn.
// Emits per-measurement CSV and JSON; prints a short human summary.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <string>
#include <algorithm>
#include <fstream>

#if defined(__x86_64__)
#include "gj_hal_gjbin.h"
#else
#include "gj_hal.h"
#endif

#if !defined(GJ_HAL_NO_GMP)
#include <gmp.h>
#endif

using namespace gjhal;

static volatile u64 g_sink = 0;

static u64 rng_state = 0x243f6a8885a308d3ULL;
static u64 next64() {
    u64 x = rng_state;
    x ^= x << 7;
    x ^= x >> 9;
    x ^= x << 8;
    rng_state = x;
    return x;
}

template <typename F>
static double bench_ns(F fn) {
    // Calibrate iterations to >= 1 ms, then take best of 3 batches.
    auto time_one = [&]() -> double {
        unsigned long long it = 1;
        double total = 0.0;
        for (int tries = 0; tries < 40; ++tries) {
            auto t0 = std::chrono::steady_clock::now();
            for (unsigned long long i = 0; i < it; ++i) fn();
            auto t1 = std::chrono::steady_clock::now();
            total = std::chrono::duration_cast<std::chrono::duration<double, std::nano>>(t1 - t0).count();
            if (total >= 1.0e6) break;
            it *= 2;
        }
        return total / (double)it;
    };
    fn(); // warmup
    double a = time_one(), b = time_one(), c = time_one();
    return std::min(a, std::min(b, c));
}

struct Row {
    std::string platform;
    std::string backend;
    std::string op;
    int n;
    double ns;
    double ratio_vs_gmp; // ns / gmp_ns; <1 faster than GMP
    std::string note;
};

static std::string json_escape(const std::string &s) {
    std::string r;
    for (char c : s) {
        if (c == '"' || c == '\\') { r.push_back('\\'); r.push_back(c); }
        else if (c == '\n') r += "\\n";
        else r.push_back(c);
    }
    return r;
}

static std::string cpu_model() {
#if defined(__linux__)
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            size_t p = line.find(':');
            if (p != std::string::npos) {
                std::string v = line.substr(p + 1);
                while (!v.empty() && (v[0] == ' ' || v[0] == '\t')) v.erase(v.begin());
                return v;
            }
        }
    }
#endif
#if defined(_WIN32)
    const char *p = std::getenv("PROCESSOR_IDENTIFIER");
    if (p) return p;
#endif
    return "unknown";
}

static const char *platform_name() {
#if defined(_WIN32)
    return "windows-x64";
#elif defined(__aarch64__)
    return "linux-arm64";
#else
    return "linux-x64";
#endif
}

// Helper: returns ratio gmp_ns / backend_ns? We store ratio ns/gmp_ns.
int main(int argc, char **argv) {
    std::string csv_path, json_path;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--csv") == 0) csv_path = argv[i + 1];
        else if (std::strcmp(argv[i], "--json") == 0) json_path = argv[i + 1];
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Capabilities caps = detectCapabilities();
    const char *plat = platform_name();
    const char *cxxver = __VERSION__;
    std::string model = cpu_model();
    std::printf("HAL_BENCH platform=%s cpu=\"%s\" compiler=\"%s\" arch=%s avx2=%d avx512ifma=%d neon=%d x86_asm=%d bmi2=%d adx=%d\n",
                plat, model.c_str(), cxxver, caps.arch, (int)caps.avx2, (int)caps.avx512ifma,
                (int)caps.arm_neon, (int)caps.x86_asm, (int)caps.bmi2, (int)caps.adx);

    BoundHal autoHal =
#if defined(__x86_64__)
        selectHalGjbin("auto");
#else
        selectHal("auto");
#endif
    std::printf("HAL_BENCH auto=%s\n", autoHal.hal.name);

    Ops extAvx2 =
#if defined(__x86_64__)
        gjbinAvx2Ops();
#else
        Ops();
#endif
    // Build tested backends.
    struct BenchBackend {
        std::string name;
        Ops ops;
        u64 (*add_n_override)(u64 *, const u64 *, const u64 *, size_t);
    };
    std::vector<BenchBackend> backends;
    {
        BoundHal s = autoHal;
        {
            Selection sel = resolveSelection("scalar", caps, true);
            Hal h = makeHal(sel, caps, nullptr);
            backends.push_back({"scalar", h.ops, nullptr});
        }
        (void)s;
        for (const char *nm : {"base", "bmi2adx", "avx2", "avx512"}) {
            Selection sel = resolveSelection(nm, caps, true);
            if (sel.fallback) continue;
            Hal h = makeHal(sel, caps,
#if defined(__x86_64__)
                            &extAvx2
#else
                            nullptr
#endif
            );
            backends.push_back({nm, h.ops, nullptr});
        }
    }

    const int lens_add[] = {16, 64, 256, 1024, 4096};
    const int lens_mul[] = {16, 64, 256, 1024};
    std::vector<Row> rows;

    // GMP baseline measurements first (per op/n) to compute ratios.
#if !defined(GJ_HAL_NO_GMP)
    struct GmpTimes { std::string op; int n; double ns; };
    std::vector<GmpTimes> gmpTimes;
    for (int n : lens_add) {
        std::vector<u64> a(n), b(n), r(n + 1);
        for (auto &x : a) x = next64();
        for (auto &x : b) x = next64();
        std::fill(r.begin(), r.end(), 0);
        double ns = bench_ns([&]() {
            u64 c = mpn_add_n((mp_limb_t *)r.data(), (const mp_limb_t *)a.data(), (const mp_limb_t *)b.data(), n);
            g_sink ^= c ^ r[0];
        });
        gmpTimes.push_back({"add_n", n, ns});
        ns = bench_ns([&]() {
            u64 c = mpn_sub_n((mp_limb_t *)r.data(), (const mp_limb_t *)a.data(), (const mp_limb_t *)b.data(), n);
            g_sink ^= c ^ r[0];
        });
        gmpTimes.push_back({"sub_n", n, ns});
    }
    for (int n : lens_mul) {
        std::vector<u64> a(n), b(n), r(n + 1);
        for (auto &x : a) x = next64();
        for (auto &x : b) x = next64();
        std::fill(r.begin(), r.end(), 0);
        u64 c0 = next64();
        double ns = bench_ns([&]() {
            u64 c = mpn_mul_1((mp_limb_t *)r.data(), (const mp_limb_t *)a.data(), n, c0);
            g_sink ^= c ^ r[0];
        });
        gmpTimes.push_back({"mul_1", n, ns});
        ns = bench_ns([&]() {
            u64 c = mpn_addmul_1((mp_limb_t *)r.data(), (const mp_limb_t *)a.data(), n, c0);
            g_sink ^= c ^ r[0];
        });
        gmpTimes.push_back({"addmul_1", n, ns});
        ns = bench_ns([&]() {
            u64 c = mpn_submul_1((mp_limb_t *)r.data(), (const mp_limb_t *)a.data(), n, c0);
            g_sink ^= c ^ r[0];
        });
        gmpTimes.push_back({"submul_1", n, ns});
    }
    auto gmp_ns_for = [&](const std::string &op, int n) -> double {
        for (auto &g : gmpTimes) if (g.op == op && g.n == n) return g.ns;
        return 0.0;
    };
#endif

    auto measureOps = [&](const std::string &bname, const Ops &ops) {
        for (int n : lens_add) {
            std::vector<u64> a(n), b(n), r(n + 1);
            for (auto &x : a) x = next64();
            for (auto &x : b) x = next64();
            std::fill(r.begin(), r.end(), 0);
            double ns = bench_ns([&]() { u64 c = ops.add_n(r.data(), a.data(), b.data(), n); g_sink ^= c ^ r[0]; });
#if !defined(GJ_HAL_NO_GMP)
            double g = gmp_ns_for("add_n", n);
            rows.push_back({plat, bname, "add_n", n, ns, g > 0 ? ns / g : 0.0, ""});
#else
            rows.push_back({plat, bname, "add_n", n, ns, 0.0, "gmp unavailable"});
#endif
            ns = bench_ns([&]() { u64 c = ops.sub_n(r.data(), a.data(), b.data(), n); g_sink ^= c ^ r[0]; });
#if !defined(GJ_HAL_NO_GMP)
            g = gmp_ns_for("sub_n", n);
            rows.push_back({plat, bname, "sub_n", n, ns, g > 0 ? ns / g : 0.0, ""});
#else
            rows.push_back({plat, bname, "sub_n", n, ns, 0.0, "gmp unavailable"});
#endif
        }
        for (int n : lens_mul) {
            std::vector<u64> a(n), b(n), r(n + 1);
            for (auto &x : a) x = next64();
            for (auto &x : b) x = next64();
            std::fill(r.begin(), r.end(), 0);
            u64 c0 = next64();
            double ns = bench_ns([&]() { u64 c = ops.mul_1(r.data(), a.data(), n, c0); g_sink ^= c ^ r[0]; });
#if !defined(GJ_HAL_NO_GMP)
            double g = gmp_ns_for("mul_1", n);
            rows.push_back({plat, bname, "mul_1", n, ns, g > 0 ? ns / g : 0.0, ""});
#else
            rows.push_back({plat, bname, "mul_1", n, ns, 0.0, "gmp unavailable"});
#endif
            ns = bench_ns([&]() { u64 c = ops.addmul_1(r.data(), a.data(), n, c0); g_sink ^= c ^ r[0]; });
#if !defined(GJ_HAL_NO_GMP)
            g = gmp_ns_for("addmul_1", n);
            rows.push_back({plat, bname, "addmul_1", n, ns, g > 0 ? ns / g : 0.0, ""});
#else
            rows.push_back({plat, bname, "addmul_1", n, ns, 0.0, "gmp unavailable"});
#endif
            ns = bench_ns([&]() { u64 c = ops.submul_1(r.data(), a.data(), n, c0); g_sink ^= c ^ r[0]; });
#if !defined(GJ_HAL_NO_GMP)
            g = gmp_ns_for("submul_1", n);
            rows.push_back({plat, bname, "submul_1", n, ns, g > 0 ? ns / g : 0.0, ""});
#else
            rows.push_back({plat, bname, "submul_1", n, ns, 0.0, "gmp unavailable"});
#endif
        }
    };

    for (auto &bb : backends) measureOps(bb.name, bb.ops);

#if defined(__x86_64__)
    // Direct gjbin baseline (same production primitives, called directly).
    {
        Ops gjb = {};
        gjb.add_n = &gjbin::gjbin_add_n_fast;
        gjb.sub_n = &gjbin::gjbin_sub_n_fast;
        gjb.cmp = &detail::scalar_cmp;
        gjb.mul_1 = &gjbin::gjbin_mul_1;
        gjb.addmul_1 = &gjbin::gjbin_addmul1u;
        gjb.submul_1 = &gjbin::gjbin_submul_ret;
        measureOps("gjbin", gjb);
    }
#endif

    // IFMA52 benchmark when real hardware supports it.
    bool ifmaBench = false;
    {
        Selection sel = resolveSelection("avx512", caps, true);
        if (!sel.fallback) {
            Hal h = makeHal(sel, caps,
#if defined(__x86_64__)
                            &extAvx2
#else
                            nullptr
#endif
            );
            if (h.ops.mul_1_52 && h.caps.avx512ifma) {
                ifmaBench = true;
                const int lens52[] = {16, 64, 256, 1024};
                for (int n : lens52) {
                    std::vector<u64> a(n), r(n + 1);
                    for (auto &x : a) x = next64() & kIfmaDigitMask;
                    std::fill(r.begin(), r.end(), 0);
                    u64 c0 = next64() & kIfmaDigitMask;
                    double s1 = bench_ns([&]() { u64 c = detail::scalar_mul_1_52(r.data(), a.data(), n, c0); g_sink ^= c ^ r[0]; });
                    double h1 = bench_ns([&]() { u64 c = h.ops.mul_1_52(r.data(), a.data(), n, c0); g_sink ^= c ^ r[0]; });
                    rows.push_back({plat, "avx512-52", "mul_1_52", n, h1, s1 > 0 ? h1 / s1 : 0.0, "ratio_vs_scalar52"});
                    double s2 = bench_ns([&]() { u64 c = detail::scalar_addmul_1_52(r.data(), a.data(), n, c0); g_sink ^= c ^ r[0]; });
                    double h2 = bench_ns([&]() { u64 c = h.ops.addmul_1_52(r.data(), a.data(), n, c0); g_sink ^= c ^ r[0]; });
                    rows.push_back({plat, "avx512-52", "addmul_1_52", n, h2, s2 > 0 ? h2 / s2 : 0.0, "ratio_vs_scalar52"});
                    (void)s1; (void)s2;
                }
            }
        }
        if (!ifmaBench) {
            std::printf("HAL_BENCH ifma52=unavailable (no real avx512ifma; skipped, not faked)\n");
            rows.push_back({plat, "avx2", "ifma52", 0, 0.0, 0.0, "unavailable on this host; not benchmarked"});
        }
    }

    // Print per row and write CSV.
    std::printf("platform,backend,op,n,ns_per_call,ratio_ns_over_baseline,note\n");
    for (auto &r : rows) {
        std::printf("%s,%s,%s,%d,%.3f,%.4f,%s\n", r.platform.c_str(), r.backend.c_str(), r.op.c_str(),
                    r.n, r.ns, r.ratio_vs_gmp, r.note.c_str());
    }

    if (!csv_path.empty()) {
        std::ofstream f(csv_path);
        f << "platform,backend,op,n,ns_per_call,ratio_ns_over_baseline,note\n";
        for (auto &r : rows) {
            f << r.platform << "," << r.backend << "," << r.op << "," << r.n << ","
              << r.ns << "," << r.ratio_vs_gmp << "," << r.note << "\n";
        }
    }
    if (!json_path.empty()) {
        std::ofstream f(json_path);
        f << "{\n";
        f << "  \"platform\": \"" << json_escape(plat) << "\",\n";
        f << "  \"cpu\": \"" << json_escape(model) << "\",\n";
        f << "  \"compiler\": \"" << json_escape(cxxver) << "\",\n";
        f << "  \"arch\": \"" << caps.arch << "\",\n";
        f << "  \"caps\": {\"scalar\": true, \"x86_asm\": " << (caps.x86_asm ? "true" : "false")
          << ", \"bmi2\": " << (caps.bmi2 ? "true" : "false")
          << ", \"adx\": " << (caps.adx ? "true" : "false")
          << ", \"avx2\": " << (caps.avx2 ? "true" : "false")
          << ", \"avx512f\": " << (caps.avx512f ? "true" : "false")
          << ", \"avx512ifma\": " << (caps.avx512ifma ? "true" : "false")
          << ", \"arm_neon\": " << (caps.arm_neon ? "true" : "false") << "},\n";
        f << "  \"auto_backend\": \"" << autoHal.hal.name << "\",\n";
        f << "  \"ifma52_benchmarked\": " << (ifmaBench ? "true" : "false") << ",\n";
        f << "  \"rows\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            auto &r = rows[i];
            f << "    {\"platform\": \"" << json_escape(r.platform) << "\", \"backend\": \"" << json_escape(r.backend)
              << "\", \"op\": \"" << json_escape(r.op) << "\", \"n\": " << r.n
              << ", \"ns_per_call\": " << r.ns << ", \"ratio_vs_baseline\": " << r.ratio_vs_gmp
              << ", \"note\": \"" << json_escape(r.note) << "\"}" << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }

    // Short summary: median/min/max ratios per backend/op group.
    std::printf("HAL_BENCH_DONE rows=%zu ifma52=%s\n", rows.size(), ifmaBench ? "tested" : "unavailable");
    return 0;
}
