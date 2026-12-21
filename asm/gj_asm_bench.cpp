// GJ-ASM v0.1 microbenchmark: our raw mpn kernels vs GMP raw mpn functions.
// Runs on Windows (MinGW) and Linux x86-64; prints CSV rows:
// op,n,ours_ns,gmp_ns,ratio(ours/gmp)
#include "gj_asm.h"
#include <gmp.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <chrono>
#include <algorithm>

using namespace gjasm;

extern "C" void __gmpn_mul_basecase(mp_limb_t *rp, const mp_limb_t *up, mp_size_t un,
                                    const mp_limb_t *vp, mp_size_t vn);

static volatile u64 g_sink = 0;

static uint64_t rng_state = 0xD1B54A32D192ED03ULL;
static uint64_t rnd() {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return x;
}

template <class F>
static double time_ns(F fn) {
    // calibrate iterations to >= 25 ms
    unsigned long long it = 1;
    double ns = 0;
    for (int tries = 0; tries < 30; ++tries) {
        auto t0 = std::chrono::steady_clock::now();
        for (unsigned long long i = 0; i < it; ++i) fn();
        auto t1 = std::chrono::steady_clock::now();
        ns = std::chrono::duration_cast<std::chrono::duration<double, std::nano>>(t1 - t0).count();
        if (ns >= 25.0e6) break;
        it *= 2;
    }
    return ns / (double)it;
}

template <class F>
static double best3(F fn) {
    fn(); // warmup
    double a = time_ns(fn), b = time_ns(fn), c = time_ns(fn);
    return std::min(a, std::min(b, c));
}

int main(int argc, char **argv) {
    const char *tag = backendName(activeBackend());
    const CpuInfo &ci = cpuInfo();
    bool csv_header = (argc > 1 && argv[1][0] == 'h');
    std::printf("# GJ_ASM_BENCH backend=%s cpu_bmi2=%d cpu_adx=%d\n", tag, ci.bmi2 ? 1 : 0, ci.adx ? 1 : 0);
    if (csv_header) std::printf("op,n,ours_ns,gmp_ns,ratio_ours_over_gmp\n");
    else std::printf("op,n,ours_ns,gmp_ns,ratio_ours_over_gmp\n");

    std::vector<size_t> sizes = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024};
    std::vector<size_t> msizes = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256};

    for (size_t n : sizes) {
        std::vector<u64> a(n + 2), b(n + 2), r(n + 4), gr(n + 4);
        for (size_t i = 0; i < n; ++i) { a[i] = rnd(); b[i] = rnd(); }
        r[0] = 0; gr[0] = 0;
        u64 x = rnd();

        auto ours_add = [&]() { u64 c = add_n(r.data(), a.data(), b.data(), n); g_sink ^= c ^ r[0]; };
        auto gmp_add = [&]() { u64 c = mpn_add_n(gr.data(), a.data(), b.data(), n); g_sink ^= c ^ gr[0]; };
        double o = best3(ours_add), g = best3(gmp_add);
        std::printf("add_n,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);

        auto ours_sub = [&]() { u64 c = sub_n(r.data(), a.data(), b.data(), n); g_sink ^= c ^ r[0]; };
        auto gmp_sub = [&]() { u64 c = mpn_sub_n(gr.data(), a.data(), b.data(), n); g_sink ^= c ^ gr[0]; };
        o = best3(ours_sub); g = best3(gmp_sub);
        std::printf("sub_n,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);

        auto ours_mul1 = [&]() { u64 c = mul_1(r.data(), a.data(), n, x); g_sink ^= c ^ r[0]; };
        auto gmp_mul1 = [&]() { u64 c = mpn_mul_1(gr.data(), a.data(), n, x); g_sink ^= c ^ gr[0]; };
        o = best3(ours_mul1); g = best3(gmp_mul1);
        std::printf("mul_1,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);

        std::fill(r.begin(), r.end(), 0);
        std::fill(gr.begin(), gr.end(), 0);
        auto ours_am1 = [&]() { u64 c = addmul_1(r.data(), a.data(), n, x); g_sink ^= c ^ r[0]; };
        auto gmp_am1 = [&]() { u64 c = mpn_addmul_1(gr.data(), a.data(), n, x); g_sink ^= c ^ gr[0]; };
        o = best3(ours_am1); g = best3(gmp_am1);
        std::printf("addmul_1,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);

        std::fill(r.begin(), r.end(), 0);
        std::fill(gr.begin(), gr.end(), 0);
        auto ours_sm1 = [&]() { u64 c = submul_1(r.data(), a.data(), n, x); g_sink ^= c ^ r[0]; };
        auto gmp_sm1 = [&]() { u64 c = mpn_submul_1(gr.data(), a.data(), n, x); g_sink ^= c ^ gr[0]; };
        o = best3(ours_sm1); g = best3(gmp_sm1);
        std::printf("submul_1,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);

        auto ours_addnc = [&]() { u64 c = add_nc(r.data(), a.data(), b.data(), n, 1); g_sink ^= c ^ r[0]; };
        auto gmp_addc = [&]() { u64 c = mpn_add_n(gr.data(), a.data(), b.data(), n); g_sink ^= c ^ gr[0]; };
        o = best3(ours_addnc); g = best3(gmp_addc);
        std::printf("add_nc_vs_add_n,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);

        auto ours_subnc = [&]() { u64 c = sub_nc(r.data(), a.data(), b.data(), n, 1); g_sink ^= c ^ r[0]; };
        auto gmp_subc = [&]() { u64 c = mpn_sub_n(gr.data(), a.data(), b.data(), n); g_sink ^= c ^ gr[0]; };
        o = best3(ours_subnc); g = best3(gmp_subc);
        std::printf("sub_nc_vs_sub_n,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);

        auto ours_sm1u = [&]() { u64 c = submul1u(r.data(), a.data(), n, x); g_sink ^= c ^ r[0]; };
        auto gmp_sm1u = [&]() { u64 c = mpn_submul_1(gr.data(), a.data(), n, x); g_sink ^= c ^ gr[0]; };
        o = best3(ours_sm1u); g = best3(gmp_sm1u);
        std::printf("submul1u_vs_submul_1,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);

        unsigned cnt = 13;
        auto ours_ls = [&]() { u64 c = lshift(r.data(), a.data(), n, cnt); g_sink ^= c ^ r[0]; };
        auto gmp_ls = [&]() { u64 c = mpn_lshift(gr.data(), a.data(), n, cnt); g_sink ^= c ^ gr[0]; };
        o = best3(ours_ls); g = best3(gmp_ls);
        std::printf("lshift,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);

        auto ours_rs = [&]() { u64 c = rshift(r.data(), a.data(), n, cnt); g_sink ^= c ^ r[0]; };
        auto gmp_rs = [&]() { u64 c = mpn_rshift(gr.data(), a.data(), n, cnt); g_sink ^= c ^ gr[0]; };
        o = best3(ours_rs); g = best3(gmp_rs);
        std::printf("rshift,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);

        u64 d = x | 1u;
        if (d == 0) d = 3;
        auto ours_d1 = [&]() { u64 c = divrem_1(r.data(), a.data(), n, d); g_sink ^= c ^ r[0]; };
        auto gmp_d1 = [&]() { u64 c = mpn_divrem_1(gr.data(), 0, a.data(), n, d); g_sink ^= c ^ gr[0]; };
        o = best3(ours_d1); g = best3(gmp_d1);
        std::printf("divrem_1,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);
    }

    for (size_t n : msizes) {
        std::vector<u64> a(n), b(n), r(2 * n + 4), gr(2 * n + 4);
        for (size_t i = 0; i < n; ++i) { a[i] = rnd(); b[i] = rnd(); }
        auto ours_mul = [&]() { mul_basecase(r.data(), a.data(), n, b.data(), n); g_sink ^= r[0] ^ r[2 * n - 1]; };
        auto gmp_mul = [&]() { mpn_mul(gr.data(), a.data(), n, b.data(), n); g_sink ^= gr[0] ^ gr[2 * n - 1]; };
        double o = best3(ours_mul), g = best3(gmp_mul);
        std::printf("mul_basecase_vs_mpn_mul,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);

        auto gmp_mul_bc = [&]() { __gmpn_mul_basecase(gr.data(), a.data(), n, b.data(), n); g_sink ^= gr[0] ^ gr[2 * n - 1]; };
        g = best3(gmp_mul_bc);
        std::printf("mul_basecase_vs_gmp_basecase,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);
    }

    std::vector<size_t> kara_sizes = {32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048};
    for (size_t n : kara_sizes) {
        std::vector<u64> a(n), b(n), r(2 * n + 4), gr(2 * n + 4);
        for (size_t i = 0; i < n; ++i) { a[i] = rnd(); b[i] = rnd(); }
        auto ours_k = [&]() { mul(r.data(), a.data(), n, b.data(), n); g_sink ^= r[0] ^ r[2 * n - 1]; };
        auto gmp_k = [&]() { mpn_mul(gr.data(), a.data(), n, b.data(), n); g_sink ^= gr[0] ^ gr[2 * n - 1]; };
        double o = best3(ours_k), g = best3(gmp_k);
        std::printf("mul_auto_vs_mpn_mul,%zu,%.3f,%.3f,%.4f\n", n, o, g, o / g);
    }

    std::printf("# sink=%llu\n", (unsigned long long)g_sink);
    return 0;
}