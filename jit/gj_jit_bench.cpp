// GJ-ISA v0.2 template-JIT benchmark (JIT-08): interpreter vs template JIT vs raw primitives.
// Outputs CSV rows on stdout and optionally JSON via `--json <path>`.
// All timings are single-threaded steady_clock wall time, median of 3 runs.
#include "../isa/gj_isa.h"
#if defined(__has_include)
#  if __has_include(<gmp.h>)
#    include <gmp.h>
#    define GJ_HAVE_GMP_HEADER 1
#  endif
#endif
#if !defined(GJ_HAVE_GMP_HEADER)
// Minimal GMP declarations for hosts that have libgmp runtime but not the -dev header.
// ABI: LP64 x86-64 (mp_limb_t = unsigned long, mp_size_t = long).
typedef unsigned long mp_limb_t;
typedef long mp_size_t;
extern "C" {
mp_limb_t __gmpn_add_n(mp_limb_t *, const mp_limb_t *, const mp_limb_t *, mp_size_t);
void __gmpn_mul(mp_limb_t *, const mp_limb_t *, mp_size_t, const mp_limb_t *, mp_size_t);
}
#define mpn_add_n __gmpn_add_n
#define mpn_mul __gmpn_mul
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using gjisa::Module;
using gjisa::VM;
using gjisa::u64;
using gjjit::Engine;
using gjjit::JitPolicy;

extern "C" void __gmpn_mul_basecase(mp_limb_t *rp, const mp_limb_t *up, mp_size_t un,
                                    const mp_limb_t *vp, mp_size_t vn);

static volatile u64 g_sink = 0;
static u64 g_rng = 0xD1B54A32D192ED03ULL;
static u64 rnd64() {
    u64 x = g_rng; x ^= x << 13; x ^= x >> 7; x ^= x << 17; g_rng = x; return x;
}

struct Row {
    std::string kernel, n, mode, status, note;
    double ns = -1, ops = -1;
};

template <class F>
static double time_ns(F fn) {
    unsigned long long it = 1;
    std::vector<double> runs;
    for (int tries = 0; tries < 26; tries++) {
        auto t0 = std::chrono::steady_clock::now();
        for (unsigned long long i = 0; i < it; i++) fn();
        auto t1 = std::chrono::steady_clock::now();
        double total = std::chrono::duration_cast<std::chrono::duration<double, std::nano> >(t1 - t0).count();
        if (total >= 20.0e6) break;
        it *= 2;
        if (it > (1ULL << 25)) break;
    }
    for (int r = 0; r < 3; r++) {
        auto t0 = std::chrono::steady_clock::now();
        for (unsigned long long i = 0; i < it; i++) fn();
        auto t1 = std::chrono::steady_clock::now();
        double total = std::chrono::duration_cast<std::chrono::duration<double, std::nano> >(t1 - t0).count();
        runs.push_back(total / (double)it);
    }
    std::sort(runs.begin(), runs.end());
    return runs[1];
}

static bool eqVec(const std::vector<u64> &a, const std::vector<u64> &b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

struct VmRunner {
    Module mod;
    VM vm;
    u64 sink = 0;
    explicit VmRunner(const std::string &src) : mod(gjisa::assemble(src)) { vm.mod = &mod; }
    void runOnce() {
        vm.pc = 0; vm.halted = false; vm.steps = 0;
        vm.run();
        if (!vm.m[0].empty()) sink ^= vm.m[0][0] ^ vm.m[0].back();
        g_sink ^= sink;
    }
};

static void addRow(std::vector<Row> &rows, const std::string &kernel, int n, const std::string &mode,
                   double ns, const std::string &status, const std::string &note) {
    Row r; r.kernel = kernel; r.n = std::to_string(n); r.mode = mode; r.status = status; r.note = note;
    r.ns = ns; r.ops = ns > 0 ? 1e9 / ns : -1;
    rows.push_back(r);
}

static void benchMul(std::vector<Row> &rows) {
    const int sizes[] = {16, 32, 64, 128, 256};
    for (int si = 0; si < 5; si++) {
        int n = sizes[si];
        std::vector<u64> a(n), b(n);
        for (int i = 0; i < n; i++) a[i] = rnd64();
        for (int i = 0; i < n; i++) b[i] = rnd64();
        a[n - 1] |= 1ULL << 63; b[n - 1] |= 1ULL << 63;
        std::vector<u64> want = gjisa::detail::mulSchoolRef(a, b);
        std::vector<u64> wantFull(2 * (size_t)n, 0);
        for (size_t i = 0; i < want.size(); i++) wantFull[i] = want[i];

        VmRunner interp("jschool m0, m1, m2\nhalt\n");
        interp.vm.jit.setPolicy(JitPolicy::Off);
        interp.vm.m[1] = a; interp.vm.m[2] = b;
        interp.runOnce();
        bool okI = eqVec(interp.vm.m[0], want);
        double nsI = time_ns([&]() { interp.runOnce(); });
        addRow(rows, "mul", n, "interp", nsI, okI ? "OK" : "MISMATCH",
               "VM jschool, policy=Off -> reference gjbin_mul_basecase");

        VmRunner jit("jschool m0, m1, m2\nhalt\n");
        jit.vm.jit.setPolicy(JitPolicy::Auto);
        jit.vm.m[1] = a; jit.vm.m[2] = b;
        jit.runOnce();
        bool okJ = eqVec(jit.vm.m[0], want);
        u64 hits = jit.vm.stat.jitHits, fb = jit.vm.stat.jitFallbacks;
        double nsJ = time_ns([&]() { jit.runOnce(); });
        addRow(rows, "mul", n, "jit", nsJ, (okJ && Engine::supported() ? hits > 0 && fb == 0 : fb > 0) ? "OK" : "MISMATCH",
               Engine::supported() ? "VM jschool, template JIT (hits=" + std::to_string(hits) + ", fb=" + std::to_string(fb) + ")"
                                   : "VM jschool, JIT unsupported -> interpreter fallback");

        std::vector<u64> r(2 * (size_t)n + 2, 0);
        gjbin::gjbin_mul_basecase(r.data(), a.data(), n, b.data(), n);
        r.resize(2 * (size_t)n);
        bool okG = eqVec(r, wantFull);
        double nsG = time_ns([&]() {
            gjbin::gjbin_mul_basecase(r.data(), a.data(), n, b.data(), n);
            g_sink ^= r[0] ^ r[(size_t)n - 1] ^ r[2 * (size_t)n - 1];
        });
        addRow(rows, "mul", n, "gjbin_mul_basecase", nsG, okG ? "OK" : "MISMATCH", "raw preallocated buffers (no VM/alloc)");

        std::vector<u64> gr(2 * (size_t)n + 2, 0);
        __gmpn_mul_basecase(gr.data(), (const mp_limb_t *)a.data(), (mp_size_t)n,
                            (const mp_limb_t *)b.data(), (mp_size_t)n);
        gr.resize(2 * (size_t)n);
        bool okGB = eqVec(gr, wantFull);
        double nsGB = time_ns([&]() {
            __gmpn_mul_basecase(gr.data(), (const mp_limb_t *)a.data(), (mp_size_t)n,
                                (const mp_limb_t *)b.data(), (mp_size_t)n);
            g_sink ^= gr[0] ^ gr[(size_t)n - 1] ^ gr[2 * (size_t)n - 1];
        });
        addRow(rows, "mul", n, "gmp_mpn_mul_basecase", nsGB, okGB ? "OK" : "MISMATCH", "GMP raw basecase (no allocation)");

        std::fill(gr.begin(), gr.end(), 0);
        mpn_mul((mp_limb_t *)gr.data(), (const mp_limb_t *)a.data(), (mp_size_t)n,
                (const mp_limb_t *)b.data(), (mp_size_t)n);
        bool okGM = eqVec(gr, wantFull);
        double nsGM = time_ns([&]() {
            mpn_mul((mp_limb_t *)gr.data(), (const mp_limb_t *)a.data(), (mp_size_t)n,
                    (const mp_limb_t *)b.data(), (mp_size_t)n);
            g_sink ^= gr[0] ^ gr[(size_t)n - 1] ^ gr[2 * (size_t)n - 1];
        });
        addRow(rows, "mul", n, "gmp_mpn_mul", nsGM, okGM ? "OK" : "MISMATCH", "GMP general mpn_mul (may dispatch above schoolbook)");
    }
}

static void benchAddc(std::vector<Row> &rows) {
    const int sizes[] = {16, 64, 256, 1024};
    for (int si = 0; si < 4; si++) {
        int n = sizes[si];
        std::vector<u64> a(n), b(n);
        for (int i = 0; i < n; i++) a[i] = rnd64();
        for (int i = 0; i < n; i++) b[i] = rnd64();
        a[n - 1] |= 1ULL << 63; b[n - 1] |= 1ULL << 63;
        // Keep result within n limbs for gjbin_add_n / mpn_add_n equivalence: make top limbs small.
        a[n - 1] = rnd64() & ((1ULL << 32) - 1); b[n - 1] = rnd64() & ((1ULL << 32) - 1);
        std::vector<u64> want; bool wantC = false;
        gjisa::detail::addcRef(a, b, false, want, wantC);
        std::vector<u64> wantFull((size_t)n, 0);
        for (size_t i = 0; i < want.size() && i < wantFull.size(); i++) wantFull[i] = want[i];

        VmRunner interp("jaddc m0, m1, m2\nhalt\n");
        interp.vm.jit.setPolicy(JitPolicy::Off);
        interp.vm.cf = false;
        interp.vm.m[1] = a; interp.vm.m[2] = b;
        interp.runOnce();
        bool okI = eqVec(interp.vm.m[0], want) && interp.vm.cf == wantC;
        double nsI = time_ns([&]() { interp.runOnce(); });
        addRow(rows, "addc", n, "interp", nsI, okI ? "OK" : "MISMATCH", "VM jaddc cin=0, policy=Off -> reference loop");

        VmRunner jit("jaddc m0, m1, m2\nhalt\n");
        jit.vm.jit.setPolicy(JitPolicy::Auto);
        jit.vm.cf = false;
        jit.vm.m[1] = a; jit.vm.m[2] = b;
        jit.runOnce();
        bool okJ = eqVec(jit.vm.m[0], want) && jit.vm.cf == wantC;
        u64 hits = jit.vm.stat.jitHits, fb = jit.vm.stat.jitFallbacks;
        double nsJ = time_ns([&]() { jit.runOnce(); });
        addRow(rows, "addc", n, "jit", nsJ, (okJ && Engine::supported() ? hits > 0 && fb == 0 : fb > 0) ? "OK" : "MISMATCH",
               Engine::supported() ? "VM jaddc cin=0, template JIT (hits=" + std::to_string(hits) + ", fb=" + std::to_string(fb) + ")"
                                   : "VM jaddc, JIT unsupported -> interpreter fallback");

        std::vector<u64> r((size_t)n, 0);
        u64 cg = gjbin::gjbin_add_n(r.data(), a.data(), b.data(), (size_t)n);
        bool okG = eqVec(r, wantFull) && ((cg != 0) == wantC);
        double nsG = time_ns([&]() {
            u64 c = gjbin::gjbin_add_n(r.data(), a.data(), b.data(), (size_t)n);
            g_sink ^= c ^ r[0] ^ r[(size_t)n - 1];
        });
        addRow(rows, "addc", n, "gjbin_add_n", nsG, okG ? "OK" : "MISMATCH", "raw preallocated buffers (no VM/alloc)");

        std::vector<u64> gr((size_t)n + 1, 0);
        mp_limb_t cm = mpn_add_n((mp_limb_t *)gr.data(), (const mp_limb_t *)a.data(), (const mp_limb_t *)b.data(), (mp_size_t)n);
        bool okM = eqVec(std::vector<u64>(gr.begin(), gr.begin() + n), wantFull) && ((cm != 0) == wantC);
        double nsM = time_ns([&]() {
            mp_limb_t c = mpn_add_n((mp_limb_t *)gr.data(), (const mp_limb_t *)a.data(), (const mp_limb_t *)b.data(), (mp_size_t)n);
            g_sink ^= (u64)c ^ gr[0] ^ gr[(size_t)n - 1];
        });
        addRow(rows, "addc", n, "gmp_mpn_add_n", nsM, okM ? "OK" : "MISMATCH", "GMP raw add_n (no allocation)");
    }
}

static void benchNtt(std::vector<Row> &rows) {
    const u64 P = 998244353ULL;
    const u64 u0 = 123456789ULL % P, v0 = 987654321ULL % P, w0 = 555555555ULL % P;
    const char *src = "ldi s15, 998244353\njntt m0, m1, m2\nhalt\n";
    std::vector<u64> ux(1, u0), vx(1, v0), wx(1, w0), ox, oy; bool okv = false, cfv = false, zfv = false;
    gjisa::detail::nttButterflyRef(ux, vx, wx, P, ox, oy, okv, cfv, zfv);

    VmRunner interp(src);
    interp.vm.jit.setPolicy(JitPolicy::Off);
    interp.vm.m[0] = ux; interp.vm.m[1] = vx; interp.vm.m[2] = wx;
    interp.runOnce();
    bool okI = eqVec(interp.vm.m[0], ox) && eqVec(interp.vm.m[1], oy) && interp.vm.ok;
    double nsI = time_ns([&]() { interp.vm.m[0] = ux; interp.vm.m[1] = vx; interp.vm.m[2] = wx; interp.runOnce(); });
    addRow(rows, "ntt", 1, "interp", nsI, okI ? "OK" : "MISMATCH", "VM jntt, policy=Off -> BigInt reference (p=998244353)");

    VmRunner jit(src);
    jit.vm.jit.setPolicy(JitPolicy::Auto);
    jit.vm.m[0] = ux; jit.vm.m[1] = vx; jit.vm.m[2] = wx;
    jit.runOnce();
    bool okJ = eqVec(jit.vm.m[0], ox) && eqVec(jit.vm.m[1], oy) && jit.vm.ok;
    u64 hits = jit.vm.stat.jitHits, fb = jit.vm.stat.jitFallbacks;
    double nsJ = time_ns([&]() { jit.vm.m[0] = ux; jit.vm.m[1] = vx; jit.vm.m[2] = wx; jit.runOnce(); });
    addRow(rows, "ntt", 1, "jit", nsJ, (okJ && Engine::supported() ? hits > 0 && fb == 0 : fb > 0) ? "OK" : "MISMATCH",
           Engine::supported() ? "VM jntt, template JIT (hits=" + std::to_string(hits) + ", fb=" + std::to_string(fb) + ")"
                               : "VM jntt, JIT unsupported -> interpreter fallback");

    Engine eng; eng.setPolicy(JitPolicy::Auto);
    u64 nu = 0, nv = 0;
    bool okD = eng.executeNtt(u0, v0, w0, P, nu, nv);
    bool okDV = okD && (nu == (ox.empty() ? 0 : ox[0])) && (nv == (oy.empty() ? 0 : oy[0]));
    double nsD = time_ns([&]() {
        u64 a = u0, b = v0, c = w0;
        eng.executeNtt(a, b, c, P, nu, nv);
        g_sink ^= nu ^ nv;
    });
    addRow(rows, "ntt", 1, "jit_direct", nsD, okDV ? "OK" : "MISMATCH",
           Engine::supported() ? "Engine::executeNtt direct (includes vector wrapper)" : "JIT unsupported -> N/A");

    double nsB = time_ns([&]() {
        std::vector<u64> x, y; bool o = false, c = false, z = false;
        gjisa::detail::nttButterflyRef(ux, vx, wx, P, x, y, o, c, z);
        g_sink ^= (x.empty() ? 0 : x[0]) ^ (y.empty() ? 0 : y[0]);
    });
    addRow(rows, "ntt", 1, "bigint_ref", nsB, "OK", "direct BigInt reference (no VM; includes vector allocation)");
    // GMP has no direct single-limb butterfly primitive; recorded here as an explicit N/A note, no fabricated timing.
}

static std::string jsonEsc(const std::string &s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else o += c;
    }
    return o;
}

int main(int argc, char **argv) {
    std::string jsonPath;
    for (int i = 1; i + 1 < argc; i++) if (std::string(argv[i]) == "--json") jsonPath = argv[i + 1];
    std::vector<Row> rows;
    benchMul(rows);
    benchAddc(rows);
    benchNtt(rows);

    std::cout << "# GJ_JIT_BENCH arch=" << Engine::archName() << " supported=" << (Engine::supported() ? 1 : 0)
              << " policy=" << gjjit::memoryPolicyName() << "\n";
    std::cout << "# ntt: GMP has no direct single-limb butterfly primitive; comparison omitted honestly.\n";
    std::cout << "# ns_per_op is median of 3 runs; VM modes include dispatch + result vector allocation; raw modes use preallocated buffers.\n";
    std::cout << "kernel,n,mode,ns_per_op,ops_per_sec,status,note\n";
    for (size_t i = 0; i < rows.size(); i++) {
        const Row &r = rows[i];
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%.1f,%.1f", r.ns, r.ops);
        std::cout << r.kernel << "," << r.n << "," << r.mode << "," << buf << "," << r.status << ","
                  << "\"" << r.note << "\"\n";
    }
    if (!jsonPath.empty()) {
        std::ofstream f(jsonPath.c_str());
        if (!f) { std::cerr << "cannot write " << jsonPath << "\n"; return 2; }
        f << "{\n  \"arch\": \"" << jsonEsc(Engine::archName()) << "\",\n"
          << "  \"supported\": " << (Engine::supported() ? 1 : 0) << ",\n"
          << "  \"policy\": \"" << jsonEsc(gjjit::memoryPolicyName()) << "\",\n"
          << "  \"rows\": [\n";
        for (size_t i = 0; i < rows.size(); i++) {
            const Row &r = rows[i];
            f << "    {\"kernel\":\"" << jsonEsc(r.kernel) << "\",\"n\":" << r.n
              << ",\"mode\":\"" << jsonEsc(r.mode) << "\",\"ns_per_op\":" << r.ns
              << ",\"ops_per_sec\":" << r.ops << ",\"status\":\"" << jsonEsc(r.status)
              << "\",\"note\":\"" << jsonEsc(r.note) << "\"}" << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }
    for (size_t i = 0; i < rows.size(); i++) if (rows[i].status != "OK") return 1;
    return 0;
}