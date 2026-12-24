// GJ-HAL v0.4 correctness test.
// Covers HAL-01 scalar reference, HAL-02 runtime selection/fallback,
// HAL-03 gjbin/GJ-ASM adapter differential, HAL-04 IFMA52 hardware path,
// HAL-05 ARM64 NEON path. GMP is used as an independent reference when present.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(__x86_64__) && !defined(GJ_HAL_NO_GJBIN)
#include "gj_hal_gjbin.h"
#else
#include "gj_hal.h"
#endif

#if !defined(GJ_HAL_NO_GMP)
#include <gmp.h>
#endif

using namespace gjhal;

static BoundHal chooseHal(const char *req) {
#if defined(__x86_64__) && !defined(GJ_HAL_NO_GJBIN)
    return selectHalGjbin(req);
#else
    return selectHal(req);
#endif
}

static int g_fails = 0;
static int g_checks = 0;

static void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what);
    }
}

static u64 rng_state = 0x9e3779b97f4a7c15ULL;
static u64 next64() {
    u64 x = rng_state;
    x ^= x << 7;
    x ^= x >> 9;
    x ^= x << 8;
    rng_state = x;
    return x;
}

static void fill_random(std::vector<u64> &v, u64 mask = ~(u64)0) {
    for (auto &x : v) x = next64() & mask;
}

static void fill_edges(std::vector<u64> &v, int kind) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (kind == 0) v[i] = (i & 1) ? ~(u64)0 : 0;
        else if (kind == 1) v[i] = (i & 1) ? 1 : ~(u64)0;
        else v[i] = (i == 0) ? ~(u64)0 : 0;
    }
}

static const std::size_t kLens[] = {0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 63, 64, 65, 129, 257};

static void checkScalarAgainstGmp() {
#if !defined(GJ_HAL_NO_GMP)
    for (std::size_t ni = 0; ni < sizeof(kLens) / sizeof(kLens[0]); ++ni) {
        std::size_t n = kLens[ni];
        std::vector<u64> a(n), b(n), r0(n), r1(n), r2(n), gr(n);
        for (int mode = 0; mode < 3; ++mode) {
            if (mode == 0) { fill_random(a); fill_random(b); fill_random(r0); }
            else if (mode == 1) { fill_edges(a, 0); fill_edges(b, 0); fill_edges(r0, 0); }
            else { fill_edges(a, 1); fill_edges(b, 2); fill_edges(r0, 1); }
            u64 c = (mode == 0) ? next64() : (mode == 1 ? ~(u64)0 : 0);
            for (auto &x : gr) x = 0;

            u64 carry = detail::scalar_add_n(r1.data(), a.data(), b.data(), n);
            u64 gcarry = n ? mpn_add_n(gr.data(), (const mp_limb_t *)a.data(), (const mp_limb_t *)b.data(), (mp_size_t)n) : 0;
            check(carry == (u64)gcarry && (n == 0 || std::memcmp(r1.data(), gr.data(), n * 8) == 0), "scalar add_n vs GMP");

            carry = detail::scalar_sub_n(r1.data(), a.data(), b.data(), n);
            gcarry = n ? mpn_sub_n(gr.data(), (const mp_limb_t *)a.data(), (const mp_limb_t *)b.data(), (mp_size_t)n) : 0;
            check(carry == (u64)gcarry && (n == 0 || std::memcmp(r1.data(), gr.data(), n * 8) == 0), "scalar sub_n vs GMP");

            carry = detail::scalar_mul_1(r1.data(), a.data(), n, c);
            gcarry = n ? mpn_mul_1(gr.data(), (const mp_limb_t *)a.data(), (mp_size_t)n, (mp_limb_t)c) : 0;
            check(carry == (u64)gcarry && (n == 0 || std::memcmp(r1.data(), gr.data(), n * 8) == 0), "scalar mul_1 vs GMP");

            r1 = r0; r2 = r0; gr = r0;
            carry = detail::scalar_addmul_1(r1.data(), a.data(), n, c);
            gcarry = n ? mpn_addmul_1((mp_limb_t *)gr.data(), (const mp_limb_t *)a.data(), (mp_size_t)n, (mp_limb_t)c) : 0;
            check(carry == (u64)gcarry && (n == 0 || std::memcmp(r1.data(), gr.data(), n * 8) == 0), "scalar addmul_1 vs GMP");

            gr = r0;
            carry = detail::scalar_submul_1(r2.data(), a.data(), n, c);
            gcarry = n ? mpn_submul_1((mp_limb_t *)gr.data(), (const mp_limb_t *)a.data(), (mp_size_t)n, (mp_limb_t)c) : 0;
            check(carry == (u64)gcarry && (n == 0 || std::memcmp(r2.data(), gr.data(), n * 8) == 0), "scalar submul_1 vs GMP");
        }
    }
#endif
}

struct OpCounts { u64 add_n, sub_n, cmp, mul_1, addmul_1, submul_1, lehmer2_eq, lehmer2_add_eq; };

static void runDifferential(const Hal &h, const char *label) {
    Stats before = stats();
    int local_fails_before = g_fails;
    const char *lbl = label;
    for (std::size_t ni = 0; ni < sizeof(kLens) / sizeof(kLens[0]); ++ni) {
        std::size_t n = kLens[ni];
        std::vector<u64> a(n), b(n), r0(n), exp(n), got(n);
        for (int mode = 0; mode < 3; ++mode) {
            if (mode == 0) { fill_random(a); fill_random(b); fill_random(r0); }
            else if (mode == 1) { fill_edges(a, 0); fill_edges(b, 0); fill_edges(r0, 0); }
            else { fill_edges(a, 1); fill_edges(b, 2); fill_edges(r0, 1); }
            u64 c = (mode == 0) ? next64() : (mode == 1 ? ~(u64)0 : 0);

            u64 ce = detail::scalar_add_n(exp.data(), a.data(), b.data(), n);
            u64 cg = h.ops.add_n(got.data(), a.data(), b.data(), n);
            check(ce == cg && (n == 0 || std::memcmp(exp.data(), got.data(), n * 8) == 0), lbl);

            ce = detail::scalar_sub_n(exp.data(), a.data(), b.data(), n);
            cg = h.ops.sub_n(got.data(), a.data(), b.data(), n);
            check(ce == cg && (n == 0 || std::memcmp(exp.data(), got.data(), n * 8) == 0), lbl);

            int ie = detail::scalar_cmp(a.data(), b.data(), n);
            int ig = h.ops.cmp(a.data(), b.data(), n);
            check(ie == ig, lbl);

            ce = detail::scalar_mul_1(exp.data(), a.data(), n, c);
            cg = h.ops.mul_1(got.data(), a.data(), n, c);
            check(ce == cg && (n == 0 || std::memcmp(exp.data(), got.data(), n * 8) == 0), lbl);

            std::vector<u64> e2 = r0, g2 = r0;
            ce = detail::scalar_addmul_1(e2.data(), a.data(), n, c);
            cg = h.ops.addmul_1(g2.data(), a.data(), n, c);
            check(ce == cg && (n == 0 || std::memcmp(e2.data(), g2.data(), n * 8) == 0), lbl);

            e2 = r0; g2 = r0;
            ce = detail::scalar_submul_1(e2.data(), a.data(), n, c);
            cg = h.ops.submul_1(g2.data(), a.data(), n, c);
            check(ce == cg && (n == 0 || std::memcmp(e2.data(), g2.data(), n * 8) == 0), lbl);
        }
    }

    // Lehmer2 vector transform differential.
    const std::size_t lehLens[] = {0, 1, 2, 5, 8, 16, 33};
    for (std::size_t ni = 0; ni < sizeof(lehLens) / sizeof(lehLens[0]); ++ni) {
        std::size_t n = lehLens[ni];
        std::vector<u64> x(n), y(n), oxe(n + 1), oye(n + 1), oxg(n + 1), oyg(n + 1);
        fill_random(x); fill_random(y);
        u64 a00 = next64(), a01 = next64(), a10 = next64(), a11 = next64();
        int re = detail::scalar_lehmer2_eq(oxe.data(), oye.data(), x.data(), y.data(), n, a00, a01, a10, a11);
        int rg = h.ops.lehmer2_eq(oxg.data(), oyg.data(), x.data(), y.data(), n, a00, a01, a10, a11);
        check(re == rg && std::memcmp(oxe.data(), oxg.data(), (n + 1) * 8) == 0 &&
              std::memcmp(oye.data(), oyg.data(), (n + 1) * 8) == 0, lbl);
        re = detail::scalar_lehmer2_add_eq(oxe.data(), oye.data(), x.data(), y.data(), n, a00, a01, a10, a11);
        rg = h.ops.lehmer2_add_eq(oxg.data(), oyg.data(), x.data(), y.data(), n, a00, a01, a10, a11);
        check(re == rg && std::memcmp(oxe.data(), oxg.data(), (n + 1) * 8) == 0 &&
              std::memcmp(oye.data(), oyg.data(), (n + 1) * 8) == 0, lbl);
    }

    Stats after = stats();
    check(after.add_n > before.add_n && after.sub_n > before.sub_n && after.cmp > before.cmp &&
          after.mul_1 > before.mul_1 && after.addmul_1 > before.addmul_1 && after.submul_1 > before.submul_1 &&
          after.lehmer2_eq > before.lehmer2_eq && after.lehmer2_add_eq > before.lehmer2_add_eq,
          "stats confirm selected adapter path");
    std::printf("HAL_BACKEND %-9s add_n=%llu sub_n=%llu cmp=%llu mul_1=%llu addmul_1=%llu submul_1=%llu lehmer2=%llu\n",
                h.name,
                (unsigned long long)(after.add_n - before.add_n),
                (unsigned long long)(after.sub_n - before.sub_n),
                (unsigned long long)(after.cmp - before.cmp),
                (unsigned long long)(after.mul_1 - before.mul_1),
                (unsigned long long)(after.addmul_1 - before.addmul_1),
                (unsigned long long)(after.submul_1 - before.submul_1),
                (unsigned long long)(after.lehmer2_eq - before.lehmer2_eq));
    if (g_fails == local_fails_before) std::printf("HAL_DIFF OK backend=%s\n", h.name);
    else std::printf("HAL_DIFF FAIL backend=%s\n", h.name);
}

#if !defined(GJ_HAL_NO_GMP)
static void digits52_to_mpz(mpz_t z, const u64 *d, std::size_t n, u64 top) {
    mpz_set_ui(z, (unsigned long)(top >> 32));
    mpz_mul_2exp(z, z, 32);
    mpz_add_ui(z, z, (unsigned long)(top & 0xffffffffu));
    for (std::size_t i = n; i-- > 0;) {
        mpz_mul_2exp(z, z, 20);
        mpz_add_ui(z, z, (unsigned long)(d[i] >> 32));
        mpz_mul_2exp(z, z, 32);
        mpz_add_ui(z, z, (unsigned long)(d[i] & 0xffffffffu));
    }
}
#endif

static bool testIfma52(const Hal &h) {
    bool hw = false;
    const bool canTry = h.caps.avx512ifma && h.ops.mul_1_52 && h.ops.addmul_1_52;
    const std::size_t lens[] = {0, 1, 7, 8, 9, 15, 16, 17, 31, 64, 129};
    for (std::size_t ni = 0; ni < sizeof(lens) / sizeof(lens[0]); ++ni) {
        std::size_t n = lens[ni];
        std::vector<u64> a(n), r0(n), e(n), g(n), e2, g2;
        for (int mode = 0; mode < 3; ++mode) {
            if (mode == 0) { fill_random(a, kIfmaDigitMask); fill_random(r0, kIfmaDigitMask); }
            else if (mode == 1) { fill_edges(a, 0); fill_edges(r0, 0); for (auto &x : a) x &= kIfmaDigitMask; for (auto &x : r0) x &= kIfmaDigitMask; }
            else { fill_edges(a, 1); fill_edges(r0, 2); for (auto &x : a) x &= kIfmaDigitMask; for (auto &x : r0) x &= kIfmaDigitMask; }
            u64 c = (mode == 0) ? (next64() & kIfmaDigitMask) : (mode == 1 ? kIfmaDigitMask : 1);

            u64 ce = detail::scalar_mul_1_52(e.data(), a.data(), n, c);
            u64 cg = ce;
            if (canTry) {
                u64 before = stats().mul_1_52;
                cg = h.ops.mul_1_52(g.data(), a.data(), n, c);
                hw = hw || (stats().mul_1_52 > before);
                check(ce == cg && (n == 0 || std::memcmp(e.data(), g.data(), n * 8) == 0), "ifma52 mul_1 vs scalar52");
            }
            e2 = r0; g2 = r0;
            u64 cea = detail::scalar_addmul_1_52(e2.data(), a.data(), n, c);
            u64 cga = cea;
            if (canTry) {
                u64 before = stats().addmul_1_52;
                cga = h.ops.addmul_1_52(g2.data(), a.data(), n, c);
                hw = hw || (stats().addmul_1_52 > before);
                check(cea == cga && (n == 0 || std::memcmp(e2.data(), g2.data(), n * 8) == 0), "ifma52 addmul_1 vs scalar52");
            }
#if !defined(GJ_HAL_NO_GMP)
            {
                mpz_t za, zc, zval, zgot, zr0;
                mpz_inits(za, zc, zval, zgot, zr0, nullptr);
                digits52_to_mpz(za, a.data(), n, 0);
                mpz_set_ui(zc, (unsigned long)(c >> 32));
                mpz_mul_2exp(zc, zc, 32);
                mpz_add_ui(zc, zc, (unsigned long)(c & 0xffffffffu));
                mpz_mul(zval, za, zc);
                digits52_to_mpz(zgot, e.data(), n, ce);
                check(mpz_cmp(zval, zgot) == 0, "scalar52 mul_1 vs GMP mpz");
                digits52_to_mpz(zr0, r0.data(), n, 0);
                mpz_add(zval, zval, zr0);
                digits52_to_mpz(zgot, e2.data(), n, cea);
                check(mpz_cmp(zval, zgot) == 0, "scalar52 addmul_1 vs GMP mpz");
                if (canTry) {
                    mpz_mul(zval, za, zc);
                    digits52_to_mpz(zgot, g.data(), n, cg);
                    check(mpz_cmp(zval, zgot) == 0, "ifma52 mul_1 vs GMP mpz");
                    mpz_add(zval, zval, zr0);
                    digits52_to_mpz(zgot, g2.data(), n, cga);
                    check(mpz_cmp(zval, zgot) == 0, "ifma52 addmul_1 vs GMP mpz");
                }
                mpz_clears(za, zc, zval, zgot, zr0, nullptr);
            }
#endif
        }
    }
    if (hw) std::printf("HAL_IFMA52 TESTED backend=avx512 kernel=vpmadd52luq/huq\n");
    else if (h.caps.avx512ifma) std::printf("HAL_IFMA52 NOT_DISPATCHED (caps true but selected backend=%s)\n", h.name);
    else std::printf("HAL_IFMA52 UNAVAILABLE cpu/os lacks avx512ifma (not tested, not faked)\n");
    return hw;
}

static bool testNeon(const Hal &h) {
    if (h.id != BackendId::Neon) {
        std::printf("HAL_NEON UNAVAILABLE selected=%s (not tested, not faked)\n", h.name);
        return false;
    }
#if GJ_HAL_ARM64
    check(h.ops.add_n == &detail::t_neon_add_n, "neon add_n wired");
    check(h.ops.sub_n == &detail::t_neon_sub_n, "neon sub_n wired");
    check(h.ops.cmp == &detail::t_neon_cmp, "neon cmp wired");
    check(h.ops.mul_1 == &detail::t_neon_mul_1, "neon mul_1 wired");
    check(h.ops.addmul_1 == &detail::t_neon_addmul_1, "neon addmul_1 wired");
    check(h.ops.submul_1 == &detail::t_neon_submul_1, "neon submul_1 wired");
#endif
    runDifferential(h, "neon add/sub/cmp/mul differential");
    u64 before = stats().add_n;
    std::vector<u64> a(17), b(17), r(17);
    fill_random(a); fill_random(b);
    u64 c = h.ops.add_n(r.data(), a.data(), b.data(), a.size());
    check(stats().add_n == before + 1, "neon add_n dispatch count");
    (void)c;
    // Confirm the multiply kernels are reached through the NEON trampolines
    // (runDifferential already checked their results and stats increments).
    std::printf("HAL_NEON TESTED backend=neon kernels=add_n,sub_n,cmp,mul_1,addmul_1,submul_1; lehmer2=scalar\n");
    return true;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Capabilities caps = detectCapabilities();
    std::printf("HAL_V04 caps arch=%s scalar=%d x86_asm=%d bmi2=%d adx=%d avx2=%d avx512f=%d avx512ifma=%d neon=%d\n",
                caps.arch, (int)caps.scalar, (int)caps.x86_asm, (int)caps.bmi2, (int)caps.adx,
                (int)caps.avx2, (int)caps.avx512f, (int)caps.avx512ifma, (int)caps.arm_neon);

    // HAL-01: scalar reference ops work standalone (no asm path).
    {
        Selection ss = resolveSelection("scalar", caps, false);
        Hal scalar = makeHal(ss, caps, nullptr);
        check(scalar.id == BackendId::Scalar && std::strcmp(scalar.name, "scalar") == 0, "scalar select");
        resetStats();
        runDifferential(scalar, "scalar reference differential");
        u64 before = stats().mul_1;
        std::vector<u64> a(9), r(9);
        fill_random(a);
        u64 c = scalar.ops.mul_1(r.data(), a.data(), a.size(), 0x123456789abcdefULL);
        check(stats().mul_1 == before + 1 && c == detail::scalar_mul_1(r.data(), a.data(), a.size(), 0x123456789abcdefULL), "scalar ops stats");
    }
    checkScalarAgainstGmp();

    // HAL-02: runtime detection and switch behavior (including bogus -> auto).
    BoundHal autoHal = chooseHal("auto");
    std::printf("HAL_SELECT requested=auto selected=%s fallback=%d reason=%s\n",
                autoHal.hal.name, (int)autoHal.sel.fallback, autoHal.sel.reason);
    check(autoHal.hal.ops.add_n && autoHal.hal.ops.mul_1 && autoHal.hal.ops.lehmer2_eq, "auto ops populated");
    BackendId autoId = autoHal.sel.id;

    const char *switches[] = {"auto", "scalar", "avx2", "avx512", "bmi2adx", "base", "neon", "bogus", "not-a-backend", ""};
    for (std::size_t i = 0; i < sizeof(switches) / sizeof(switches[0]); ++i) {
        BoundHal bh = chooseHal(switches[i]);
        bool validUnspportedFallback = false;
        const char *sw = switches[i];
        bool known = (std::strcmp(sw, "auto") == 0 || std::strcmp(sw, "scalar") == 0 || std::strcmp(sw, "avx2") == 0 ||
                      std::strcmp(sw, "avx512") == 0 || std::strcmp(sw, "bmi2adx") == 0 || std::strcmp(sw, "base") == 0 ||
                      std::strcmp(sw, "neon") == 0 || sw[0] == '\0');
        if (!known) validUnspportedFallback = bh.sel.fallback && bh.sel.id == autoId;
        else if (std::strcmp(sw, "scalar") == 0) validUnspportedFallback = (bh.sel.id == BackendId::Scalar);
        else if (std::strcmp(sw, "avx2") == 0) validUnspportedFallback = bh.sel.id == BackendId::Avx2 || (bh.sel.fallback && bh.sel.id == autoId);
        else if (std::strcmp(sw, "avx512") == 0) validUnspportedFallback = bh.sel.id == BackendId::Avx512Ifma || (bh.sel.fallback && bh.sel.id == autoId);
        else validUnspportedFallback = bh.sel.id == autoId || !bh.sel.fallback;
        check(validUnspportedFallback, "switch resolution/fallback");
        std::printf("HAL_SELECT requested=%-12s selected=%-9s fallback=%d reason=%s\n",
                    sw[0] ? sw : "(empty)", bh.hal.name, (int)bh.sel.fallback, bh.sel.reason);
    }

    // Environment switch and illegal env fallback.
#if defined(_WIN32)
    _putenv_s("GJ_HAL_BACKEND", "bogus");
#else
    setenv("GJ_HAL_BACKEND", "bogus", 1);
#endif
    {
        BoundHal envBogus = chooseHal(nullptr);
        check(envBogus.sel.fallback && envBogus.sel.id == autoId, "env bogus fallback auto");
        std::printf("HAL_SELECT env=GJ_HAL_BACKEND=bogus selected=%s fallback=%d reason=%s\n",
                    envBogus.hal.name, (int)envBogus.sel.fallback, envBogus.sel.reason);
    }
#if defined(_WIN32)
    _putenv_s("GJ_HAL_BACKEND", "");
#else
    unsetenv("GJ_HAL_BACKEND");
#endif

    // HAL-03: differential across every available backend + stats path confirmation.
    resetStats();
    runDifferential(autoHal.hal, "auto backend differential");
    {
        BoundHal sc = chooseHal("scalar");
        runDifferential(sc.hal, "scalar backend differential");
        BoundHal bse = chooseHal("base");
        if (bse.sel.id == BackendId::X86Base) runDifferential(bse.hal, "base backend differential");
        else std::printf("HAL_BACKEND base skipped fallback=%d reason=%s\n", (int)bse.sel.fallback, bse.sel.reason);
        BoundHal b2a = chooseHal("bmi2adx");
        if (b2a.sel.id == BackendId::Bmi2Adx) runDifferential(b2a.hal, "bmi2adx backend differential");
        else std::printf("HAL_BACKEND bmi2adx skipped fallback=%d reason=%s\n", (int)b2a.sel.fallback, b2a.sel.reason);
        BoundHal ax2 = chooseHal("avx2");
        if (ax2.sel.id == BackendId::Avx2) runDifferential(ax2.hal, "avx2 backend differential");
        else std::printf("HAL_BACKEND avx2 skipped fallback=%d reason=%s\n", (int)ax2.sel.fallback, ax2.sel.reason);
        BoundHal ax5 = chooseHal("avx512");
        if (ax5.sel.id == BackendId::Avx512Ifma) {
#if GJ_HAL_X86
            check(ax5.hal.ops.add_n == &detail::t_avx512_add_n, "avx512 add_n wired");
            check(ax5.hal.ops.sub_n == &detail::t_avx512_sub_n, "avx512 sub_n wired");
            check(ax5.hal.ops.cmp == &detail::t_avx512_cmp, "avx512 cmp wired");
            check(ax5.hal.ops.mul_1 == &detail::t_avx512_mul_1, "avx512 mul_1 wired");
            check(ax5.hal.ops.addmul_1 == &detail::t_avx512_addmul_1, "avx512 addmul_1 wired");
            check(ax5.hal.ops.submul_1 == &detail::t_avx512_submul_1, "avx512 submul_1 wired");
            u64 b_add = stats().add_n, b_sub = stats().sub_n, b_cmp = stats().cmp;
            u64 b_mul = stats().mul_1, b_am = stats().addmul_1, b_sm = stats().submul_1;
            std::vector<u64> x(17), y(17), z(17);
            fill_random(x); fill_random(y); fill_random(z);
            u64 sink = ax5.hal.ops.add_n(z.data(), x.data(), y.data(), 17);
            sink ^= ax5.hal.ops.sub_n(z.data(), x.data(), y.data(), 17);
            sink ^= (u64)ax5.hal.ops.cmp(x.data(), y.data(), 17);
            sink ^= ax5.hal.ops.mul_1(z.data(), x.data(), 17, next64());
            sink ^= ax5.hal.ops.addmul_1(z.data(), x.data(), 17, next64());
            sink ^= ax5.hal.ops.submul_1(z.data(), x.data(), 17, next64());
            (void)sink;
            check(stats().add_n == b_add + 1 && stats().sub_n == b_sub + 1 && stats().cmp == b_cmp + 1 &&
                  stats().mul_1 == b_mul + 1 && stats().addmul_1 == b_am + 1 && stats().submul_1 == b_sm + 1,
                  "avx512 per-op dispatch counts");
            std::printf("HAL_AVX512 TESTED backend=avx512 kernels=add_n,sub_n,cmp,mul_1,addmul_1,submul_1; lehmer2=scalar\n");
#endif
            runDifferential(ax5.hal, "avx512 backend differential");
        } else std::printf("HAL_BACKEND avx512 skipped fallback=%d reason=%s\n", (int)ax5.sel.fallback, ax5.sel.reason);
    }

    // HAL-04: IFMA52 mul_1/addmul_1 on hardware; clear unverified note otherwise.
    bool ifmaTested = false;
    {
        BoundHal ax5 = chooseHal("avx512");
        if (ax5.sel.id == BackendId::Avx512Ifma) ifmaTested = testIfma52(ax5.hal);
        else {
            testIfma52(autoHal.hal);
            std::printf("HAL_IFMA52 UNAVAILABLE selected=%s (avx512 unavailable on this host)\n", ax5.hal.name);
        }
    }

    // HAL-05: ARM64 NEON path (also confirms safe fallback on x86 without NEON).
    bool neonTested = false;
    {
        BoundHal nh = chooseHal("neon");
        neonTested = testNeon(nh.hal);
    }

    std::printf("GJ_HAL_V04 %s fails=%d checks=%d auto=%s ifma52=%s neon=%s\n",
                g_fails == 0 ? "OK" : "FAIL", g_fails, g_checks, autoHal.hal.name,
                ifmaTested ? "tested" : "unavailable", neonTested ? "tested" : "unavailable");
    return g_fails == 0 ? 0 : 1;
}
