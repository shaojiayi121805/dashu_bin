// GJ-ASM v0.1 correctness test: every wrapper vs GMP raw mpn (and Lehmer vs scalar ref).
#include "gj_asm.h"
#include <gmp.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>

using namespace gjasm;

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd() {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return x;
}

static void fill_rand(u64 *p, size_t n, int mode) {
    for (size_t i = 0; i < n; ++i) {
        u64 v = rnd();
        if (mode == 1) v = 0;
        else if (mode == 2) v = ~(u64)0;
        else if (mode == 3) v = (i & 1) ? ~(u64)0 : 0;
        else if (mode == 4) v = (v & 0x3) ? (u64)0 : v; // sparse high zeros
        p[i] = v;
    }
}

struct Ctx {
    const char *tag;
    long long cases = 0;
    long long fails = 0;
    void fail(const char *what, size_t n, size_t extra = 0) {
        ++fails;
        if (fails <= 30)
            std::printf("FAIL %s: %s n=%zu extra=%zu\n", tag, what, n, extra);
    }
};

int main() {
    Ctx C;
    C.tag = backendName(activeBackend());
    const CpuInfo &ci = cpuInfo();
    std::printf("GJ_ASM_TEST backend=%s cpu_bmi2=%d cpu_adx=%d\n",
                C.tag, ci.bmi2 ? 1 : 0, ci.adx ? 1 : 0);

    const size_t MAXN = 320;
    std::vector<u64> a(MAXN + 2), b(MAXN + 2), r1(MAXN * 2 + 4), r2(MAXN * 2 + 4);
    std::vector<u64> ga(MAXN + 2), gb(MAXN + 2);

    // basic add_n / sub_n / cmp across sizes 0..MAXN and modes
    for (size_t n = 0; n <= MAXN; ++n) {
        for (int mode = 0; mode < 5; ++mode) {
            fill_rand(a.data(), n, mode);
            fill_rand(b.data(), n, mode == 0 ? 0 : (mode + 1) % 5);
            if (n > 0 && mode == 0) {
                // inject exact boundaries
                b[0] = ~(u64)0 - a[0];
                if (n > 1) b[n - 1] = rnd();
            }
            for (size_t i = 0; i < n; ++i) { ga[i] = a[i]; gb[i] = b[i]; }
            for (size_t i = 0; i < n + 1; ++i) { r1[i] = rnd(); r2[i] = r1[i]; }

            u64 c1 = add_n(r1.data(), a.data(), b.data(), n);
            u64 c2 = n ? mpn_add_n(r2.data(), ga.data(), gb.data(), n) : 0;
            ++C.cases;
            if (c1 != c2 || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                C.fail("add_n", n, mode);

            u64 s1 = sub_n(r1.data(), a.data(), b.data(), n);
            u64 s2 = n ? mpn_sub_n(r2.data(), ga.data(), gb.data(), n) : 0;
            ++C.cases;
            if (s1 != s2 || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                C.fail("sub_n", n, mode);

            int k1 = cmp(a.data(), b.data(), n);
            int k2 = n ? mpn_cmp(ga.data(), gb.data(), n) : 0;
            ++C.cases;
            if ((k1 > 0) - (k1 < 0) != (k2 > 0) - (k2 < 0))
                C.fail("cmp", n, mode);
        }
    }

    // mul_1 / addmul_1 / submul_1
    for (size_t n = 0; n <= MAXN; ++n) {
        for (int mode = 0; mode < 5; ++mode) {
            fill_rand(a.data(), n, mode);
            if (n > 0 && mode == 0) a[n / 2] = ~(u64)0;
            u64 mult = (mode == 1) ? 0 : (mode == 2 ? ~(u64)0 : rnd());
            for (size_t i = 0; i < n; ++i) ga[i] = a[i];

            // mul_1
            for (size_t i = 0; i < n + 1; ++i) { r1[i] = rnd(); r2[i] = r1[i]; }
            u64 c1 = mul_1(r1.data(), a.data(), n, mult);
            u64 c2 = n ? mpn_mul_1(r2.data(), ga.data(), n, mult) : 0;
            ++C.cases;
            if (c1 != c2 || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                C.fail("mul_1", n, mode);

            // addmul_1
            fill_rand(b.data(), n, (mode + 2) % 5);
            for (size_t i = 0; i < n; ++i) gb[i] = b[i];
            for (size_t i = 0; i < n + 1; ++i) { r1[i] = rnd(); r2[i] = r1[i]; }
            c1 = addmul_1(r1.data(), a.data(), n, mult);
            c2 = n ? mpn_addmul_1(r2.data(), ga.data(), n, mult) : 0;
            // mpn_addmul_1 adds into r2 initialized to r1; need r2=r1 before call (done)
            ++C.cases;
            if (c1 != c2 || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                C.fail("addmul_1", n, mode);

            // submul_1: compare outputs and GMP-compatible borrow limb exactly.
            for (size_t i = 0; i < n; ++i) gb[i] = b[i];
            for (size_t i = 0; i < n + 1; ++i) { r1[i] = rnd(); r2[i] = r1[i]; }
            c1 = submul_1(r1.data(), a.data(), n, mult);
            c2 = n ? mpn_submul_1(r2.data(), ga.data(), n, mult) : 0;
            ++C.cases;
            if (c1 != c2 || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                C.fail("submul_1", n, mode);
        }
    }

    // mul_basecase
    for (size_t na = 1; na <= 48; ++na) {
        for (size_t nb = 1; nb <= 48; nb += (nb < 8 ? 1 : 7)) {
            std::vector<u64> A(na), B(nb), R(na + nb + 2), G(na + nb + 2);
            fill_rand(A.data(), na, na % 5);
            fill_rand(B.data(), nb, (na + nb) % 5);
            for (auto &x : R) x = rnd();
            for (auto &x : G) x = rnd();
            mul_basecase(R.data(), A.data(), na, B.data(), nb);
            if (na >= nb) mpn_mul(G.data(), A.data(), na, B.data(), nb);
            else mpn_mul(G.data(), B.data(), nb, A.data(), na);
            ++C.cases;
            if (std::memcmp(R.data(), G.data(), (na + nb) * 8) != 0)
                C.fail("mul_basecase", na, nb);
        }
    }

    // bigger basecase sizes, rectangular + square
    size_t sizes[] = {63, 64, 65, 100, 127, 128, 129, 200, 256, 300};
    for (size_t na : sizes) {
        for (size_t nb : { (size_t)7, (size_t)16, (size_t)33, (size_t)64 }) {
            if (nb > na) continue;
            std::vector<u64> A(na), B(nb), R(na + nb + 2), G(na + nb + 2);
            fill_rand(A.data(), na, 0);
            fill_rand(B.data(), nb, 0);
            mul_basecase(R.data(), A.data(), na, B.data(), nb);
            if (na >= nb) mpn_mul(G.data(), A.data(), na, B.data(), nb);
            else mpn_mul(G.data(), B.data(), nb, A.data(), na);
            ++C.cases;
            if (std::memcmp(R.data(), G.data(), (na + nb) * 8) != 0)
                C.fail("mul_basecase_big", na, nb);
        }
    }

    // Lehmer 2x2 vs scalar reference
    for (size_t n = 1; n <= 64; ++n) {
        for (int rep = 0; rep < 12; ++rep) {
            std::vector<u64> x(n), y(n), ox1(n + 1), oy1(n + 1), ox2(n + 1), oy2(n + 1);
            fill_rand(x.data(), n, rep % 5);
            fill_rand(y.data(), n, (rep + 1) % 5);
            u64 a00 = (rep & 1) ? (rnd() & 0xFFFF) : rnd();
            u64 a01 = (rep & 1) ? (rnd() & 0xFFFF) : rnd();
            u64 a10 = (rep & 1) ? (rnd() & 0xFFFF) : rnd();
            u64 a11 = (rep & 1) ? (rnd() & 0xFFFF) : rnd();
            if (rep % 4 == 0) { a00 = 1; a01 = 0; a10 = 0; a11 = 1; }
            int k1 = lehmer2_eq(ox1.data(), oy1.data(), x.data(), y.data(), n, a00, a01, a10, a11);
            int k2 = detail::scalar_lehmer2_eq(ox2.data(), oy2.data(), x.data(), y.data(), n, a00, a01, a10, a11);
            ++C.cases;
            if (k1 != k2 || std::memcmp(ox1.data(), ox2.data(), (n + 1) * 8) != 0 ||
                std::memcmp(oy1.data(), oy2.data(), (n + 1) * 8) != 0)
                C.fail("lehmer2_eq", n, rep);

            k1 = lehmer2_add_eq(ox1.data(), oy1.data(), x.data(), y.data(), n, a00, a01, a10, a11);
            k2 = detail::scalar_lehmer2_add_eq(ox2.data(), oy2.data(), x.data(), y.data(), n, a00, a01, a10, a11);
            ++C.cases;
            if (k1 != k2 || std::memcmp(ox1.data(), ox2.data(), (n + 1) * 8) != 0 ||
                std::memcmp(oy1.data(), oy2.data(), (n + 1) * 8) != 0)
                C.fail("lehmer2_add_eq", n, rep);
        }
    }

    // ---- v0.2 additions ----
    // add_nc / sub_nc with carry/borrow in 0,1
    for (size_t n = 0; n <= 96; ++n) {
        for (int mode = 0; mode < 4; ++mode) {
            fill_rand(a.data(), n, mode);
            fill_rand(b.data(), n, (mode + 1) % 4);
            for (u64 cin = 0; cin <= 1; ++cin) {
                for (size_t i = 0; i < n + 1; ++i) { r1[i] = rnd(); r2[i] = r1[i]; }
                u64 c1 = add_nc(r1.data(), a.data(), b.data(), n, cin);
                u64 c2 = detail::scalar_add_nc(r2.data(), a.data(), b.data(), n, cin);
                ++C.cases;
                if (c1 != c2 || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                    C.fail("add_nc", n, mode * 2 + (size_t)cin);
                for (size_t i = 0; i < n + 1; ++i) { r1[i] = rnd(); r2[i] = r1[i]; }
                u64 s1 = sub_nc(r1.data(), a.data(), b.data(), n, cin);
                u64 s2 = detail::scalar_sub_nc(r2.data(), a.data(), b.data(), n, cin);
                ++C.cases;
                if (s1 != s2 || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                    C.fail("sub_nc", n, mode * 2 + (size_t)cin);
            }
        }
    }

    // submul1u vs GMP mpn_submul_1 borrow-limb composition
    for (size_t n = 0; n <= 96; ++n) {
        for (int mode = 0; mode < 4; ++mode) {
            fill_rand(a.data(), n, mode);
            u64 q = (mode == 1) ? 0 : (mode == 2 ? ~(u64)0 : rnd());
            std::vector<u64> un1(n + 1), un2(n + 1);
            for (size_t i = 0; i <= n; ++i) { un1[i] = rnd(); un2[i] = un1[i]; }
            u64 got = submul1u(un1.data(), a.data(), n, q);
            u64 top = un2[n];
            u64 br = n ? mpn_submul_1(un2.data(), a.data(), n, q) : 0;
            un2[n] = top - br;
            u64 want = (top < br) ? 1u : 0u;
            ++C.cases;
            if (got != want || std::memcmp(un1.data(), un2.data(), (n + 1) * 8) != 0)
                C.fail("submul1u", n, mode);
        }
    }

    // lshift / rshift vs GMP (cnt 1..63) and copy semantics for cnt=0
    for (size_t n = 0; n <= 160; ++n) {
        for (int mode = 0; mode < 3; ++mode) {
            fill_rand(a.data(), n, mode);
            for (unsigned cnt = 0; cnt < 64; cnt += (n < 8 ? 1 : 7)) {
                for (size_t i = 0; i < n + 1; ++i) r1[i] = r2[i] = rnd();
                u64 lc1 = lshift(r1.data(), a.data(), n, cnt);
                u64 lc2 = detail::scalar_lshift(r2.data(), a.data(), n, cnt);
                ++C.cases;
                if (lc1 != lc2 || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                    C.fail("lshift", n, cnt);
                if (cnt > 0) {
                    u64 g = n ? mpn_lshift(r2.data(), a.data(), n, cnt) : 0;
                    ++C.cases;
                    if (lc1 != g || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                        C.fail("lshift_gmp", n, cnt);
                }
                // in-place alias rp == sp
                for (size_t i = 0; i < n; ++i) r1[i] = a[i];
                u64 al = lshift(r1.data(), r1.data(), n, cnt);
                ++C.cases;
                if (al != lc1 || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0)) {
                    // r2 currently GMP result only for cnt>0; recompute reference
                    std::vector<u64> ref(n ? n : 1);
                    u64 ar = detail::scalar_lshift(ref.data(), a.data(), n, cnt);
                    if (al != ar || (n && std::memcmp(r1.data(), ref.data(), n * 8) != 0))
                        C.fail("lshift_alias", n, cnt);
                }
                for (size_t i = 0; i < n + 1; ++i) r1[i] = r2[i] = rnd();
                u64 rc1 = rshift(r1.data(), a.data(), n, cnt);
                u64 rc2 = detail::scalar_rshift(r2.data(), a.data(), n, cnt);
                ++C.cases;
                if (rc1 != rc2 || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                    C.fail("rshift", n, cnt);
                if (cnt > 0) {
                    u64 g = n ? mpn_rshift(r2.data(), a.data(), n, cnt) : 0;
                    ++C.cases;
                    if (rc1 != g || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                        C.fail("rshift_gmp", n, cnt);
                }
                for (size_t i = 0; i < n; ++i) r1[i] = a[i];
                u64 ar = rshift(r1.data(), r1.data(), n, cnt);
                std::vector<u64> ref(n ? n : 1);
                u64 rr = detail::scalar_rshift(ref.data(), a.data(), n, cnt);
                ++C.cases;
                if (ar != rr || (n && std::memcmp(r1.data(), ref.data(), n * 8) != 0))
                    C.fail("rshift_alias", n, cnt);
            }
        }
    }

    // divrem_1 vs GMP mpz division for arbitrary nonzero divisor
    {
        mpz_t zn, zq, zd, zr;
        mpz_init(zn); mpz_init(zq); mpz_init(zd); mpz_init(zr);
        for (size_t n = 0; n <= 80; ++n) {
            for (int mode = 0; mode < 4; ++mode) {
                fill_rand(a.data(), n, mode);
                u64 d = (mode == 1) ? 1 : (mode == 2 ? ~(u64)0 : (rnd() | 1));
                if (mode == 3 && n > 0) d = (rnd() & ((u64)1 << 63)) | 1;
                for (size_t i = 0; i <= n + 1; ++i) r1[i] = r2[i] = rnd();
                u64 rem = divrem_1(r1.data(), a.data(), n, d);
                std::vector<u64> qref(n + 2, 0);
                u64 rem2 = detail::scalar_divrem_1(qref.data(), a.data(), n, d);
                ++C.cases;
                if (rem != rem2 || (n && std::memcmp(r1.data(), qref.data(), n * 8) != 0))
                    C.fail("divrem_1_scalar", n, mode);
                mpz_import(zn, n, -1, 8, 0, 0, a.data());
                mpz_import(zd, 1, -1, 8, 0, 0, &d);
                mpz_tdiv_qr(zq, zr, zn, zd);
                u64 gr = 0;
                size_t rcnt = 0;
                mpz_export(&gr, &rcnt, -1, 8, 0, 0, zr);
                size_t cnt = 0;
                std::vector<u64> gq(n + 2, 0);
                mpz_export(gq.data(), &cnt, -1, 8, 0, 0, zq);
                ++C.cases;
                if ((rcnt ? gr : 0) != rem || (n && std::memcmp(r1.data(), gq.data(), n * 8) != 0))
                    C.fail("divrem_1_gmp", n, mode);
            }
        }
        mpz_clear(zn); mpz_clear(zq); mpz_clear(zd); mpz_clear(zr);
    }

    // mul (Karatsuba/basecase driver) and sqr vs GMP mpn_mul
    {
        const size_t msizes[] = {1, 2, 7, 16, 31, 32, 33, 40, 48, 63, 64, 65, 96, 100, 127, 128, 129, 200, 256, 300, 512, 700, 1024};
        for (size_t na : msizes) {
            for (size_t nb : { (size_t)1, (size_t)7, (size_t)16, (size_t)31, (size_t)32, (size_t)33, (size_t)64, (size_t)100, (size_t)257 }) {
                if (nb > na) continue;
                std::vector<u64> A(na), B(nb), R(na + nb + 4), G(na + nb + 4);
                fill_rand(A.data(), na, 0);
                fill_rand(B.data(), nb, 0);
                for (auto &x : R) x = rnd();
                for (auto &x : G) x = rnd();
                mul(R.data(), A.data(), na, B.data(), nb);
                mpn_mul(G.data(), A.data(), na, B.data(), nb);
                ++C.cases;
                if (std::memcmp(R.data(), G.data(), (na + nb) * 8) != 0)
                    C.fail("mul", na, nb);
            }
            std::vector<u64> A(na), R(2 * na + 4), G(2 * na + 4);
            fill_rand(A.data(), na, 0);
            sqr(R.data(), A.data(), na);
            mpn_mul(G.data(), A.data(), na, A.data(), na);
            ++C.cases;
            if (std::memcmp(R.data(), G.data(), 2 * na * 8) != 0)
                C.fail("sqr", na, 0);
        }
    }

    // in-place alias checks (r == a or r == b) for elementwise limb operations
    for (size_t n = 1; n <= 128; ++n) {
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<u64> A(n + 2), B(n + 2), X(n + 2), Y(n + 2), ref(n + 2);
            fill_rand(A.data(), n + 2, rep);
            fill_rand(B.data(), n, rep + 1);
            u64 c = (u64)rep & 1u;
            // add_nc r==a / r==b
            ref = A;
            u64 want = detail::scalar_add_nc(ref.data(), A.data(), B.data(), n, c);
            X = A; u64 got = add_nc(X.data(), X.data(), B.data(), n, c);
            ++C.cases;
            if (got != want || std::memcmp(X.data(), ref.data(), (n + 2) * 8) != 0) C.fail("alias_add_nc_a", n, rep);
            Y = B; got = add_nc(Y.data(), A.data(), Y.data(), n, c);
            ++C.cases;
            if (got != want || std::memcmp(Y.data(), ref.data(), n * 8) != 0) C.fail("alias_add_nc_b", n, rep);
            // sub_nc r==a / r==b
            ref = A;
            want = detail::scalar_sub_nc(ref.data(), A.data(), B.data(), n, c);
            X = A; u64 got2 = sub_nc(X.data(), X.data(), B.data(), n, c);
            ++C.cases;
            if (got2 != want || std::memcmp(X.data(), ref.data(), (n + 2) * 8) != 0) C.fail("alias_sub_nc_a", n, rep);
            Y = B; got2 = sub_nc(Y.data(), A.data(), Y.data(), n, c);
            ++C.cases;
            if (got2 != want || std::memcmp(Y.data(), ref.data(), n * 8) != 0) C.fail("alias_sub_nc_b", n, rep);
            // mul_1 / addmul_1 / submul_1 r==a
            fill_rand(A.data(), n + 2, rep);
            u64 q = (u64)(n * 0x9E3779B97F4A7C15ULL + rep);
            ref = A;
            u64 wm = detail::scalar_mul_1(ref.data(), A.data(), n, q);
            X = A; u64 gm = mul_1(X.data(), X.data(), n, q);
            ++C.cases;
            if (gm != wm || std::memcmp(X.data(), ref.data(), (n + 2) * 8) != 0) C.fail("alias_mul_1", n, rep);
            fill_rand(A.data(), n + 2, rep);
            ref = A;
            u64 wa = detail::scalar_addmul_1(ref.data(), A.data(), n, q);
            X = A; u64 ga = addmul_1(X.data(), X.data(), n, q);
            ++C.cases;
            if (ga != wa || std::memcmp(X.data(), ref.data(), (n + 2) * 8) != 0) C.fail("alias_addmul_1", n, rep);
            fill_rand(A.data(), n + 2, rep);
            ref = A;
            u64 ws = detail::scalar_submul_1(ref.data(), A.data(), n, q);
            X = A; u64 gs = submul_1(X.data(), X.data(), n, q);
            ++C.cases;
            if (gs != ws || std::memcmp(X.data(), ref.data(), (n + 2) * 8) != 0) C.fail("alias_submul_1", n, rep);
            // submul1u un==v
            fill_rand(A.data(), n, rep);
            ref.assign(n + 1, 0); for (size_t i = 0; i < n; ++i) ref[i] = A[i];
            X.assign(n + 1, 0); for (size_t i = 0; i < n; ++i) X[i] = A[i];
            u64 wr = detail::scalar_submul1u(ref.data(), ref.data(), n, q);
            u64 gr = submul1u(X.data(), X.data(), n, q);
            ++C.cases;
            if (gr != wr || std::memcmp(X.data(), ref.data(), (n + 1) * 8) != 0) C.fail("alias_submul1u", n, rep);
            // divrem_1 qp==up
            fill_rand(A.data(), n + 2, rep);
            u64 d = (rep == 0 ? 3 : (rnd() | 1));
            ref = A;
            u64 wrem = detail::scalar_divrem_1(ref.data(), ref.data(), n, d);
            X = A; u64 grem = divrem_1(X.data(), X.data(), n, d);
            ++C.cases;
            if (grem != wrem || std::memcmp(X.data(), ref.data(), (n + 2) * 8) != 0) C.fail("alias_divrem_1", n, rep);
        }
    }

    // general divrem vs GMP mpz division (normalized Knuth D driver)
    {
        mpz_t zn, zd, zq, zr;
        mpz_init(zn); mpz_init(zd); mpz_init(zq); mpz_init(zr);
        const size_t dns[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 80};
        for (size_t dn : dns) {
            for (int rep = 0; rep < 12; ++rep) {
                std::vector<u64> D(dn), U(dn + 80), Q(dn + 82), R(dn + 2);
                fill_rand(D.data(), dn, rep % 4);
                if (D[dn - 1] == 0) D[dn - 1] = (rep & 1) ? 1u : 0x8000000000000000ULL;
                // Force both normalized (top bit set) and unnormalized divisors.
                if (rep % 3 == 1) D[dn - 1] |= 0x8000000000000000ULL;
                if (rep % 3 == 2) D[dn - 1] &= 0x7FFFFFFFFFFFFFFFULL;
                if (D[dn - 1] == 0) D[dn - 1] = 1;
                size_t un;
                if (rep == 0) un = dn - 1;               // dividend < divisor
                else if (rep == 1) un = dn;              // same length
                else if (rep == 2) un = dn + 1;
                else un = dn + 1 + (rnd() % 60);
                fill_rand(U.data(), un, (rep / 2) % 4);
                if (rep >= 4 && rep % 2 == 0 && un > 0) {
                    // Make U close to D * B^(un-dn) to hit large quotient digits.
                    for (size_t i = 0; i < un; ++i) U[i] = rnd();
                    if (un >= dn) {
                        for (size_t i = 0; i < dn; ++i) U[un - dn + i] = D[i];
                        U[un - 1] ^= (u64)1 << (rnd() % 64);
                    }
                }
                for (size_t i = 0; i < Q.size(); ++i) Q[i] = rnd();
                for (size_t i = 0; i < R.size(); ++i) R[i] = rnd();
                size_t qlen = divrem(Q.data(), R.data(), U.data(), un, D.data(), dn);
                // GMP reference via mpz
                mpz_import(zn, un, -1, 8, 0, 0, U.data());
                mpz_import(zd, dn, -1, 8, 0, 0, D.data());
                mpz_tdiv_qr(zq, zr, zn, zd);
                std::vector<u64> GQ(un + 2, 0), GR(dn + 2, 0);
                size_t gqc = 0, grc = 0;
                mpz_export(GQ.data(), &gqc, -1, 8, 0, 0, zq);
                mpz_export(GR.data(), &grc, -1, 8, 0, 0, zr);
                size_t want_qlen = (un >= dn) ? (un - dn + 1) : 0;
                ++C.cases;
                if (qlen != want_qlen || (gqc > want_qlen) ||
                    (want_qlen && std::memcmp(Q.data(), GQ.data(), want_qlen * 8) != 0) ||
                    std::memcmp(R.data(), GR.data(), dn * 8) != 0) {
                    C.fail("divrem", dn, rep);
                    if (C.fails <= 3) {
                        std::printf("  divrem dbg un=%zu qlen=%zu want=%zu gqc=%zu grc=%zu\n",
                                    un, qlen, want_qlen, gqc, grc);
                    }
                }
            }
        }
        mpz_clear(zn); mpz_clear(zd); mpz_clear(zq); mpz_clear(zr);
    }

    // kara_finish / lin_sub / lin_add wrappers vs scalar implementation
    for (size_t n = 0; n <= 64; ++n) {
        for (int rep = 0; rep < 5; ++rep) {
            size_t p1len = n + 2;
            size_t highLen = (rep == 0 ? 0 : (size_t)(rnd() % (n + 2)));
            size_t outLen = n + 6;
            std::vector<u64> p1(p1len), hi(highLen), o1(outLen), o2(outLen);
            fill_rand(p1.data(), p1len, 0);
            if (highLen) fill_rand(hi.data(), highLen, 0);
            for (auto &x : o1) x = rnd();
            o2 = o1;
            kara_finish(p1.data(), p1len, hi.data(), highLen, o1.data(), outLen);
            detail::scalar_kara_finish(p1.data(), p1len, hi.data(), highLen, o2.data(), outLen);
            ++C.cases;
            if (std::memcmp(o1.data(), o2.data(), outLen * 8) != 0)
                C.fail("kara_finish", n, rep);

            fill_rand(a.data(), n, 0);
            fill_rand(b.data(), n, 0);
            u64 ca = rnd(), cb = rnd();
            for (size_t i = 0; i < n; ++i) r1[i] = r2[i] = rnd();
            u64 x1 = lin_sub(r1.data(), a.data(), b.data(), n, ca, cb);
            u64 x2 = detail::scalar_lin_sub(r2.data(), a.data(), b.data(), n, ca, cb);
            ++C.cases;
            if (x1 != x2 || (n && std::memcmp(r1.data(), r2.data(), n * 8) != 0))
                C.fail("lin_sub", n, rep);
            for (size_t i = 0; i < n + 2; ++i) r1[i] = r2[i] = rnd();
            lin_add(r1.data(), a.data(), b.data(), n, ca, cb);
            detail::scalar_lin_add(r2.data(), a.data(), b.data(), n, ca, cb);
            ++C.cases;
            if (std::memcmp(r1.data(), r2.data(), (n + 2) * 8) != 0)
                C.fail("lin_add", n, rep);
        }
    }

    std::printf("GJ_ASM_TEST %s fails=%lld cases=%lld\n", C.fails == 0 ? "OK" : "BAD",
                C.fails, C.cases);
    return C.fails == 0 ? 0 : 1;
}