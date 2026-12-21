// Portable scalar smoke for GJ-ASM (no GMP, no x86 asm): checked on
// x86-64, 32-bit x86, aarch64 and big-endian s390x.
#include "gj_asm.h"
#include <cstdio>
#include <cstring>
#include <vector>

using namespace gjasm;

static int bad = 0;
static void expect(bool ok, const char *what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++bad; }
}
static u64 xs(u64 &s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

int main() {
    // add_nc / sub_nc carry/borrow contracts, including input carry.
    {
        u64 a[3] = {~u64(0), 1, 2}, b[3] = {1, 0, 0}, r[3], s[3];
        u64 c = add_nc(r, a, b, 3, 0);
        expect(c == 0 && r[0] == 0 && r[1] == 2 && r[2] == 2, "add_nc0");
        c = add_nc(r, a, b, 3, 1);
        expect(c == 0 && r[0] == 1 && r[1] == 2 && r[2] == 2, "add_nc1");
        u64 d = sub_nc(s, r, b, 3, 0);
        expect(d == 0 && s[0] == 0 && s[1] == 2 && s[2] == 2, "sub_nc0");
        u64 zero[3] = {0, 0, 0};
        d = sub_nc(s, zero, b, 3, 0);
        expect(d == 1 && s[0] == ~u64(0) && s[1] == ~u64(0) && s[2] == ~u64(0), "sub_nc_borrow");
    }
    // lshift / rshift known limbs and roundtrip of low bits.
    {
        u64 a[2] = {1, 2}, r[2], back[2];
        u64 c = lshift(r, a, 2, 1);
        expect(c == 0 && r[0] == 2 && r[1] == 4, "lshift");
        u64 lo = rshift(back, r, 2, 1);
        expect(lo == 0 && back[0] == 1 && back[1] == 2, "rshift");
        u64 z[2] = {0, 0};
        c = lshift(r, z, 2, 0);
        expect(c == 0 && r[0] == 0 && r[1] == 0, "lshift0");
    }
    // mul_1 / addmul_1 / submul_1 / submul1u against limb arithmetic.
    {
        u64 a[3] = {~u64(0), 5, 7}, r[4] = {0, 0, 0, 0};
        u64 c = mul_1(r, a, 3, 3);
        // 3*(2^64-1) = 2*2^64 + (2^64-3)
        expect(c == 0 && r[0] == ~u64(2) && r[1] == 17 && r[2] == 21, "mul_1");
        // submul1u: un (n+1 limbs) -= q*v ; construct from mul_1 product + top.
        u64 un[4] = {r[0], r[1], r[2], 0};
        u64 v[3] = {~u64(0), 5, 7};
        u64 borrow = submul1u(un, v, 3, 3);
        expect(borrow == 0 && un[0] == 0 && un[1] == 0 && un[2] == 0 && un[3] == 0, "submul1u");
        // addmul_1 then submul_1 restores original
        u64 sa[3] = {5, 6, 7};
        u64 acc[4] = {100, 200, 300, 400}, t[4] = {100, 200, 300, 400};
        u64 ac = addmul_1(acc, sa, 3, 3);
        expect(ac == 0 && acc[0] == 115 && acc[1] == 218 && acc[2] == 321, "addmul_1");
        u64 sc = submul_1(acc, sa, 3, 3);
        expect(sc == 0 && memcmp(acc, t, sizeof(t)) == 0, "addmul_submul_roundtrip");
    }
    // divrem_1 vs scalar reference.
    {
        u64 s = 0x123456789abcdefULL;
        const std::size_t n = 17;
        std::vector<u64> u(n), q1(n), q2(n);
        for (std::size_t i = 0; i < n; ++i) u[i] = xs(s);
        u64 d = (xs(s) | 1u);
        u64 r1 = divrem_1(q1.data(), u.data(), n, d);
        u64 r2 = detail::scalar_divrem_1(q2.data(), u.data(), n, d);
        expect(r1 == r2 && q1 == q2, "divrem_1_vs_scalar");
    }
    // mul / sqr / Toom-3 path: (a+1)*b - a*b == b, and sqr(a)==mul(a,a).
    {
        const std::size_t n = 300; // >= Toom-3 threshold 256
        u64 s = 0x9e3779b97f4a7c15ULL;
        std::vector<u64> a(n), b(n), ap1(n), p1(2 * n + 1), p0(2 * n + 1), sq(2 * n);
        for (std::size_t i = 0; i < n; ++i) { a[i] = xs(s); b[i] = xs(s); }
        a[0] |= 1u; b[n - 1] |= 1u;
        a[0] = ~u64(0);
        ap1 = a;
        // ap1 = a + 1
        for (std::size_t i = 0; i < n; ++i) {
            u64 old = ap1[i];
            ap1[i] += 1;
            if (ap1[i] != 0) break;
            (void)old;
        }
        mul(p1.data(), ap1.data(), n, b.data(), n);
        mul(p0.data(), a.data(), n, b.data(), n);
        // Exercise Toom-3 directly regardless of the dispatch threshold.
        std::vector<u64> t3(2 * n + 1, 0);
        detail::mul_toom3_rec(t3.data(), a.data(), n, b.data(), n);
        expect(memcmp(t3.data(), p0.data(), (2 * n + 1) * sizeof(u64)) == 0, "toom3_eq_mul");
        expect(sub_n(p1.data(), p1.data(), p0.data(), 2 * n + 1) == 0, "toom_diff_borrow");
        expect(memcmp(p1.data(), b.data(), n * sizeof(u64)) == 0, "toom_diff_equals_b");
        expect(p1[n] == 0, "toom_diff_tail");
        sqr(sq.data(), a.data(), n);
        std::vector<u64> mm(2 * n);
        mul(mm.data(), a.data(), n, a.data(), n);
        expect(sq == mm, "sqr_eq_mul_toom");
    }
    // General divrem: reconstruct q*d + r == u on several shapes.
    {
        u64 s = 0xdeadbeef1234567ULL;
        for (int trial = 0; trial < 4; ++trial) {
            std::size_t un = (trial == 0) ? 9 : (trial == 1 ? 12 : (trial == 2 ? 5 : 10));
            std::size_t dn = (trial == 0) ? 4 : (trial == 1 ? 6 : (trial == 2 ? 5 : 3));
            std::vector<u64> u(un), d(dn);
            for (std::size_t i = 0; i < un; ++i) u[i] = xs(s) & 0xffffffffffffULL;
            for (std::size_t i = 0; i < dn; ++i) d[i] = xs(s) & 0xffffffffffffULL;
            d[dn - 1] |= (u64)1 << 40;
            if (trial == 3 && cmp(u.data(), d.data(), dn) < 0) u[un - 1] |= (u64)1 << 50;
            std::size_t qlen = (un >= dn) ? un - dn + 1 : 0;
            std::vector<u64> q(qlen + 1, 0), r(dn, 0);
            divrem(q.data(), r.data(), u.data(), un, d.data(), dn);
            if (qlen) {
                std::vector<u64> prod(qlen + dn, 0), chk(qlen + dn + 1, 0);
                mul(prod.data(), q.data(), qlen, d.data(), dn);
                for (std::size_t i = 0; i < prod.size(); ++i) chk[i] = prod[i];
                u64 c = add_n(chk.data(), chk.data(), r.data(), dn);
                // add r into low dn limbs (r < d, may extend)
                if (c) {
                    std::size_t k = dn;
                    while (k < chk.size() && c) {
                        u64 old = chk[k];
                        chk[k] += c;
                        c = (chk[k] < old) ? 1 : 0;
                        ++k;
                    }
                }
                bool eq = true;
                for (std::size_t i = 0; i < un; ++i) if (chk[i] != u[i]) eq = false;
                for (std::size_t i = un; i < chk.size(); ++i) if (chk[i] != 0) eq = false;
                expect(eq, "divrem_reconstruct");
            }
        }
    }
    std::printf("GJ_ASM_SCALAR_SMOKE %s bad=%d\n", bad ? "FAILED" : "OK", bad);
    return bad ? 1 : 0;
}