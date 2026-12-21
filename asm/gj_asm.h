// GJ-ASM v0.1: own GMP-mpn-style low-level instruction/ABI layer.
// - Uniform SysV x86-64 ABI for all kernels; MinGW uses __attribute__((sysv_abi))
//   so the same .S object is linked on Windows and Linux x86-64.
// - Runtime dispatch: scalar C++ fallback / base x86-64 asm / BMI2+ADX asm.
// - Forced backend: GJ_ASM_BACKEND=auto|base|bmi2adx|scalar (illegal -> auto).
// - Non-x86_64 or -DGJ_ASM_DISABLE_ASM forces scalar C++.
#ifndef GJ_ASM_H
#define GJ_ASM_H

#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(GJ_ASM_DISABLE_ASM)
#include <cpuid.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(GJ_ASM_DISABLE_ASM)
#define GJ_ASM_X86_64 1
#else
#define GJ_ASM_X86_64 0
#endif

#if GJ_ASM_X86_64 && defined(_WIN32)
#define GJMPN_ABI __attribute__((sysv_abi))
#else
#define GJMPN_ABI
#endif

namespace gjasm {

typedef std::uint64_t u64;
typedef std::int64_t  i64;
#if defined(__SIZEOF_INT128__)
typedef unsigned __int128 u128;
typedef __int128          i128;
#endif

#if GJ_ASM_X86_64
extern "C" {
u64 GJMPN_ABI gjmpn_add_n(u64 *r, const u64 *a, const u64 *b, std::size_t n);
u64 GJMPN_ABI gjmpn_sub_n(u64 *r, const u64 *a, const u64 *b, std::size_t n);
u64 GJMPN_ABI gjmpn_add_nc(u64 *r, const u64 *a, const u64 *b, std::size_t n, u64 cin);
u64 GJMPN_ABI gjmpn_sub_nc(u64 *r, const u64 *a, const u64 *b, std::size_t n, u64 bin);
u64 GJMPN_ABI gjmpn_submul1u(u64 *un, const u64 *v, std::size_t n, u64 q);
u64 GJMPN_ABI gjmpn_lshift(u64 *rp, const u64 *sp, std::size_t n, unsigned cnt);
u64 GJMPN_ABI gjmpn_rshift(u64 *rp, const u64 *sp, std::size_t n, unsigned cnt);
u64 GJMPN_ABI gjmpn_divrem_1(u64 *qp, const u64 *up, std::size_t n, u64 d);
int GJMPN_ABI gjmpn_cmp(const u64 *a, const u64 *b, std::size_t n);
u64 GJMPN_ABI gjmpn_mul_1_base(u64 *r, const u64 *a, std::size_t n, u64 c);
u64 GJMPN_ABI gjmpn_mul_1_bmi2adx(u64 *r, const u64 *a, std::size_t n, u64 c);
u64 GJMPN_ABI gjmpn_addmul_1_base(u64 *r, const u64 *a, std::size_t n, u64 b);
u64 GJMPN_ABI gjmpn_addmul_1_bmi2adx(u64 *r, const u64 *a, std::size_t n, u64 b);
u64 GJMPN_ABI gjmpn_submul_1_base(u64 *r, const u64 *a, std::size_t n, u64 b);
u64 GJMPN_ABI gjmpn_submul_1_bmi2adx(u64 *r, const u64 *a, std::size_t n, u64 b);
int GJMPN_ABI gjmpn_lehmer2_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n,
                               u64 a00, u64 a01, u64 a10, u64 a11);
int GJMPN_ABI gjmpn_lehmer2_add_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n,
                                   u64 a00, u64 a01, u64 a10, u64 a11);
}
#endif

struct CpuInfo {
    bool bmi2;
    bool adx;
};

inline const CpuInfo &cpuInfo() {
    static const CpuInfo info = []() -> CpuInfo {
        CpuInfo ci = {false, false};
#if GJ_ASM_X86_64 && (defined(__GNUC__) || defined(__clang__))
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        unsigned int maxleaf = __get_cpuid_max(0, nullptr);
        if (maxleaf >= 7) {
            __cpuid_count(7, 0, eax, ebx, ecx, edx);
            ci.bmi2 = (ebx & (1u << 8)) != 0;
            ci.adx = (ebx & (1u << 19)) != 0;
        }
#endif
        return ci;
    }();
    return info;
}

enum class Backend { Scalar = 0, BaseAsm = 1, Bmi2Adx = 2 };

inline const char *backendName(Backend b) {
    switch (b) {
        case Backend::Scalar: return "scalar";
        case Backend::BaseAsm: return "base";
        case Backend::Bmi2Adx: return "bmi2adx";
    }
    return "?";
}

inline Backend activeBackend() {
    static const Backend b = []() -> Backend {
        const char *e = std::getenv("GJ_ASM_BACKEND");
#if GJ_ASM_X86_64
        if (e && std::strcmp(e, "scalar") == 0) return Backend::Scalar;
        if (e && std::strcmp(e, "base") == 0) return Backend::BaseAsm;
        const CpuInfo &ci = cpuInfo();
        const bool fast = ci.bmi2 && ci.adx;
        if (e && std::strcmp(e, "bmi2adx") == 0) return fast ? Backend::Bmi2Adx : Backend::BaseAsm;
        // auto or unknown value
        return fast ? Backend::Bmi2Adx : Backend::BaseAsm;
#else
        (void)e;
        return Backend::Scalar;
#endif
    }();
    return b;
}

namespace detail {

inline void mul64(u64 a, u64 b, u64 &hi, u64 &lo) {
#if defined(__SIZEOF_INT128__)
    u128 p = (u128)a * b;
    lo = (u64)p;
    hi = (u64)(p >> 64);
#else
    u64 a0 = (std::uint32_t)a, a1 = a >> 32;
    u64 b0 = (std::uint32_t)b, b1 = b >> 32;
    u64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    u64 mid = (p00 >> 32) + (std::uint32_t)p01 + (std::uint32_t)p10;
    lo = (mid << 32) | (std::uint32_t)p00;
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

inline u64 add3_carry(u64 a, u64 b, u64 c, u64 &cout) {
    u64 s1 = a + b;
    u64 c1 = (s1 < a);
    u64 s2 = s1 + c;
    u64 c2 = (s2 < s1);
    cout = (c1 | c2) ? 1u : 0u;
    return s2;
}

inline u64 mul_add1(u64 a, u64 b, u64 add, u64 &hi) {
    u64 ph, pl;
    mul64(a, b, ph, pl);
    u64 s = pl + add;
    hi = ph + (s < pl ? 1u : 0u);
    return s;
}

inline u64 mul_add2(u64 a, u64 b, u64 add1, u64 add2, u64 &hi) {
    u64 ph, pl;
    mul64(a, b, ph, pl);
    u64 s1 = pl + add1;
    ph += (s1 < pl ? 1u : 0u);
    u64 s2 = s1 + add2;
    ph += (s2 < s1 ? 1u : 0u);
    hi = ph;
    return s2;
}

inline void add128_pair(u64 &ah, u64 &al, u64 bh, u64 bl) {
    u64 l = al + bl;
    u64 c = (l < al) ? 1u : 0u;
    al = l;
    ah = ah + bh + c;
}

inline void sub128_pair(u64 &ah, u64 &al, u64 bh, u64 bl) {
    u64 c = (al < bl) ? 1u : 0u;
    al = al - bl;
    ah = ah - bh - c;
}

// Computes (hi:lo) / d when hi < d; quotient fits in u64.
inline void div128_64(u64 hi, u64 lo, u64 d, u64 &q, u64 &rem) {
#if defined(__SIZEOF_INT128__)
    u128 cur = ((u128)hi << 64) | lo;
    q = (u64)(cur / d);
    rem = (u64)(cur % d);
#else
    u64 r = hi, quo = 0;
    for (int i = 63; i >= 0; --i) {
        u64 carry = r >> 63;
        u64 cur = (r << 1) | ((lo >> i) & 1u);
        if (carry || cur >= d) {
            r = cur - d;
            quo |= (u64)1 << i;
        } else {
            r = cur;
        }
    }
    q = quo;
    rem = r;
#endif
}

inline u64 scalar_add_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) {
    u64 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 s1 = a[i] + b[i];
        u64 c1 = (s1 < a[i]);
        u64 s2 = s1 + carry;
        u64 c2 = (s2 < s1);
        r[i] = s2;
        carry = c1 + c2; // at most 1? c1 and c2 cannot both be 1 for binary add? keep sum
        if (carry > 1) carry = 1;
    }
    return carry;
}

inline u64 scalar_sub_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) {
    u64 borrow = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 d1 = a[i] - b[i];
        u64 b1 = (a[i] < b[i]);
        u64 d2 = d1 - borrow;
        u64 b2 = (d1 < borrow);
        r[i] = d2;
        borrow = b1 + b2;
        if (borrow > 1) borrow = 1;
    }
    return borrow;
}

inline int scalar_cmp(const u64 *a, const u64 *b, std::size_t n) {
    for (std::size_t i = n; i-- > 0;) {
        if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
    }
    return 0;
}

inline u64 scalar_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) {
    u64 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 hi, lo;
        mul64(a[i], c, hi, lo);
        u64 s1 = lo + carry;
        u64 c1 = (s1 < lo);
        u64 h2 = hi + c1;
        r[i] = s1;
        carry = h2;
    }
    return carry;
}

inline u64 scalar_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 b) {
    u64 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 hi, lo;
        mul64(a[i], b, hi, lo);
        u64 s1 = lo + r[i];
        u64 c1 = (s1 < lo);
        u64 s2 = s1 + carry;
        u64 c2 = (s2 < s1);
        r[i] = s2;
        carry = hi + c1 + c2;
    }
    return carry;
}

inline u64 scalar_submul_1(u64 *r, const u64 *a, std::size_t n, u64 b) {
    // GMP-compatible contract: writes r[0..n-1] = (r - a*b) mod B^n and
    // returns the borrow limb (may be >1), i.e. top(product) + low borrow.
    u64 borrow = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 hi, lo;
        mul64(a[i], b, hi, lo);
        u64 t = r[i] - lo;
        u64 b1 = (r[i] < lo) ? 1 : 0;
        u64 t2 = t - borrow;
        u64 b2 = (t < borrow) ? 1 : 0;
        r[i] = t2;
        borrow = hi + b1 + b2;
    }
    return borrow;
}

inline int scalar_lehmer2_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n,
                             u64 a00, u64 a01, u64 a10, u64 a11) {
    i64 cx = 0, cy = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 ph, pl, qh, ql;
        mul64(a00, x[i], ph, pl);
        mul64(a01, y[i], qh, ql);
        sub128_pair(ph, pl, qh, ql);
        u64 s = pl + (u64)cx;
        u64 c = (s < pl) ? 1u : 0u;
        pl = s;
        ph = ph + (u64)(cx < 0 ? ~(u64)0 : 0) + c;
        ox[i] = pl;
        cx = (i64)ph;
        mul64(a11, y[i], ph, pl);
        mul64(a10, x[i], qh, ql);
        sub128_pair(ph, pl, qh, ql);
        s = pl + (u64)cy;
        c = (s < pl) ? 1u : 0u;
        pl = s;
        ph = ph + (u64)(cy < 0 ? ~(u64)0 : 0) + c;
        oy[i] = pl;
        cy = (i64)ph;
    }
    ox[n] = (u64)cx;
    oy[n] = (u64)cy;
    return (cx >= 0 && cy >= 0) ? 1 : 0;
}

inline int scalar_lehmer2_add_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n,
                                 u64 a00, u64 a01, u64 a10, u64 a11) {
    u64 cx = 0, cy = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 ph, pl, qh, ql;
        mul64(a00, x[i], ph, pl);
        mul64(a01, y[i], qh, ql);
        add128_pair(ph, pl, qh, ql);
        u64 s = pl + cx;
        u64 c = (s < pl) ? 1u : 0u;
        ox[i] = s;
        cx = ph + c;
        mul64(a11, y[i], ph, pl);
        mul64(a10, x[i], qh, ql);
        add128_pair(ph, pl, qh, ql);
        s = pl + cy;
        c = (s < pl) ? 1u : 0u;
        oy[i] = s;
        cy = ph + c;
    }
    ox[n] = cx;
    oy[n] = cy;
    return 1;
}

inline u64 scalar_add_nc(u64 *r, const u64 *a, const u64 *b, std::size_t n, u64 cin) {
    u64 carry = cin & 1u;
    for (std::size_t i = 0; i < n; ++i) {
        u64 s1 = a[i] + b[i];
        u64 c1 = (s1 < a[i]);
        u64 s2 = s1 + carry;
        u64 c2 = (s2 < s1);
        r[i] = s2;
        carry = (c1 + c2) ? 1u : 0u;
    }
    return carry;
}

inline u64 scalar_sub_nc(u64 *r, const u64 *a, const u64 *b, std::size_t n, u64 bin) {
    u64 borrow = bin & 1u;
    for (std::size_t i = 0; i < n; ++i) {
        u64 d1 = a[i] - b[i];
        u64 b1 = (a[i] < b[i]);
        u64 d2 = d1 - borrow;
        u64 b2 = (d1 < borrow);
        r[i] = d2;
        borrow = (b1 + b2) ? 1u : 0u;
    }
    return borrow;
}

inline u64 scalar_submul1u(u64 *un, const u64 *v, std::size_t n, u64 q) {
    u64 hi = 0, borrow = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 next_hi;
        u64 plo = mul_add1(q, v[i], hi, next_hi);
        hi = next_hi;
        u64 t = un[i];
        u64 d = t - plo;
        u64 b1 = (t < plo);
        u64 d2 = d - borrow;
        u64 b2 = (d < borrow);
        un[i] = d2;
        borrow = b1 | b2;
    }
    u64 top = un[n];
    u64 d = top - hi;
    u64 b1 = (top < hi);
    u64 d2 = d - borrow;
    u64 b2 = (d < borrow);
    un[n] = d2;
    return (b1 | b2) ? 1u : 0u;
}

inline u64 scalar_lshift(u64 *rp, const u64 *sp, std::size_t n, unsigned cnt) {
    if (n == 0) return 0;
    cnt &= 63u;
    if (cnt == 0) {
        for (std::size_t i = 0; i < n; ++i) rp[i] = sp[i];
        return 0;
    }
    u64 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 v = sp[i];
        rp[i] = (v << cnt) | carry;
        carry = v >> (64 - cnt);
    }
    return carry;
}

inline u64 scalar_rshift(u64 *rp, const u64 *sp, std::size_t n, unsigned cnt) {
    if (n == 0) return 0;
    cnt &= 63u;
    if (cnt == 0) {
        for (std::size_t i = 0; i < n; ++i) rp[i] = sp[i];
        return 0;
    }
    u64 low = sp[0] << (64 - cnt);
    for (std::size_t i = 0; i + 1 < n; ++i)
        rp[i] = (sp[i] >> cnt) | (sp[i + 1] << (64 - cnt));
    rp[n - 1] = sp[n - 1] >> cnt;
    return low;
}

inline u64 scalar_divrem_1(u64 *qp, const u64 *up, std::size_t n, u64 d) {
    if (n == 0 || d == 0) return 0;
    u64 rem = 0;
    for (std::size_t i = n; i-- > 0;) {
        u64 q;
        div128_64(rem, up[i], d, q, rem);
        qp[i] = q;
    }
    return rem;
}

inline void scalar_kara_finish(u64 *p1, std::size_t p1len, const u64 *high, std::size_t highLen,
                               u64 *out, std::size_t outLen) {
    std::size_t n1 = (highLen < p1len) ? highLen : p1len;
    u64 borrow = 0, carry = 0;
    for (std::size_t i = 0; i < n1; ++i) {
        u64 pv = p1[i], hv = high[i];
        u64 d0 = pv - hv;
        u64 b0 = (pv < hv);
        u64 d = d0 - borrow;
        u64 b1 = (d0 < borrow);
        borrow = b0 | b1;
        u64 cout = 0;
        out[i] = add3_carry(out[i], d, carry, cout);
        carry = cout;
    }
    for (std::size_t i = n1; i < p1len; ++i) {
        u64 d0 = p1[i];
        u64 b0 = (d0 < borrow);
        u64 d = d0 - borrow;
        borrow = b0;
        u64 cout = 0;
        out[i] = add3_carry(out[i], d, carry, cout);
        carry = cout;
    }
    for (std::size_t i = p1len; carry && i < outLen; ++i) {
        u64 cout = 0;
        out[i] = add3_carry(out[i], carry, 0, cout);
        carry = cout;
    }
}

inline u64 scalar_lin_sub(u64 *r, const u64 *a, const u64 *b, std::size_t n, u64 ca, u64 cb) {
    u64 ca_hi = 0, cb_hi = 0, borrow = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 nca, ncb;
        u64 alo = mul_add1(a[i], ca, ca_hi, nca);
        ca_hi = nca;
        u64 blo = mul_add1(b[i], cb, cb_hi, ncb);
        cb_hi = ncb;
        u64 d0 = alo - blo;
        u64 b1 = (alo < blo);
        u64 d = d0 - borrow;
        u64 b2 = (d0 < borrow);
        r[i] = d;
        borrow = b1 | b2;
    }
    return ca_hi - cb_hi - borrow;
}

inline void scalar_lin_add(u64 *r, const u64 *a, const u64 *b, std::size_t n, u64 ca, u64 cb) {
    u64 carry = 0, top = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 l1, h1, l2, h2;
        mul64(a[i], ca, h1, l1);
        mul64(b[i], cb, h2, l2);
        u64 t0 = l1 + l2;
        u64 c0 = (t0 < l1);
        u64 t1 = h1 + h2;
        u64 t2 = (t1 < h1) ? 1u : 0u;
        u64 old = t1; t1 += c0; if (t1 < old) t2++;
        old = t0; t0 += carry; u64 c2 = (t0 < old);
        old = t1; t1 += c2; if (t1 < old) t2++;
        old = t1; t1 += top; if (t1 < old) t2++;
        r[i] = t0;
        carry = t1;
        top = t2;
    }
    r[n] = carry;
    r[n + 1] = top;
}

inline void mul_basecase_raw(u64 *r, const u64 *a, std::size_t na, const u64 *b, std::size_t nb);

inline void km_add_into(u64 *dst, std::size_t dlen, std::size_t off, const u64 *src, std::size_t slen) {
    u64 carry = 0;
    std::size_t i = 0;
    for (; i < slen && off + i < dlen; ++i) {
        u64 cout = 0;
        dst[off + i] = add3_carry(dst[off + i], src[i], carry, cout);
        carry = cout;
    }
    std::size_t k = off + i;
    while (carry && k < dlen) {
        u64 cout = 0;
        dst[k] = add3_carry(dst[k], carry, 0, cout);
        carry = cout;
        ++k;
    }
}

inline void km_sub_inplace(u64 *dst, std::size_t dlen, const u64 *src, std::size_t slen) {
    u64 borrow = 0;
    std::size_t i = 0;
    for (; i < slen && i < dlen; ++i) {
        u64 sv = src[i];
        u64 d0 = dst[i] - sv;
        u64 b0 = (dst[i] < sv);
        u64 d = d0 - borrow;
        u64 b1 = (d0 < borrow);
        dst[i] = d;
        borrow = b0 | b1;
    }
    for (; borrow && i < dlen; ++i) {
        u64 v = dst[i];
        dst[i] = v - 1;
        borrow = (v == 0) ? 1u : 0u;
    }
}

} // namespace detail

// ---------------- public wrappers ----------------
inline u64 add_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) {
#if GJ_ASM_X86_64
    if (activeBackend() != Backend::Scalar) return gjmpn_add_n(r, a, b, n);
#endif
    return detail::scalar_add_n(r, a, b, n);
}

inline u64 sub_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) {
#if GJ_ASM_X86_64
    if (activeBackend() != Backend::Scalar) return gjmpn_sub_n(r, a, b, n);
#endif
    return detail::scalar_sub_n(r, a, b, n);
}

inline int cmp(const u64 *a, const u64 *b, std::size_t n) {
#if GJ_ASM_X86_64
    if (activeBackend() != Backend::Scalar) return gjmpn_cmp(a, b, n);
#endif
    return detail::scalar_cmp(a, b, n);
}

inline u64 mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) {
#if GJ_ASM_X86_64
    Backend b = activeBackend();
    if (b == Backend::Bmi2Adx) return gjmpn_mul_1_bmi2adx(r, a, n, c);
    if (b == Backend::BaseAsm) return gjmpn_mul_1_base(r, a, n, c);
#endif
    return detail::scalar_mul_1(r, a, n, c);
}

inline u64 addmul_1(u64 *r, const u64 *a, std::size_t n, u64 b) {
#if GJ_ASM_X86_64
    Backend bk = activeBackend();
    if (bk == Backend::Bmi2Adx) return gjmpn_addmul_1_bmi2adx(r, a, n, b);
    if (bk == Backend::BaseAsm) return gjmpn_addmul_1_base(r, a, n, b);
#endif
    return detail::scalar_addmul_1(r, a, n, b);
}

inline u64 submul_1(u64 *r, const u64 *a, std::size_t n, u64 b) {
#if GJ_ASM_X86_64
    Backend bk = activeBackend();
    if (bk == Backend::Bmi2Adx) return gjmpn_submul_1_bmi2adx(r, a, n, b);
    if (bk == Backend::BaseAsm) return gjmpn_submul_1_base(r, a, n, b);
#endif
    return detail::scalar_submul_1(r, a, n, b);
}

inline void mul_basecase(u64 *r, const u64 *a, std::size_t na, const u64 *b, std::size_t nb) {
    if (na < nb) {
        const u64 *tp = a; a = b; b = tp;
        std::size_t tn = na; na = nb; nb = tn;
    }
    if (na == 0 || nb == 0) return;
    r[na] = mul_1(r, a, na, b[0]);
    for (std::size_t j = 1; j < nb; ++j) {
        r[na + j] = addmul_1(r + j, a, na, b[j]);
    }
}

inline u64 add_nc(u64 *r, const u64 *a, const u64 *b, std::size_t n, u64 cin) {
#if GJ_ASM_X86_64
    if (activeBackend() != Backend::Scalar) return gjmpn_add_nc(r, a, b, n, cin);
#endif
    return detail::scalar_add_nc(r, a, b, n, cin);
}

inline u64 sub_nc(u64 *r, const u64 *a, const u64 *b, std::size_t n, u64 bin) {
#if GJ_ASM_X86_64
    if (activeBackend() != Backend::Scalar) return gjmpn_sub_nc(r, a, b, n, bin);
#endif
    return detail::scalar_sub_nc(r, a, b, n, bin);
}

inline u64 submul1u(u64 *un, const u64 *v, std::size_t n, u64 q) {
#if GJ_ASM_X86_64
    if (activeBackend() != Backend::Scalar) return gjmpn_submul1u(un, v, n, q);
#endif
    return detail::scalar_submul1u(un, v, n, q);
}

inline u64 lshift(u64 *rp, const u64 *sp, std::size_t n, unsigned cnt) {
#if GJ_ASM_X86_64
    if (activeBackend() != Backend::Scalar) return gjmpn_lshift(rp, sp, n, cnt);
#endif
    return detail::scalar_lshift(rp, sp, n, cnt);
}

inline u64 rshift(u64 *rp, const u64 *sp, std::size_t n, unsigned cnt) {
#if GJ_ASM_X86_64
    if (activeBackend() != Backend::Scalar) return gjmpn_rshift(rp, sp, n, cnt);
#endif
    return detail::scalar_rshift(rp, sp, n, cnt);
}

inline u64 divrem_1(u64 *qp, const u64 *up, std::size_t n, u64 d) {
#if GJ_ASM_X86_64
    if (activeBackend() != Backend::Scalar) return gjmpn_divrem_1(qp, up, n, d);
#endif
    return detail::scalar_divrem_1(qp, up, n, d);
}

inline void kara_finish(u64 *p1, std::size_t p1len, const u64 *high, std::size_t highLen,
                        u64 *out, std::size_t outLen) {
    detail::scalar_kara_finish(p1, p1len, high, highLen, out, outLen);
}

inline u64 lin_sub(u64 *r, const u64 *a, const u64 *b, std::size_t n, u64 ca, u64 cb) {
    return detail::scalar_lin_sub(r, a, b, n, ca, cb);
}

inline void lin_add(u64 *r, const u64 *a, const u64 *b, std::size_t n, u64 ca, u64 cb) {
    detail::scalar_lin_add(r, a, b, n, ca, cb);
}

namespace detail {
static const std::size_t GJ_MUL_KARA_THRESHOLD = 32;
#ifndef GJ_ASM_TOOM3_THRESHOLD
#define GJ_ASM_TOOM3_THRESHOLD 2048
#endif
static const std::size_t GJ_MUL_TOOM3_THRESHOLD = GJ_ASM_TOOM3_THRESHOLD;

inline void mul_kara_rec(u64 *r, const u64 *a, std::size_t na, const u64 *b, std::size_t nb);

// Minimal signed magnitude big integer used by the Toom-3 interpolation driver.
struct SBig {
    int sign;
    std::vector<u64> d;
};

inline void sb_trim(SBig &x) {
    while (!x.d.empty() && x.d.back() == 0) x.d.pop_back();
    if (x.d.empty()) x.sign = 0;
    else if (x.sign == 0) x.sign = 1;
}

inline SBig sb_zero() { SBig z; z.sign = 0; return z; }

inline SBig sb_from_vec(std::vector<u64> v, int sign) {
    SBig x; x.sign = sign; x.d.swap(v); sb_trim(x); return x;
}

inline SBig sb_from_slice(const u64 *a, std::size_t na, std::size_t off, std::size_t len) {
    std::size_t take = 0;
    if (off < na) {
        take = na - off;
        if (take > len) take = len;
    }
    std::vector<u64> v;
    if (take) v.assign(a + off, a + off + take);
    return sb_from_vec(std::move(v), 1);
}

inline int sb_abs_cmp(const SBig &a, const SBig &b) {
    if (a.d.size() != b.d.size()) return a.d.size() < b.d.size() ? -1 : 1;
    for (std::size_t i = a.d.size(); i-- > 0;) {
        if (a.d[i] != b.d[i]) return a.d[i] < b.d[i] ? -1 : 1;
    }
    return 0;
}

inline std::vector<u64> vec_add_abs(const std::vector<u64> &a, const std::vector<u64> &b) {
    const std::size_t n = a.size() > b.size() ? a.size() : b.size();
    std::vector<u64> r(n + 1, 0);
    u64 c = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 av = i < a.size() ? a[i] : 0;
        u64 bv = i < b.size() ? b[i] : 0;
        u64 s1 = av + bv;
        u64 c1 = (s1 < av) ? 1u : 0u;
        u64 s2 = s1 + c;
        u64 c2 = (s2 < s1) ? 1u : 0u;
        r[i] = s2;
        c = c1 | c2;
    }
    r[n] = c;
    return r;
}

inline std::vector<u64> vec_sub_abs(const std::vector<u64> &a, const std::vector<u64> &b) {
    std::vector<u64> r(a.size(), 0);
    u64 br = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        u64 bv = i < b.size() ? b[i] : 0;
        u64 d0 = a[i] - bv;
        u64 b0 = (a[i] < bv) ? 1u : 0u;
        u64 d = d0 - br;
        u64 b1 = (d0 < br) ? 1u : 0u;
        r[i] = d;
        br = b0 | b1;
    }
    return r;
}

inline SBig sb_add(const SBig &a, const SBig &b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) {
        return sb_from_vec(vec_add_abs(a.d, b.d), a.sign);
    }
    int c = sb_abs_cmp(a, b);
    if (c == 0) return sb_zero();
    if (c > 0) return sb_from_vec(vec_sub_abs(a.d, b.d), a.sign);
    return sb_from_vec(vec_sub_abs(b.d, a.d), b.sign);
}

inline SBig sb_neg(const SBig &a) {
    SBig r = a;
    r.sign = -r.sign;
    return r;
}

inline SBig sb_sub(const SBig &a, const SBig &b) {
    return sb_add(a, sb_neg(b));
}

inline SBig sb_mul_small(const SBig &a, u64 k) {
    if (a.sign == 0 || k == 0) return sb_zero();
    std::vector<u64> r(a.d.size() + 2, 0);
    u64 carry = 0;
    for (std::size_t i = 0; i < a.d.size(); ++i) {
        u64 next_hi;
        r[i] = mul_add1(a.d[i], k, carry, next_hi);
        carry = next_hi;
    }
    std::size_t pos = a.d.size();
    while (carry) {
        r[pos++] = carry;
        carry = 0;
    }
    r.resize(pos);
    return sb_from_vec(std::move(r), a.sign);
}

inline SBig sb_div_small(const SBig &a, u64 k) {
    if (a.sign == 0) return sb_zero();
    std::vector<u64> r(a.d.size(), 0);
    u64 rem = 0;
    for (std::size_t i = a.d.size(); i-- > 0;) {
        u64 q;
        div128_64(rem, a.d[i], k, q, rem);
        r[i] = q;
    }
    return sb_from_vec(std::move(r), a.sign);
}

inline SBig sb_mul_big(const SBig &a, const SBig &b) {
    if (a.sign == 0 || b.sign == 0) return sb_zero();
    std::vector<u64> r(a.d.size() + b.d.size(), 0);
    mul_kara_rec(r.data(), a.d.data(), a.d.size(), b.d.data(), b.d.size());
    SBig out;
    out.sign = a.sign * b.sign;
    out.d.swap(r);
    sb_trim(out);
    return out;
}

// Toom-3 multiplication: evaluation at 0, 1, -1, 2, infinity + exact interpolation.
inline void mul_toom3_rec(u64 *r, const u64 *a, std::size_t na, const u64 *b, std::size_t nb) {
    const std::size_t m = (na + 2) / 3;
    SBig a0 = sb_from_slice(a, na, 0, m);
    SBig a1 = sb_from_slice(a, na, m, m);
    SBig a2 = sb_from_slice(a, na, 2 * m, m);
    SBig b0 = sb_from_slice(b, nb, 0, m);
    SBig b1 = sb_from_slice(b, nb, m, m);
    SBig b2 = sb_from_slice(b, nb, 2 * m, m);

    SBig a_s1 = sb_add(sb_add(a0, a1), a2);
    SBig b_s1 = sb_add(sb_add(b0, b1), b2);
    SBig a_sm1 = sb_add(sb_sub(a0, a1), a2);
    SBig b_sm1 = sb_add(sb_sub(b0, b1), b2);
    SBig a_s2 = sb_add(sb_add(a0, sb_mul_small(a1, 2)), sb_mul_small(a2, 4));
    SBig b_s2 = sb_add(sb_add(b0, sb_mul_small(b1, 2)), sb_mul_small(b2, 4));

    SBig v0 = sb_mul_big(a0, b0);
    SBig v1 = sb_mul_big(a_s1, b_s1);
    SBig vm1 = sb_mul_big(a_sm1, b_sm1);
    SBig v2 = sb_mul_big(a_s2, b_s2);
    SBig vinf = sb_mul_big(a2, b2);

    SBig c0 = v0;
    SBig c4 = vinf;
    SBig c2 = sb_sub(sb_sub(sb_div_small(sb_add(v1, vm1), 2), c0), c4);
    SBig d = sb_div_small(sb_sub(v1, vm1), 2);
    SBig v2a = sb_sub(sb_sub(sb_sub(v2, c0), sb_mul_small(c2, 4)), sb_mul_small(c4, 16));
    SBig e = sb_div_small(v2a, 2);
    SBig c3 = sb_div_small(sb_sub(e, d), 3);
    SBig c1 = sb_sub(d, c3);

    const std::size_t rlen = na + nb;
    for (std::size_t i = 0; i < rlen; ++i) r[i] = 0;
    km_add_into(r, rlen, 0, c0.d.data(), c0.d.size());
    km_add_into(r, rlen, m, c1.d.data(), c1.d.size());
    km_add_into(r, rlen, 2 * m, c2.d.data(), c2.d.size());
    km_add_into(r, rlen, 3 * m, c3.d.data(), c3.d.size());
    km_add_into(r, rlen, 4 * m, c4.d.data(), c4.d.size());
}

inline void mul_kara_rec(u64 *r, const u64 *a, std::size_t na, const u64 *b, std::size_t nb) {
    if (na == 0 || nb == 0) return;
    if (na < nb) {
        const u64 *tp = a; a = b; b = tp;
        std::size_t tn = na; na = nb; nb = tn;
    }
    if (nb <= GJ_MUL_KARA_THRESHOLD || na >= 2 * nb) {
        mul_basecase(r, a, na, b, nb);
        return;
    }
    if (nb >= GJ_MUL_TOOM3_THRESHOLD) {
        mul_toom3_rec(r, a, na, b, nb);
        return;
    }
    const std::size_t m = (na + 1) / 2;
    if (nb < m) {
        mul_basecase(r, a, na, b, nb);
        return;
    }
    const std::size_t na1 = na - m;
    const std::size_t nb1 = nb - m;
    std::vector<u64> z0(2 * m, 0);
    std::vector<u64> z2(na1 + nb1 ? na1 + nb1 : 1, 0);
    std::vector<u64> z1(2 * (m + 1), 0);
    mul_kara_rec(z0.data(), a, m, b, m);
    if (na1 && nb1) mul_kara_rec(z2.data(), a + m, na1, b + m, nb1);

    std::vector<u64> as(m + 1, 0), bs(m + 1, 0);
    u64 c = 0;
    for (std::size_t i = 0; i < m; ++i) {
        u64 hi = (i < na1) ? a[m + i] : 0;
        u64 s1 = a[i] + hi;
        u64 c1 = (s1 < a[i]) ? 1u : 0u;
        u64 s2 = s1 + c;
        u64 c2 = (s2 < s1) ? 1u : 0u;
        as[i] = s2;
        c = (c1 | c2);
    }
    as[m] = c;
    c = 0;
    for (std::size_t i = 0; i < m; ++i) {
        u64 hi = (i < nb1) ? b[m + i] : 0;
        u64 s1 = b[i] + hi;
        u64 c1 = (s1 < b[i]) ? 1u : 0u;
        u64 s2 = s1 + c;
        u64 c2 = (s2 < s1) ? 1u : 0u;
        bs[i] = s2;
        c = (c1 | c2);
    }
    bs[m] = c;

    mul_kara_rec(z1.data(), as.data(), m + 1, bs.data(), m + 1);
    km_sub_inplace(z1.data(), z1.size(), z0.data(), z0.size());
    km_sub_inplace(z1.data(), z1.size(), z2.data(), z2.size());
    const std::size_t rlen = na + nb;
    for (std::size_t i = 0; i < rlen; ++i) r[i] = 0;
    km_add_into(r, rlen, 0, z0.data(), z0.size());
    km_add_into(r, rlen, m, z1.data(), z1.size());
    km_add_into(r, rlen, 2 * m, z2.data(), z2.size());
}
} // namespace detail

inline void mul(u64 *r, const u64 *a, std::size_t na, const u64 *b, std::size_t nb) {
    if (na == 0 || nb == 0) return;
    if (na < nb) {
        const u64 *tp = a; a = b; b = tp;
        std::size_t tn = na; na = nb; nb = tn;
    }
    detail::mul_kara_rec(r, a, na, b, nb);
}

inline void sqr(u64 *r, const u64 *a, std::size_t n) {
    mul(r, a, n, a, n);
}

// General schoolbook normalized division (Knuth D) built on the GJ-ASM limb
// primitives. qp receives qlen = (un >= dn ? un - dn + 1 : 0) quotient limbs;
// rp receives exactly dn remainder limbs. Preconditions: dn >= 1 and
// dp[dn-1] != 0. qp/rp may alias up; qp and rp must not overlap each other.
inline std::size_t divrem(u64 *qp, u64 *rp, const u64 *up, std::size_t un,
                          const u64 *dp, std::size_t dn) {
    if (dn == 0) return 0;
    if (un < dn) {
        for (std::size_t i = 0; i < un; ++i) rp[i] = up[i];
        for (std::size_t i = un; i < dn; ++i) rp[i] = 0;
        return 0;
    }
    if (dn == 1) {
        u64 rem = divrem_1(qp, up, un, dp[0]);
        rp[0] = rem;
        return un;
    }
    const std::size_t qlen = un - dn + 1;
    const unsigned s = (unsigned)__builtin_clzll(dp[dn - 1]);
    std::vector<u64> vn(dn, 0);
    std::vector<u64> unorm(un + 1, 0);
    lshift(vn.data(), dp, dn, s);
    u64 hi = lshift(unorm.data(), up, un, s);
    unorm[un] = hi;

    for (std::size_t jj = qlen; jj-- > 0;) {
        const std::size_t j = jj;
        const u64 u_hi = unorm[j + dn];
        const u64 u_lo = unorm[j + dn - 1];
        const u64 v_top = vn[dn - 1];
        const u64 v_next = vn[dn - 2];
        u64 qhat, rhat = 0;
        if (u_hi >= v_top) {
            qhat = ~(u64)0;
        } else {
            detail::div128_64(u_hi, u_lo, v_top, qhat, rhat);
            for (;;) {
                u64 ph, pl;
                detail::mul64(qhat, v_next, ph, pl);
                if (!(ph > rhat || (ph == rhat && pl > unorm[j + dn - 2]))) break;
                --qhat;
                u64 old = rhat;
                rhat += v_top;
                if (rhat < old) break;
            }
        }
        u64 carry = 0, borrow = 0;
        for (std::size_t i = 0; i < dn; ++i) {
            u64 next_carry;
            u64 plo = detail::mul_add1(qhat, vn[i], carry, next_carry);
            carry = next_carry;
            u64 x = unorm[j + i];
            u64 d0 = x - plo;
            u64 b0 = (x < plo) ? 1u : 0u;
            u64 d = d0 - borrow;
            u64 b1 = (d0 < borrow) ? 1u : 0u;
            unorm[j + i] = d;
            borrow = b0 | b1;
        }
        u64 top = unorm[j + dn];
        u64 t0 = top - carry;
        u64 b0 = (top < carry) ? 1u : 0u;
        u64 t1 = t0 - borrow;
        u64 b1 = (t0 < borrow) ? 1u : 0u;
        unorm[j + dn] = t1;
        if (b0 | b1) {
            --qhat;
            u64 c = 0;
            for (std::size_t i = 0; i < dn; ++i) {
                u64 cout = 0;
                unorm[j + i] = detail::add3_carry(unorm[j + i], vn[i], c, cout);
                c = cout;
            }
            unorm[j + dn] += c;
        }
        qp[j] = qhat;
    }
    rshift(rp, unorm.data(), dn, s);
    return qlen;
}

inline int lehmer2_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n,
                      u64 a00, u64 a01, u64 a10, u64 a11) {
    if (n == 0) { ox[0] = 0; oy[0] = 0; return 1; }
#if GJ_ASM_X86_64
    if (activeBackend() != Backend::Scalar)
        return gjmpn_lehmer2_eq(ox, oy, x, y, n, a00, a01, a10, a11);
#endif
    return detail::scalar_lehmer2_eq(ox, oy, x, y, n, a00, a01, a10, a11);
}

inline int lehmer2_add_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n,
                          u64 a00, u64 a01, u64 a10, u64 a11) {
    if (n == 0) { ox[0] = 0; oy[0] = 0; return 1; }
#if GJ_ASM_X86_64
    if (activeBackend() != Backend::Scalar)
        return gjmpn_lehmer2_add_eq(ox, oy, x, y, n, a00, a01, a10, a11);
#endif
    return detail::scalar_lehmer2_add_eq(ox, oy, x, y, n, a00, a01, a10, a11);
}

} // namespace gjasm

#endif // GJ_ASM_H