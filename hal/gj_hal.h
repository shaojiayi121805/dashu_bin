// GJ-HAL v0.4: unified limb-primitive hardware abstraction layer (L1).
// - Pure functional limb API: r/a/b/n + carry/borrow return, no VM state.
// - Backends: scalar reference, x86-64 base asm, BMI2+ADX (GJ-ASM), AVX2
//   (gjbin adapter), AVX-512 (independent 64-bit limb kernels + 52-bit IFMA
//   digit kernels), ARM64 NEON (independent 64-bit limb kernels).
// - Runtime detection + forced switch: auto|scalar|avx2|avx512|bmi2adx|base|neon.
//   Unknown values and unavailable backends fall back to auto; never crash.
// - IFMA 52-bit kernels are only callable when CPUID + OS XCR0 confirm AVX512IFMA.
#ifndef GJ_HAL_H
#define GJ_HAL_H

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <cpuid.h>
#define GJ_HAL_X86 1
#else
#define GJ_HAL_X86 0
#endif

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#define GJ_HAL_ARM64 1
#else
#define GJ_HAL_ARM64 0
#endif

#if GJ_HAL_X86 && !defined(GJ_HAL_DISABLE_X86_ASM)
#define GJ_HAL_X86_ASM 1
#else
#define GJ_HAL_X86_ASM 0
#endif

#if GJ_HAL_X86_ASM && defined(_WIN32)
#define GJ_HAL_MPN_ABI __attribute__((sysv_abi))
#else
#define GJ_HAL_MPN_ABI
#endif

#if GJ_HAL_X86_ASM
extern "C" {
typedef std::uint64_t gjhal_mpn_limb;
std::uint64_t GJ_HAL_MPN_ABI gjmpn_add_n(gjhal_mpn_limb *, const gjhal_mpn_limb *, const gjhal_mpn_limb *, std::size_t);
std::uint64_t GJ_HAL_MPN_ABI gjmpn_sub_n(gjhal_mpn_limb *, const gjhal_mpn_limb *, const gjhal_mpn_limb *, std::size_t);
int GJ_HAL_MPN_ABI gjmpn_cmp(const gjhal_mpn_limb *, const gjhal_mpn_limb *, std::size_t);
std::uint64_t GJ_HAL_MPN_ABI gjmpn_mul_1_base(gjhal_mpn_limb *, const gjhal_mpn_limb *, std::size_t, std::uint64_t);
std::uint64_t GJ_HAL_MPN_ABI gjmpn_mul_1_bmi2adx(gjhal_mpn_limb *, const gjhal_mpn_limb *, std::size_t, std::uint64_t);
std::uint64_t GJ_HAL_MPN_ABI gjmpn_addmul_1_base(gjhal_mpn_limb *, const gjhal_mpn_limb *, std::size_t, std::uint64_t);
std::uint64_t GJ_HAL_MPN_ABI gjmpn_addmul_1_bmi2adx(gjhal_mpn_limb *, const gjhal_mpn_limb *, std::size_t, std::uint64_t);
std::uint64_t GJ_HAL_MPN_ABI gjmpn_submul_1_base(gjhal_mpn_limb *, const gjhal_mpn_limb *, std::size_t, std::uint64_t);
std::uint64_t GJ_HAL_MPN_ABI gjmpn_submul_1_bmi2adx(gjhal_mpn_limb *, const gjhal_mpn_limb *, std::size_t, std::uint64_t);
int GJ_HAL_MPN_ABI gjmpn_lehmer2_eq(gjhal_mpn_limb *, gjhal_mpn_limb *, const gjhal_mpn_limb *, const gjhal_mpn_limb *, std::size_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t);
int GJ_HAL_MPN_ABI gjmpn_lehmer2_add_eq(gjhal_mpn_limb *, gjhal_mpn_limb *, const gjhal_mpn_limb *, const gjhal_mpn_limb *, std::size_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t);
}
#endif

namespace gjhal {

typedef std::uint64_t u64;
typedef std::uint64_t limb;
typedef unsigned __int128 u128;

static const unsigned kIfmaDigitBits = 52;
static const u64 kIfmaDigitMask = ((u64)1 << kIfmaDigitBits) - 1u;

enum class BackendId : int {
    Scalar = 0,
    X86Base = 1,
    Bmi2Adx = 2,
    Avx2 = 3,
    Avx512Ifma = 4,
    Neon = 5
};

inline const char *backendName(BackendId id) {
    switch (id) {
        case BackendId::Scalar: return "scalar";
        case BackendId::X86Base: return "base";
        case BackendId::Bmi2Adx: return "bmi2adx";
        case BackendId::Avx2: return "avx2";
        case BackendId::Avx512Ifma: return "avx512";
        case BackendId::Neon: return "neon";
    }
    return "scalar";
}

struct Capabilities {
    bool scalar;
    bool x86_asm;
    bool bmi2;
    bool adx;
    bool avx2;
    bool avx512f;
    bool avx512ifma;
    bool arm_neon;
    const char *arch;
};

inline Capabilities detectCapabilities() {
    Capabilities c = {};
    c.scalar = true;
#if GJ_HAL_X86
    c.arch = "x86_64";
    c.x86_asm = (GJ_HAL_X86_ASM != 0);
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    const unsigned maxLeaf = __get_cpuid_max(0, 0);
    if (maxLeaf >= 1) {
        __cpuid(1, eax, ebx, ecx, edx);
        const bool osxsave = ((ecx >> 27) & 1u) != 0;
        const bool avxbit = ((ecx >> 28) & 1u) != 0;
        unsigned long long xcr0 = 0;
        if (osxsave) {
            unsigned int lo = 0, hi = 0;
            __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
            xcr0 = ((unsigned long long)hi << 32) | lo;
        }
        const bool avxOk = osxsave && avxbit && ((xcr0 & 0x6ULL) == 0x6ULL);
        const bool zmmOk = osxsave && ((xcr0 & 0xE6ULL) == 0xE6ULL);
        if (maxLeaf >= 7) {
            __cpuid_count(7, 0, eax, ebx, ecx, edx);
            c.bmi2 = ((ebx >> 8) & 1u) != 0;
            c.adx = ((ebx >> 19) & 1u) != 0;
            c.avx2 = (((ebx >> 5) & 1u) != 0) && avxOk;
            c.avx512f = (((ebx >> 16) & 1u) != 0) && zmmOk;
            c.avx512ifma = c.avx512f && (((ebx >> 21) & 1u) != 0);
        }
    }
#elif GJ_HAL_ARM64
    c.arch = "aarch64";
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    c.arm_neon = true;
#else
    c.arm_neon = false;
#endif
#else
    c.arch = "generic";
#endif
    return c;
}

typedef u64 (*FnAddN)(u64 *, const u64 *, const u64 *, std::size_t);
typedef u64 (*FnSubN)(u64 *, const u64 *, const u64 *, std::size_t);
typedef int (*FnCmp)(const u64 *, const u64 *, std::size_t);
typedef u64 (*FnMul1)(u64 *, const u64 *, std::size_t, u64);
typedef int (*FnLehmer2)(u64 *, u64 *, const u64 *, const u64 *, std::size_t, u64, u64, u64, u64);

struct Ops {
    FnAddN add_n;
    FnSubN sub_n;
    FnCmp cmp;
    FnMul1 mul_1;
    FnMul1 addmul_1;
    FnMul1 submul_1;
    FnLehmer2 lehmer2_eq;
    FnLehmer2 lehmer2_add_eq;
    FnMul1 mul_1_52;
    FnMul1 addmul_1_52;
};

struct Stats {
    u64 add_n;
    u64 sub_n;
    u64 cmp;
    u64 mul_1;
    u64 addmul_1;
    u64 submul_1;
    u64 lehmer2_eq;
    u64 lehmer2_add_eq;
    u64 mul_1_52;
    u64 addmul_1_52;
    u64 selections;
};

inline Stats &stats() {
    static Stats s = {};
    return s;
}

inline void resetStats() {
    std::memset(&stats(), 0, sizeof(Stats));
}

struct Hal {
    BackendId id;
    const char *name;
    unsigned abi_version;
    Capabilities caps;
    Ops ops;
};

struct Selection {
    BackendId id;
    const char *requested;
    bool fallback;
    const char *reason;
};

// ---------------- scalar reference ----------------
namespace detail {

inline void mul64(u64 a, u64 b, u64 &hi, u64 &lo) {
    u128 p = (u128)a * b;
    lo = (u64)p;
    hi = (u64)(p >> 64);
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

inline u64 scalar_add_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) {
    u64 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 s1 = a[i] + b[i];
        u64 c1 = (s1 < a[i]) ? 1u : 0u;
        u64 s2 = s1 + carry;
        u64 c2 = (s2 < s1) ? 1u : 0u;
        r[i] = s2;
        carry = c1 + c2;
    }
    return carry;
}

inline u64 scalar_sub_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) {
    u64 borrow = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 d1 = a[i] - b[i];
        u64 b1 = (a[i] < b[i]) ? 1u : 0u;
        u64 d2 = d1 - borrow;
        u64 b2 = (d1 < borrow) ? 1u : 0u;
        r[i] = d2;
        borrow = b1 + b2;
    }
    return borrow;
}

inline int scalar_cmp(const u64 *a, const u64 *b, std::size_t n) {
    for (std::size_t i = n; i-- > 0;) {
        if (a[i] > b[i]) return 1;
        if (a[i] < b[i]) return -1;
    }
    return 0;
}

inline u64 scalar_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) {
    u64 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u128 p = (u128)a[i] * c + carry;
        r[i] = (u64)p;
        carry = (u64)(p >> 64);
    }
    return carry;
}

inline u64 scalar_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 b) {
    u64 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u128 p = (u128)a[i] * b + r[i] + carry;
        r[i] = (u64)p;
        carry = (u64)(p >> 64);
    }
    return carry;
}

inline u64 scalar_submul_1(u64 *r, const u64 *a, std::size_t n, u64 b) {
    u64 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u128 p = (u128)a[i] * b + carry;
        u64 lo = (u64)p;
        u64 hi = (u64)(p >> 64);
        u64 old = r[i];
        r[i] = old - lo;
        carry = hi + (old < lo ? 1u : 0u);
    }
    return carry;
}

inline int scalar_lehmer2_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n,
                             u64 a00, u64 a01, u64 a10, u64 a11) {
    std::int64_t cx = 0, cy = 0;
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
        cx = (std::int64_t)ph;
        mul64(a11, y[i], ph, pl);
        mul64(a10, x[i], qh, ql);
        sub128_pair(ph, pl, qh, ql);
        s = pl + (u64)cy;
        c = (s < pl) ? 1u : 0u;
        pl = s;
        ph = ph + (u64)(cy < 0 ? ~(u64)0 : 0) + c;
        oy[i] = pl;
        cy = (std::int64_t)ph;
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

// 52-bit digit scalar reference (base 2^52).
inline void mul52_parts(u64 a, u64 b, u64 &hi52, u64 &lo52) {
    u64 p_lo, p_hi;
    mul64(a & kIfmaDigitMask, b & kIfmaDigitMask, p_hi, p_lo);
    lo52 = p_lo & kIfmaDigitMask;
    hi52 = ((p_hi << (64u - kIfmaDigitBits)) | (p_lo >> kIfmaDigitBits)) & kIfmaDigitMask;
}

inline u64 scalar_mul_1_52(u64 *r, const u64 *a, std::size_t n, u64 c) {
    const u64 cc = c & kIfmaDigitMask;
    u64 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 p_lo, p_hi;
        mul52_parts(a[i], cc, p_hi, p_lo);
        u64 s = p_lo + carry;
        r[i] = s & kIfmaDigitMask;
        carry = p_hi + (s >> kIfmaDigitBits);
    }
    return carry & kIfmaDigitMask;
}

inline u64 scalar_addmul_1_52(u64 *r, const u64 *a, std::size_t n, u64 c) {
    const u64 cc = c & kIfmaDigitMask;
    u64 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u64 p_lo, p_hi;
        mul52_parts(a[i], cc, p_hi, p_lo);
        u64 s = (r[i] & kIfmaDigitMask) + p_lo + carry;
        r[i] = s & kIfmaDigitMask;
        carry = p_hi + (s >> kIfmaDigitBits);
    }
    return carry & kIfmaDigitMask;
}

} // namespace detail

// ---------------- AVX-512 IFMA 52x52 -> 104 kernels ----------------
#if GJ_HAL_X86
__attribute__((target("avx512f,avx512ifma")))
inline u64 ifma52_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) {
    const u64 cc = c & kIfmaDigitMask;
    const __m512i vmask = _mm512_set1_epi64((long long)kIfmaDigitMask);
    const __m512i vc = _mm512_set1_epi64((long long)cc);
    const __m512i zero = _mm512_setzero_si512();
    u64 carry = 0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_and_si512(_mm512_loadu_si512((const void *)(a + i)), vmask);
        __m512i lo = _mm512_madd52lo_epu64(zero, va, vc);
        __m512i hi = _mm512_madd52hi_epu64(zero, va, vc);
        alignas(64) u64 loA[8];
        alignas(64) u64 hiA[8];
        _mm512_store_si512((void *)loA, lo);
        _mm512_store_si512((void *)hiA, hi);
        for (int j = 0; j < 8; ++j) {
            u64 s = loA[j] + carry;
            r[i + (std::size_t)j] = s & kIfmaDigitMask;
            carry = hiA[j] + (s >> kIfmaDigitBits);
        }
    }
    for (; i < n; ++i) {
        u64 p_lo, p_hi;
        detail::mul52_parts(a[i], cc, p_hi, p_lo);
        u64 s = p_lo + carry;
        r[i] = s & kIfmaDigitMask;
        carry = p_hi + (s >> kIfmaDigitBits);
    }
    return carry & kIfmaDigitMask;
}

__attribute__((target("avx512f,avx512ifma")))
inline u64 ifma52_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 c) {
    const u64 cc = c & kIfmaDigitMask;
    const __m512i vmask = _mm512_set1_epi64((long long)kIfmaDigitMask);
    const __m512i vc = _mm512_set1_epi64((long long)cc);
    const __m512i zero = _mm512_setzero_si512();
    u64 carry = 0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_and_si512(_mm512_loadu_si512((const void *)(a + i)), vmask);
        __m512i lo = _mm512_madd52lo_epu64(zero, va, vc);
        __m512i hi = _mm512_madd52hi_epu64(zero, va, vc);
        alignas(64) u64 loA[8];
        alignas(64) u64 hiA[8];
        _mm512_store_si512((void *)loA, lo);
        _mm512_store_si512((void *)hiA, hi);
        for (int j = 0; j < 8; ++j) {
            const std::size_t idx = i + (std::size_t)j;
            u64 s = loA[j] + (r[idx] & kIfmaDigitMask) + carry;
            r[idx] = s & kIfmaDigitMask;
            carry = hiA[j] + (s >> kIfmaDigitBits);
        }
    }
    for (; i < n; ++i) {
        u64 p_lo, p_hi;
        detail::mul52_parts(a[i], cc, p_hi, p_lo);
        u64 s = (r[i] & kIfmaDigitMask) + p_lo + carry;
        r[i] = s & kIfmaDigitMask;
        carry = p_hi + (s >> kIfmaDigitBits);
    }
    return carry & kIfmaDigitMask;
}
#endif

// ---------------- AVX-512 64-bit limb kernels ----------------
// Independent 64-bit limb path (does not reuse the AVX2/gjbin provider).
// AVX-512 has no 64x64->128 vector multiply, so 64x64->128 products are
// built from four 32x32->64 vpmuludq products per qword lane (8 lanes at a
// time), then the dependent carry/borrow chain is propagated in order.
// All instructions used here belong to AVX-512F (no AVX-512DQ/IFMA needed).
#if GJ_HAL_X86
__attribute__((target("avx512f")))
inline void avx512_mul64x8_vec(__m512i va, __m512i vb, __m512i &lo, __m512i &hi) {
    const __m512i m32 = _mm512_set1_epi64((long long)0xffffffffULL);
    __m512i alo = _mm512_and_si512(va, m32);
    __m512i ahi = _mm512_srli_epi64(va, 32);
    __m512i blo = _mm512_and_si512(vb, m32);
    __m512i bhi = _mm512_srli_epi64(vb, 32);
    __m512i p0 = _mm512_mul_epu32(alo, blo);
    __m512i p1 = _mm512_mul_epu32(alo, bhi);
    __m512i p2 = _mm512_mul_epu32(ahi, blo);
    __m512i p3 = _mm512_mul_epu32(ahi, bhi);
    __m512i s = _mm512_add_epi64(p1, p2);
    __mmask8 sc = _mm512_cmplt_epu64_mask(s, p1); // p1+p2 carried past bit 64
    lo = _mm512_add_epi64(p0, _mm512_slli_epi64(s, 32));
    __mmask8 lc = _mm512_cmplt_epu64_mask(lo, p0); // p0 + (s<<32) carried
    hi = _mm512_add_epi64(p3, _mm512_srli_epi64(s, 32));
    hi = _mm512_mask_add_epi64(hi, sc, hi, _mm512_set1_epi64((long long)1 << 32));
    hi = _mm512_mask_add_epi64(hi, lc, hi, _mm512_set1_epi64(1));
}

__attribute__((target("avx512f")))
inline void avx512_mul64x8(const u64 *a, u64 c, u64 lo[8], u64 hi[8]) {
    __m512i va = _mm512_loadu_si512((const void *)a);
    __m512i vb = _mm512_set1_epi64((long long)c);
    __m512i vl, vh;
    avx512_mul64x8_vec(va, vb, vl, vh);
    _mm512_storeu_si512((void *)lo, vl);
    _mm512_storeu_si512((void *)hi, vh);
}

__attribute__((target("avx512f")))
inline u64 avx512_add_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) {
    u64 carry = 0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __m512i vs = _mm512_add_epi64(va, vb);
        __mmask8 cm = _mm512_cmplt_epu64_mask(vs, va);
        alignas(64) u64 s[8];
        _mm512_store_si512((void *)s, vs);
        for (int j = 0; j < 8; ++j) {
            u64 x = s[j] + carry;
            u64 e = (x < s[j]) ? 1u : 0u;
            r[i + (std::size_t)j] = x;
            carry = (u64)((cm >> j) & 1u) + e;
        }
    }
    for (; i < n; ++i) {
        u64 s1 = a[i] + b[i];
        u64 c1 = (s1 < a[i]) ? 1u : 0u;
        u64 s2 = s1 + carry;
        u64 c2 = (s2 < s1) ? 1u : 0u;
        r[i] = s2;
        carry = c1 + c2;
    }
    return carry;
}

__attribute__((target("avx512f")))
inline u64 avx512_sub_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) {
    u64 borrow = 0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __m512i vd = _mm512_sub_epi64(va, vb);
        __mmask8 bm = _mm512_cmplt_epu64_mask(va, vb);
        alignas(64) u64 d[8];
        _mm512_store_si512((void *)d, vd);
        for (int j = 0; j < 8; ++j) {
            u64 x = d[j] - borrow;
            u64 e = (d[j] < borrow) ? 1u : 0u;
            r[i + (std::size_t)j] = x;
            borrow = (u64)((bm >> j) & 1u) + e;
        }
    }
    for (; i < n; ++i) {
        u64 d1 = a[i] - b[i];
        u64 b1 = (a[i] < b[i]) ? 1u : 0u;
        u64 d2 = d1 - borrow;
        u64 b2 = (d1 < borrow) ? 1u : 0u;
        r[i] = d2;
        borrow = b1 + b2;
    }
    return borrow;
}

__attribute__((target("avx512f")))
inline int avx512_cmp(const u64 *a, const u64 *b, std::size_t n) {
    std::size_t i = n;
    while (i >= 8) {
        i -= 8;
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __mmask8 ne = _mm512_cmpneq_epi64_mask(va, vb);
        if (ne) {
            int j = 31 - __builtin_clz((unsigned)ne);
            return (a[i + (std::size_t)j] > b[i + (std::size_t)j]) ? 1 : -1;
        }
    }
    for (; i > 0; --i) {
        if (a[i - 1] > b[i - 1]) return 1;
        if (a[i - 1] < b[i - 1]) return -1;
    }
    return 0;
}

__attribute__((target("avx512f")))
inline u64 avx512_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) {
    u64 carry = 0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        alignas(64) u64 lo[8], hi[8];
        avx512_mul64x8(a + i, c, lo, hi);
        for (int j = 0; j < 8; ++j) {
            u64 s = lo[j] + carry;
            r[i + (std::size_t)j] = s;
            carry = hi[j] + (s < lo[j] ? 1u : 0u);
        }
    }
    for (; i < n; ++i) {
        u128 p = (u128)a[i] * c + carry;
        r[i] = (u64)p;
        carry = (u64)(p >> 64);
    }
    return carry;
}

__attribute__((target("avx512f")))
inline u64 avx512_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 c) {
    u64 carry = 0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        alignas(64) u64 lo[8], hi[8];
        avx512_mul64x8(a + i, c, lo, hi);
        for (int j = 0; j < 8; ++j) {
            const std::size_t idx = i + (std::size_t)j;
            u128 t = (u128)lo[j] + r[idx] + carry;
            r[idx] = (u64)t;
            carry = hi[j] + (u64)(t >> 64);
        }
    }
    for (; i < n; ++i) {
        u128 p = (u128)a[i] * c + r[i] + carry;
        r[i] = (u64)p;
        carry = (u64)(p >> 64);
    }
    return carry;
}

__attribute__((target("avx512f")))
inline u64 avx512_submul_1(u64 *r, const u64 *a, std::size_t n, u64 c) {
    u64 carry = 0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        alignas(64) u64 lo[8], hi[8];
        avx512_mul64x8(a + i, c, lo, hi);
        for (int j = 0; j < 8; ++j) {
            const std::size_t idx = i + (std::size_t)j;
            u64 plo = lo[j] + carry;
            u64 phi = hi[j] + (plo < lo[j] ? 1u : 0u);
            u64 old = r[idx];
            r[idx] = old - plo;
            carry = phi + (old < plo ? 1u : 0u);
        }
    }
    for (; i < n; ++i) {
        u128 p = (u128)a[i] * c + carry;
        u64 plo = (u64)p;
        u64 phi = (u64)(p >> 64);
        u64 old = r[i];
        r[i] = old - plo;
        carry = phi + (old < plo ? 1u : 0u);
    }
    return carry;
}
#endif

// ---------------- ARM64 NEON kernels ----------------
#if GJ_HAL_ARM64
inline u64 neon_add_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) {
    u64 carry = 0;
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        uint64x2_t va = vld1q_u64(a + i);
        uint64x2_t vb = vld1q_u64(b + i);
        uint64x2_t vs = vaddq_u64(va, vb);
        uint64x2_t vc = vcgtq_u64(va, vs); // lane overflow flag (sum wrapped below a)
        u64 s0 = vgetq_lane_u64(vs, 0);
        u64 s1 = vgetq_lane_u64(vs, 1);
        u64 c0 = vgetq_lane_u64(vc, 0) & 1u;
        u64 c1 = vgetq_lane_u64(vc, 1) & 1u;
        u64 x0 = s0 + carry;
        u64 e0 = (x0 < s0) ? 1u : 0u;
        c0 += e0;
        u64 x1 = s1 + c0;
        u64 e1 = (x1 < s1) ? 1u : 0u;
        c1 += e1;
        r[i] = x0;
        r[i + 1] = x1;
        carry = c1;
    }
    for (; i < n; ++i) {
        u64 s1 = a[i] + b[i];
        u64 c1 = (s1 < a[i]) ? 1u : 0u;
        u64 s2 = s1 + carry;
        u64 c2 = (s2 < s1) ? 1u : 0u;
        r[i] = s2;
        carry = c1 + c2;
    }
    return carry;
}

inline u64 neon_sub_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) {
    u64 borrow = 0;
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        uint64x2_t va = vld1q_u64(a + i);
        uint64x2_t vb = vld1q_u64(b + i);
        uint64x2_t vd = vsubq_u64(va, vb);
        uint64x2_t vc = vcgtq_u64(vb, va); // lane borrow flag
        u64 d0 = vgetq_lane_u64(vd, 0);
        u64 d1 = vgetq_lane_u64(vd, 1);
        u64 b0 = vgetq_lane_u64(vc, 0) & 1u;
        u64 b1 = vgetq_lane_u64(vc, 1) & 1u;
        u64 x0 = d0 - borrow;
        u64 e0 = (d0 < borrow) ? 1u : 0u;
        b0 += e0;
        u64 x1 = d1 - b0;
        u64 e1 = (d1 < b0) ? 1u : 0u;
        b1 += e1;
        r[i] = x0;
        r[i + 1] = x1;
        borrow = b1;
    }
    for (; i < n; ++i) {
        u64 d1 = a[i] - b[i];
        u64 b1 = (a[i] < b[i]) ? 1u : 0u;
        u64 d2 = d1 - borrow;
        u64 b2 = (d1 < borrow) ? 1u : 0u;
        r[i] = d2;
        borrow = b1 + b2;
    }
    return borrow;
}

inline int neon_cmp(const u64 *a, const u64 *b, std::size_t n) {
    std::size_t i = n;
    while (i >= 2) {
        i -= 2;
        uint64x2_t va = vld1q_u64(a + i);
        uint64x2_t vb = vld1q_u64(b + i);
        uint64x2_t vgt = vcgtq_u64(va, vb);
        uint64x2_t vlt = vcgtq_u64(vb, va);
        u64 g1 = vgetq_lane_u64(vgt, 1), g0 = vgetq_lane_u64(vgt, 0);
        u64 l1 = vgetq_lane_u64(vlt, 1), l0 = vgetq_lane_u64(vlt, 0);
        if (g1) return 1;
        if (l1) return -1;
        if (g0) return 1;
        if (l0) return -1;
    }
    if (i == 1 && a[0] != b[0]) return a[0] > b[0] ? 1 : -1;
    return 0;
}

// NEON has no 64x64->128 vector multiply either; split each qword into two
// 32-bit halves and combine four vmull_u32 (2x32->64) products per lane.
inline void neon_mul64x2(const uint64x2_t va, const uint64x2_t vb, uint64x2_t &lo, uint64x2_t &hi) {
    uint32x4_t au = vreinterpretq_u32_u64(va);
    uint32x4_t bu = vreinterpretq_u32_u64(vb);
    uint32x4x2_t az = vuzpq_u32(au, bu); // val0=[a0l,a1l,b0l,b1l], val1=[a0h,a1h,b0h,b1h]
    uint32x2_t alo = vget_low_u32(az.val[0]);
    uint32x2_t blo = vget_high_u32(az.val[0]);
    uint32x2_t ahi = vget_low_u32(az.val[1]);
    uint32x2_t bhi = vget_high_u32(az.val[1]);
    uint64x2_t p0 = vmull_u32(alo, blo);
    uint64x2_t p1 = vmull_u32(alo, bhi);
    uint64x2_t p2 = vmull_u32(ahi, blo);
    uint64x2_t p3 = vmull_u32(ahi, bhi);
    uint64x2_t s = vaddq_u64(p1, p2);
    uint64x2_t sc = vshrq_n_u64(vcgtq_u64(p1, s), 63); // 1 if p1+p2 overflowed
    uint64x2_t tlo = vaddq_u64(p0, vshlq_n_u64(s, 32));
    uint64x2_t lc = vshrq_n_u64(vcgtq_u64(p0, tlo), 63);
    uint64x2_t thi = vaddq_u64(p3, vshrq_n_u64(s, 32));
    thi = vaddq_u64(thi, vshlq_n_u64(sc, 32));
    thi = vaddq_u64(thi, lc);
    lo = tlo;
    hi = thi;
}

inline u64 neon_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) {
    const uint64x2_t vc = vdupq_n_u64(c);
    u64 carry = 0;
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        uint64x2_t va = vld1q_u64(a + i);
        uint64x2_t lo, hi;
        neon_mul64x2(va, vc, lo, hi);
        u64 lo0 = vgetq_lane_u64(lo, 0), lo1 = vgetq_lane_u64(lo, 1);
        u64 hi0 = vgetq_lane_u64(hi, 0), hi1 = vgetq_lane_u64(hi, 1);
        u64 s0 = lo0 + carry;
        r[i] = s0;
        carry = hi0 + (s0 < lo0 ? 1u : 0u);
        u64 s1 = lo1 + carry;
        r[i + 1] = s1;
        carry = hi1 + (s1 < lo1 ? 1u : 0u);
    }
    for (; i < n; ++i) {
        u128 p = (u128)a[i] * c + carry;
        r[i] = (u64)p;
        carry = (u64)(p >> 64);
    }
    return carry;
}

inline u64 neon_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 c) {
    const uint64x2_t vc = vdupq_n_u64(c);
    u64 carry = 0;
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        uint64x2_t va = vld1q_u64(a + i);
        uint64x2_t vr = vld1q_u64(r + i);
        uint64x2_t lo, hi;
        neon_mul64x2(va, vc, lo, hi);
        u64 lo0 = vgetq_lane_u64(lo, 0), lo1 = vgetq_lane_u64(lo, 1);
        u64 hi0 = vgetq_lane_u64(hi, 0), hi1 = vgetq_lane_u64(hi, 1);
        u64 r0 = vgetq_lane_u64(vr, 0), r1 = vgetq_lane_u64(vr, 1);
        u128 t0 = (u128)lo0 + r0 + carry;
        r[i] = (u64)t0;
        carry = hi0 + (u64)(t0 >> 64);
        u128 t1 = (u128)lo1 + r1 + carry;
        r[i + 1] = (u64)t1;
        carry = hi1 + (u64)(t1 >> 64);
    }
    for (; i < n; ++i) {
        u128 p = (u128)a[i] * c + r[i] + carry;
        r[i] = (u64)p;
        carry = (u64)(p >> 64);
    }
    return carry;
}

inline u64 neon_submul_1(u64 *r, const u64 *a, std::size_t n, u64 c) {
    const uint64x2_t vc = vdupq_n_u64(c);
    u64 carry = 0;
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        uint64x2_t va = vld1q_u64(a + i);
        uint64x2_t vr = vld1q_u64(r + i);
        uint64x2_t lo, hi;
        neon_mul64x2(va, vc, lo, hi);
        u64 lo0 = vgetq_lane_u64(lo, 0), lo1 = vgetq_lane_u64(lo, 1);
        u64 hi0 = vgetq_lane_u64(hi, 0), hi1 = vgetq_lane_u64(hi, 1);
        u64 old0 = vgetq_lane_u64(vr, 0), old1 = vgetq_lane_u64(vr, 1);
        u64 plo0 = lo0 + carry;
        u64 phi0 = hi0 + (plo0 < lo0 ? 1u : 0u);
        r[i] = old0 - plo0;
        carry = phi0 + (old0 < plo0 ? 1u : 0u);
        u64 plo1 = lo1 + carry;
        u64 phi1 = hi1 + (plo1 < lo1 ? 1u : 0u);
        r[i + 1] = old1 - plo1;
        carry = phi1 + (old1 < plo1 ? 1u : 0u);
    }
    for (; i < n; ++i) {
        u128 p = (u128)a[i] * c + carry;
        u64 plo = (u64)p;
        u64 phi = (u64)(p >> 64);
        u64 old = r[i];
        r[i] = old - plo;
        carry = phi + (old < plo ? 1u : 0u);
    }
    return carry;
}
#endif

// ---------------- stats-instrumented trampolines ----------------
namespace detail {

inline u64 t_scalar_add_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) { ++stats().add_n; return scalar_add_n(r, a, b, n); }
inline u64 t_scalar_sub_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) { ++stats().sub_n; return scalar_sub_n(r, a, b, n); }
inline int t_scalar_cmp(const u64 *a, const u64 *b, std::size_t n) { ++stats().cmp; return scalar_cmp(a, b, n); }
inline u64 t_scalar_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().mul_1; return scalar_mul_1(r, a, n, c); }
inline u64 t_scalar_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().addmul_1; return scalar_addmul_1(r, a, n, c); }
inline u64 t_scalar_submul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().submul_1; return scalar_submul_1(r, a, n, c); }
inline int t_scalar_lehmer2_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n, u64 a00, u64 a01, u64 a10, u64 a11) {
    ++stats().lehmer2_eq; return scalar_lehmer2_eq(ox, oy, x, y, n, a00, a01, a10, a11);
}
inline int t_scalar_lehmer2_add_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n, u64 a00, u64 a01, u64 a10, u64 a11) {
    ++stats().lehmer2_add_eq; return scalar_lehmer2_add_eq(ox, oy, x, y, n, a00, a01, a10, a11);
}
inline u64 t_scalar_mul_1_52(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().mul_1_52; return scalar_mul_1_52(r, a, n, c); }
inline u64 t_scalar_addmul_1_52(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().addmul_1_52; return scalar_addmul_1_52(r, a, n, c); }

inline Ops scalarOps() {
    Ops o = {};
    o.add_n = &t_scalar_add_n;
    o.sub_n = &t_scalar_sub_n;
    o.cmp = &t_scalar_cmp;
    o.mul_1 = &t_scalar_mul_1;
    o.addmul_1 = &t_scalar_addmul_1;
    o.submul_1 = &t_scalar_submul_1;
    o.lehmer2_eq = &t_scalar_lehmer2_eq;
    o.lehmer2_add_eq = &t_scalar_lehmer2_add_eq;
    o.mul_1_52 = &t_scalar_mul_1_52;
    o.addmul_1_52 = &t_scalar_addmul_1_52;
    return o;
}

#if GJ_HAL_X86_ASM
inline u64 t_base_add_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) { ++stats().add_n; return gjmpn_add_n(r, a, b, n); }
inline u64 t_base_sub_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) { ++stats().sub_n; return gjmpn_sub_n(r, a, b, n); }
inline int t_base_cmp(const u64 *a, const u64 *b, std::size_t n) { ++stats().cmp; return gjmpn_cmp(a, b, n); }
inline u64 t_base_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().mul_1; return gjmpn_mul_1_base(r, a, n, c); }
inline u64 t_base_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().addmul_1; return gjmpn_addmul_1_base(r, a, n, c); }
inline u64 t_base_submul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().submul_1; return gjmpn_submul_1_base(r, a, n, c); }
inline int t_base_lehmer2_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n, u64 a00, u64 a01, u64 a10, u64 a11) {
    ++stats().lehmer2_eq;
    if (n == 0) { ox[0] = 0; oy[0] = 0; return 1; }
    return gjmpn_lehmer2_eq(ox, oy, x, y, n, a00, a01, a10, a11);
}
inline int t_base_lehmer2_add_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n, u64 a00, u64 a01, u64 a10, u64 a11) {
    ++stats().lehmer2_add_eq;
    if (n == 0) { ox[0] = 0; oy[0] = 0; return 1; }
    return gjmpn_lehmer2_add_eq(ox, oy, x, y, n, a00, a01, a10, a11);
}

inline Ops baseOps() {
    Ops o = scalarOps();
    o.add_n = &t_base_add_n;
    o.sub_n = &t_base_sub_n;
    o.cmp = &t_base_cmp;
    o.mul_1 = &t_base_mul_1;
    o.addmul_1 = &t_base_addmul_1;
    o.submul_1 = &t_base_submul_1;
    o.lehmer2_eq = &t_base_lehmer2_eq;
    o.lehmer2_add_eq = &t_base_lehmer2_add_eq;
    return o;
}

inline u64 t_adx_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().mul_1; return gjmpn_mul_1_bmi2adx(r, a, n, c); }
inline u64 t_adx_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().addmul_1; return gjmpn_addmul_1_bmi2adx(r, a, n, c); }
inline u64 t_adx_submul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().submul_1; return gjmpn_submul_1_bmi2adx(r, a, n, c); }

inline Ops bmi2AdxOps() {
    Ops o = baseOps();
    o.mul_1 = &t_adx_mul_1;
    o.addmul_1 = &t_adx_addmul_1;
    o.submul_1 = &t_adx_submul_1;
    return o;
}
#endif

// Global provider for AVX2/gjbin (set once by selectBackend when provided).
inline Ops &extAvx2Ops() {
    static Ops o = scalarOps();
    return o;
}
inline bool &extAvx2Valid() {
    static bool v = false;
    return v;
}

inline u64 t_ext_add_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) { ++stats().add_n; return extAvx2Ops().add_n(r, a, b, n); }
inline u64 t_ext_sub_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) { ++stats().sub_n; return extAvx2Ops().sub_n(r, a, b, n); }
inline int t_ext_cmp(const u64 *a, const u64 *b, std::size_t n) { ++stats().cmp; return extAvx2Ops().cmp(a, b, n); }
inline u64 t_ext_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().mul_1; return extAvx2Ops().mul_1(r, a, n, c); }
inline u64 t_ext_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().addmul_1; return extAvx2Ops().addmul_1(r, a, n, c); }
inline u64 t_ext_submul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().submul_1; return extAvx2Ops().submul_1(r, a, n, c); }
inline int t_ext_lehmer2_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n, u64 a00, u64 a01, u64 a10, u64 a11) {
    ++stats().lehmer2_eq;
    if (n == 0) { ox[0] = 0; oy[0] = 0; return 1; }
    return extAvx2Ops().lehmer2_eq(ox, oy, x, y, n, a00, a01, a10, a11);
}
inline int t_ext_lehmer2_add_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, std::size_t n, u64 a00, u64 a01, u64 a10, u64 a11) {
    ++stats().lehmer2_add_eq;
    if (n == 0) { ox[0] = 0; oy[0] = 0; return 1; }
    return extAvx2Ops().lehmer2_add_eq(ox, oy, x, y, n, a00, a01, a10, a11);
}

inline Ops externalOps() {
    Ops o = scalarOps();
    o.add_n = &t_ext_add_n;
    o.sub_n = &t_ext_sub_n;
    o.cmp = &t_ext_cmp;
    o.mul_1 = &t_ext_mul_1;
    o.addmul_1 = &t_ext_addmul_1;
    o.submul_1 = &t_ext_submul_1;
    o.lehmer2_eq = &t_ext_lehmer2_eq;
    o.lehmer2_add_eq = &t_ext_lehmer2_add_eq;
    return o;
}

#if GJ_HAL_X86
inline u64 t_ifma_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().mul_1_52; return ifma52_mul_1(r, a, n, c); }
inline u64 t_ifma_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().addmul_1_52; return ifma52_addmul_1(r, a, n, c); }
inline u64 t_avx512_add_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) { ++stats().add_n; return avx512_add_n(r, a, b, n); }
inline u64 t_avx512_sub_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) { ++stats().sub_n; return avx512_sub_n(r, a, b, n); }
inline int t_avx512_cmp(const u64 *a, const u64 *b, std::size_t n) { ++stats().cmp; return avx512_cmp(a, b, n); }
inline u64 t_avx512_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().mul_1; return avx512_mul_1(r, a, n, c); }
inline u64 t_avx512_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().addmul_1; return avx512_addmul_1(r, a, n, c); }
inline u64 t_avx512_submul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().submul_1; return avx512_submul_1(r, a, n, c); }
inline Ops avx512Ops() {
    Ops o = scalarOps();
    o.add_n = &t_avx512_add_n;
    o.sub_n = &t_avx512_sub_n;
    o.cmp = &t_avx512_cmp;
    o.mul_1 = &t_avx512_mul_1;
    o.addmul_1 = &t_avx512_addmul_1;
    o.submul_1 = &t_avx512_submul_1;
    return o;
}
#endif

#if GJ_HAL_ARM64
inline u64 t_neon_add_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) { ++stats().add_n; return neon_add_n(r, a, b, n); }
inline u64 t_neon_sub_n(u64 *r, const u64 *a, const u64 *b, std::size_t n) { ++stats().sub_n; return neon_sub_n(r, a, b, n); }
inline int t_neon_cmp(const u64 *a, const u64 *b, std::size_t n) { ++stats().cmp; return neon_cmp(a, b, n); }
inline u64 t_neon_mul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().mul_1; return neon_mul_1(r, a, n, c); }
inline u64 t_neon_addmul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().addmul_1; return neon_addmul_1(r, a, n, c); }
inline u64 t_neon_submul_1(u64 *r, const u64 *a, std::size_t n, u64 c) { ++stats().submul_1; return neon_submul_1(r, a, n, c); }
#endif

} // namespace detail

inline bool backendAvailable(BackendId id, const Capabilities &c, bool hasAvx2Provider) {
    switch (id) {
        case BackendId::Scalar: return true;
        case BackendId::X86Base: return c.x86_asm;
        case BackendId::Bmi2Adx: return c.x86_asm && c.bmi2 && c.adx;
        case BackendId::Avx2: return c.avx2 && hasAvx2Provider;
        case BackendId::Avx512Ifma: return c.avx512ifma && c.avx512f;
        case BackendId::Neon: return c.arm_neon;
    }
    return false;
}

inline BackendId autoBackend(const Capabilities &c, bool hasAvx2Provider) {
    if (backendAvailable(BackendId::Avx512Ifma, c, hasAvx2Provider)) return BackendId::Avx512Ifma;
    if (backendAvailable(BackendId::Avx2, c, hasAvx2Provider)) return BackendId::Avx2;
    if (backendAvailable(BackendId::Bmi2Adx, c, hasAvx2Provider)) return BackendId::Bmi2Adx;
    if (backendAvailable(BackendId::Neon, c, hasAvx2Provider)) return BackendId::Neon;
    if (backendAvailable(BackendId::X86Base, c, hasAvx2Provider)) return BackendId::X86Base;
    return BackendId::Scalar;
}

inline Selection resolveSelection(const char *requestedIn, const Capabilities &c, bool hasAvx2Provider) {
    const char *requested = requestedIn;
    if (!requested) requested = std::getenv("GJ_HAL_BACKEND");
    if (!requested || !*requested) requested = "auto";
    Selection s = {autoBackend(c, hasAvx2Provider), requested, false, "auto"};
    if (std::strcmp(requested, "auto") == 0) return s;
    if (std::strcmp(requested, "scalar") == 0) { s.id = BackendId::Scalar; s.reason = "forced scalar"; return s; }
    if (std::strcmp(requested, "avx2") == 0) {
        if (backendAvailable(BackendId::Avx2, c, hasAvx2Provider)) { s.id = BackendId::Avx2; s.reason = "forced avx2"; return s; }
        s.fallback = true; s.reason = "avx2 unavailable"; return s;
    }
    if (std::strcmp(requested, "avx512") == 0) {
        if (backendAvailable(BackendId::Avx512Ifma, c, hasAvx2Provider)) { s.id = BackendId::Avx512Ifma; s.reason = "forced avx512"; return s; }
        s.fallback = true; s.reason = "avx512/ifma unavailable"; return s;
    }
    if (std::strcmp(requested, "bmi2adx") == 0) {
        if (backendAvailable(BackendId::Bmi2Adx, c, hasAvx2Provider)) { s.id = BackendId::Bmi2Adx; s.reason = "forced bmi2adx"; return s; }
        s.fallback = true; s.reason = "bmi2adx unavailable"; return s;
    }
    if (std::strcmp(requested, "base") == 0) {
        if (backendAvailable(BackendId::X86Base, c, hasAvx2Provider)) { s.id = BackendId::X86Base; s.reason = "forced base"; return s; }
        s.fallback = true; s.reason = "base unavailable"; return s;
    }
    if (std::strcmp(requested, "neon") == 0) {
        if (backendAvailable(BackendId::Neon, c, hasAvx2Provider)) { s.id = BackendId::Neon; s.reason = "forced neon"; return s; }
        s.fallback = true; s.reason = "neon unavailable"; return s;
    }
    s.fallback = true;
    s.reason = "unknown switch";
    return s;
}

inline Hal makeHalFromSelection(Selection sel, const Capabilities &c, const Ops *avx2Provider) {
    ++stats().selections;
    Hal h = {};
    h.id = sel.id;
    h.name = backendName(sel.id);
    h.abi_version = 1;
    h.caps = c;
    if (sel.id == BackendId::Avx512Ifma && sel.fallback) {
        // cannot happen: resolveSelection only selects available id
    }
    if (sel.id == BackendId::Scalar) {
        h.ops = detail::scalarOps();
        return h;
    }
    if (sel.id == BackendId::Avx512Ifma) {
        // AVX-512 64-bit path is self-contained; never reuse the AVX2/gjbin provider.
#if GJ_HAL_X86
        h.ops = detail::avx512Ops();
#else
        h.ops = detail::scalarOps();
#endif
#if GJ_HAL_X86
        if (c.avx512ifma) {
            h.ops.mul_1_52 = &detail::t_ifma_mul_1;
            h.ops.addmul_1_52 = &detail::t_ifma_addmul_1;
        }
#endif
        return h;
    }
    if (sel.id == BackendId::Avx2) {
        if (avx2Provider) {
            detail::extAvx2Ops() = *avx2Provider;
            detail::extAvx2Valid() = true;
            h.ops = detail::externalOps();
            return h;
        }
        // provider missing should not be selected; safe scalar fallback
        h.id = BackendId::Scalar;
        h.name = backendName(h.id);
        h.ops = detail::scalarOps();
        return h;
    }
#if GJ_HAL_X86_ASM
    if (sel.id == BackendId::X86Base) { h.ops = detail::baseOps(); return h; }
    if (sel.id == BackendId::Bmi2Adx) { h.ops = detail::bmi2AdxOps(); return h; }
#endif
#if GJ_HAL_ARM64
    if (sel.id == BackendId::Neon) {
        h.ops = detail::scalarOps();
        h.ops.add_n = &detail::t_neon_add_n;
        h.ops.sub_n = &detail::t_neon_sub_n;
        h.ops.cmp = &detail::t_neon_cmp;
        h.ops.mul_1 = &detail::t_neon_mul_1;
        h.ops.addmul_1 = &detail::t_neon_addmul_1;
        h.ops.submul_1 = &detail::t_neon_submul_1;
        return h;
    }
#endif
    h.id = BackendId::Scalar;
    h.name = backendName(h.id);
    h.ops = detail::scalarOps();
    return h;
}

// Public selector. avx2Provider supplies AVX2 add/sub/mul adapters (gjbin on x86_64).
inline Selection selectBackend(const char *requested, const Capabilities &c, const Ops *avx2Provider) {
    return resolveSelection(requested, c, avx2Provider != nullptr);
}

inline Hal makeHal(const Selection &sel, const Capabilities &c, const Ops *avx2Provider) {
    return makeHalFromSelection(sel, c, avx2Provider);
}

struct BoundHal {
    Selection sel;
    Capabilities caps;
    Hal hal;
};

inline BoundHal selectHal(const char *requested = nullptr, const Ops *avx2Provider = nullptr) {
    BoundHal b = {};
    b.caps = detectCapabilities();
    b.sel = resolveSelection(requested, b.caps, avx2Provider != nullptr);
    b.hal = makeHalFromSelection(b.sel, b.caps, avx2Provider);
    return b;
}

} // namespace gjhal

#endif // GJ_HAL_H