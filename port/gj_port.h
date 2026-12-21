// gj_port.h - 可移植的 CPU 特性探测与多版本内核分派原型（GJ-PORT v0.1）
// 目标：基线代码不依赖编译期 -march=native / 全局 AVX2 pragma；运行时选 AVX512/AVX2/AVX/SSE2/标量，
// 其他架构（ARM/非 x86/非 GCC）自动退回标量，不产生非法指令。
#ifndef GJ_PORT_H
#define GJ_PORT_H

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace gjport {

typedef uint64_t u64;
typedef uint32_t u32;

enum CpuCap : u32 {
    CAP_SCALAR = 1u << 0,
    CAP_SSE2   = 1u << 1,
    CAP_AVX    = 1u << 2,   // AVX1 + OSXSAVE/YMM 可用
    CAP_AVX2   = 1u << 3,
    CAP_AVX512F = 1u << 4,  // AVX512F + OSXSAVE/ZMM/opmask 可用
    CAP_BMI1   = 1u << 5,
    CAP_BMI2   = 1u << 6,
    CAP_ADX    = 1u << 7
};

struct CpuCaps {
    u32 mask = CAP_SCALAR;
    bool x86 = false;
};

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) && \
    (defined(__GNUC__) || defined(__clang__))
#define GJPORT_X86_GNU 1
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#else
#define GJPORT_X86_GNU 0
#endif

inline CpuCaps detectCpu() {
    CpuCaps c;
#if GJPORT_X86_GNU
    c.x86 = true;
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    unsigned maxLeaf = 0;
    __asm__ __volatile__("cpuid" : "=a"(maxLeaf) : "a"(0) : "ebx", "ecx", "edx");
    if (maxLeaf < 1) return c;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1), "c"(0));
    bool osxsave = ((ecx >> 27) & 1u) != 0;
    bool avxBit = ((ecx >> 28) & 1u) != 0;
    bool sse2Bit = ((edx >> 26) & 1u) != 0;
    if (sse2Bit) c.mask |= CAP_SSE2;
    u64 xcr0 = 0;
    if (osxsave) {
        unsigned lo = 0, hi = 0;
        __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        xcr0 = ((u64)hi << 32) | lo;
    }
    bool ymmOk = osxsave && ((xcr0 & 0x6ULL) == 0x6ULL);
    bool zmmOk = osxsave && ((xcr0 & 0xE6ULL) == 0xE6ULL);
    if (avxBit && ymmOk) c.mask |= CAP_AVX;
    if (maxLeaf >= 7) {
        __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7), "c"(0));
        if ((ebx >> 3) & 1u) c.mask |= CAP_BMI1;
        if ((ebx >> 5) & 1u) c.mask |= CAP_AVX2;
        if ((ebx >> 8) & 1u) c.mask |= CAP_BMI2;
        if (((ebx >> 16) & 1u) && zmmOk) c.mask |= CAP_AVX512F;
        if ((ebx >> 19) & 1u) c.mask |= CAP_ADX;
    }
#else
    // 非 x86 或非 GCC/Clang 编译器：只承诺标量可执行，不假设任何 SIMD。
    c.x86 = false;
    c.mask = CAP_SCALAR;
#endif
    return c;
}

inline const CpuCaps &cpuCaps() {
    static const CpuCaps c = detectCpu();
    return c;
}

inline std::string capsString() {
    const CpuCaps &c = cpuCaps();
    std::string s = "scalar";
    if (c.mask & CAP_SSE2) s += ",sse2";
    if (c.mask & CAP_AVX) s += ",avx1";
    if (c.mask & CAP_AVX2) s += ",avx2";
    if (c.mask & CAP_AVX512F) s += ",avx512f";
    if (c.mask & CAP_BMI1) s += ",bmi1";
    if (c.mask & CAP_BMI2) s += ",bmi2";
    if (c.mask & CAP_ADX) s += ",adx";
    s += c.x86 ? " (x86)" : " (generic/fallback)";
    return s;
}

typedef void (*XorFn)(u64 *dst, const u64 *a, const u64 *b, size_t n);

inline void gjport_xor_scalar(u64 *dst, const u64 *a, const u64 *b, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = a[i] ^ b[i];
}

#if GJPORT_X86_GNU
__attribute__((target("sse2"), noinline))
inline void gjport_xor_sse2(u64 *dst, const u64 *a, const u64 *b, size_t n) {
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        __m128i x = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i y = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
        _mm_storeu_si128((__m128i *)(void *)(dst + i), _mm_xor_si128(x, y));
    }
    for (; i < n; i++) dst[i] = a[i] ^ b[i];
}

__attribute__((target("avx"), noinline))
inline void gjport_xor_avx1(u64 *dst, const u64 *a, const u64 *b, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i y = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        // AVX1 用浮点域 vxorps 承载 256 位按位异或，避免依赖 AVX2 整数指令。
        __m256 z = _mm256_xor_ps(_mm256_castsi256_ps(x), _mm256_castsi256_ps(y));
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), _mm256_castps_si256(z));
    }
    for (; i < n; i++) dst[i] = a[i] ^ b[i];
}

__attribute__((target("avx2"), noinline))
inline void gjport_xor_avx2(u64 *dst, const u64 *a, const u64 *b, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i y = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), _mm256_xor_si256(x, y));
    }
    for (; i < n; i++) dst[i] = a[i] ^ b[i];
}

__attribute__((target("avx512f"), noinline))
inline void gjport_xor_avx512(u64 *dst, const u64 *a, const u64 *b, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i x = _mm512_loadu_si512((const void *)(a + i));
        __m512i y = _mm512_loadu_si512((const void *)(b + i));
        _mm512_storeu_si512((void *)(dst + i), _mm512_xor_si512(x, y));
    }
    for (; i < n; i++) dst[i] = a[i] ^ b[i];
}
#endif

struct XorBackend {
    const char *name;
    u32 need;
    XorFn fn;
};

inline const XorBackend *xorBackends(size_t &count) {
    static const XorBackend table[] = {
        {"avx512", CAP_AVX512F,
#if GJPORT_X86_GNU
         gjport_xor_avx512
#else
         gjport_xor_scalar
#endif
        },
        {"avx2", CAP_AVX2,
#if GJPORT_X86_GNU
         gjport_xor_avx2
#else
         gjport_xor_scalar
#endif
        },
        {"avx1", CAP_AVX,
#if GJPORT_X86_GNU
         gjport_xor_avx1
#else
         gjport_xor_scalar
#endif
        },
        {"sse2", CAP_SSE2,
#if GJPORT_X86_GNU
         gjport_xor_sse2
#else
         gjport_xor_scalar
#endif
        },
        {"scalar", CAP_SCALAR, gjport_xor_scalar}
    };
    count = sizeof(table) / sizeof(table[0]);
    return table;
}

// 运行时选择：环境变量 GJ_FORCE_BACKEND=scalar|sse2|avx1|avx2|avx512 可强制指定；
// 若强制的后端当前 CPU 不支持，则安全回退到当前 CPU 可用的最高后端（绝不执行非法指令）。
inline XorFn selectXor(const char **pickedName = nullptr) {
    const CpuCaps &c = cpuCaps();
    size_t cnt = 0;
    const XorBackend *tab = xorBackends(cnt);
    const char *forced = std::getenv("GJ_FORCE_BACKEND");
    if (forced && *forced) {
        for (size_t i = 0; i < cnt; i++) {
            if (std::strcmp(forced, tab[i].name) == 0 && (c.mask & tab[i].need) &&
                (tab[i].need != CAP_AVX512F || (c.mask & CAP_AVX512F))) {
                if (pickedName) *pickedName = tab[i].name;
                return tab[i].fn;
            }
        }
    }
    for (size_t i = 0; i < cnt; i++) {
        // 逻辑阈值：AVX512 还需 AVX512F 位；其他按位判断即可。
        if ((c.mask & tab[i].need) && (tab[i].need != 0)) {
            if (pickedName) *pickedName = tab[i].name;
            return tab[i].fn;
        }
    }
    if (pickedName) *pickedName = "scalar";
    return gjport_xor_scalar;
}

} // namespace gjport
#endif