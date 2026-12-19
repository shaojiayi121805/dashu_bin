// ============================================================
//  dashu.h — 二进制 limb (base 2^64) 密码学专用大整数
//  独立头文件, 独立 header-only 头文件。
//  目标场景: RSA/DH/ECC 标量域/模幂/素数生成/模逆
//  核心:
//    - 64 位 little-endian limb, 无符号绝对值 + 符号位
//    - Montgomery CIOS/分离式约简, 预计算 R^2
//    - 64 位滑动窗口模幂, 同模数复用 Montgomery 上下文
//    - 二进制扩展/二进制 GCD, 模逆走二进制法
//    - Miller-Rabin 多底数并行 (轻量持久线程池)
//    - NextPrime: 小素数筛 + 候选并行先过 base-2
//  仅依赖 C++11 标准库。
// ============================================================
#ifndef GJDJF_BIN_H
#define GJDJF_BIN_H

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <deque>
#include <atomic>
#include <chrono>
#include <new>
#include <type_traits>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// ---- 线程本地回收的 u64 limb 向量: 无参构造不写零 + 单槽快速复用 ----
// Windows x64: 通过 TEB TlsSlots[64] (gs:0x1480) 直接读写本线程槽位，
// 避开 malloc/delete 的 ~25ns 开销；其他平台回退到 operator new/delete。
struct GjAllocHdr { size_t bytes; size_t pad; };
#if defined(_WIN64) && (defined(__x86_64__) || defined(__amd64__)) && defined(__GNUC__)
static inline DWORD gjallocTlsIndex() {
    static const DWORD idx = (DWORD)TlsAlloc();
    return idx;
}
static inline void *gjallocTebGet() {
    DWORD idx = gjallocTlsIndex();
    if (idx >= 64) return nullptr;
    void *r;
    __asm__("movq %%gs:0x1480(,%1,8), %0" : "=r"(r) : "r"((unsigned long long)idx));
    return r;
}
static inline void gjallocTebSet(void *p) {
    DWORD idx = gjallocTlsIndex();
    if (idx >= 64) return;
    __asm__("movq %0, %%gs:0x1480(,%1,8)" :: "r"(p), "r"((unsigned long long)idx) : "memory");
}
#endif
template<class T>
struct GjAlloc {
    using value_type = T;
    GjAlloc() noexcept {}
    template<class U> GjAlloc(const GjAlloc<U>&) noexcept {}
    T *allocate(size_t n) {
        size_t bytes = (n ? n : 1) * sizeof(T);
#if defined(_WIN64) && (defined(__x86_64__) || defined(__amd64__)) && defined(__GNUC__)
        if (bytes >= 256) {
            // TLS 空闲链表：按首次适配取回一块不再直接撞 operator new
            GjAllocHdr *prev = nullptr;
            GjAllocHdr *cur = (GjAllocHdr*)gjallocTebGet();
            int steps = 0;
            while (cur && steps < 24) {
                GjAllocHdr *nxt = (GjAllocHdr*)cur->pad;
                if (cur->bytes >= bytes) {
                    if (prev) prev->pad = (size_t)nxt;
                    else gjallocTebSet(nxt);
                    cur->pad = 0;
                    return (T*)(cur + 1);
                }
                prev = cur; cur = nxt; steps++;
            }
        }
#endif
        GjAllocHdr *h = (GjAllocHdr*)::operator new(sizeof(GjAllocHdr) + bytes);
        h->bytes = bytes; h->pad = 0;
        return (T*)(h + 1);
    }
    void deallocate(T *p, size_t) noexcept {
        if (!p) return;
        GjAllocHdr *h = ((GjAllocHdr*)p) - 1;
#if defined(_WIN64) && (defined(__x86_64__) || defined(__amd64__)) && defined(__GNUC__)
        if (h->bytes >= 256 && h->bytes <= (1u << 20)) {
            GjAllocHdr *head = (GjAllocHdr*)gjallocTebGet();
            GjAllocHdr *cur = head;
            int cnt = 0;
            size_t total = 0;
            while (cur && cnt < 24) {
                total += cur->bytes;
                cur = (GjAllocHdr*)cur->pad;
                cnt++;
            }
            if (cnt < 24 && total + h->bytes <= (4u << 20)) {
                h->pad = (size_t)head;
                gjallocTebSet(h);
                return;
            }
        }
#endif
        ::operator delete((void*)h);
    }
    template<class U, class... Args>
    typename std::enable_if<sizeof...(Args) == 0>::type construct(U *p) {
        ::new((void*)p) U;
    }
    template<class U, class F, class... R>
    void construct(U *p, F &&f, R &&... r) {
        ::new((void*)p) U(std::forward<F>(f), std::forward<R>(r)...);
    }
    template<class U> void destroy(U *p) { p->~U(); }
    bool operator==(const GjAlloc&) const noexcept { return true; }
    bool operator!=(const GjAlloc&) const noexcept { return false; }
};
using GjVec = std::vector<uint64_t, GjAlloc<uint64_t>>;

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3,unroll-loops")
#if (defined(__x86_64__) || defined(__amd64__)) && !defined(GJ_NO_CPU_NATIVE)
#if __GNUC__ >= 12
#pragma GCC target("avx2,bmi,bmi2")
#else
#pragma GCC target("avx2,bmi,bmi2")
#endif
#endif
#endif

// ------------------------------------------------------------
//  CUDA / GPU 并行（二进制 limb 版，默认不启用）
// ------------------------------------------------------------
// GJBIN_ENABLE_CUDA : 置 1 才把 GPU 接口编进头文件；此时必须把
//                    dashu_cuda.cu 一起编进程序（或链上它的 obj），
//                    否则链接期会报找不到 gjbin_cuda_* 符号。
//                    置 0（默认）时头文件完全自包含、零 CUDA 依赖。
// 运行时开关 gjbin_cuda_g_enabled 默认 0（关闭）：
//                    调普通函数（* / sqr / powMod ...）时不启用 GPU 分流；
//                    需要时调 gjbin::Gpu::Enable()（或 SetEnabled(true)）
//                    打开自动分流；Disable() 随时关回 CPU。
// GJBIN_CUDA_MIN_LIMBS : 自动分流门槛，按 NTT 变换长度 n（u32 字，2 的幂）
//                    计，默认 16384（约 5 万位十进制）。测试环境（NVIDIA GPU）实测：
//                    2 万位 CPU 0.18ms / GPU 0.42ms；5 万位 0.76/0.46；
//                    10 万位 2.32/0.62；20 万位 6.75/1.09。故门槛取 16384
//                    （n≥16384 即 ≥5 万位才自动走 GPU，以下 CPU 更快）。
// GJBIN_CUDA_BATCH_MAX : 批量接口默认分组大小。
// ------------------------------------------------------------
#ifndef GJBIN_ENABLE_CUDA
#define GJBIN_ENABLE_CUDA 0
#endif
#ifndef GJBIN_CUDA_MIN_LIMBS
#define GJBIN_CUDA_MIN_LIMBS 16384
#endif
#ifndef GJBIN_CUDA_BATCH_MAX
#define GJBIN_CUDA_BATCH_MAX 32
#endif

#if GJBIN_ENABLE_CUDA
extern "C" {
int  gjbin_cuda_probe(void);
int  gjbin_cuda_info(char *name, int nameLen, int *smCount, long long *memMB,
                     int *ccMajor, int *ccMinor, int *maxThreadsPerSM);
int  gjbin_cuda_mul(const uint64_t *a, int la, const uint64_t *b, int lb,
                    uint64_t *out, int *outLen, int square);
int  gjbin_cuda_mul_direct(const uint64_t *a, int la, const uint64_t *b, int lb,
                           uint64_t *out, int *outLen, int square);
int  gjbin_cuda_batch_mul(const uint64_t *A, const int *la, const uint64_t *B, const int *lb,
                          int jobs, int lda, int ldb, int n, int square,
                          uint64_t *out, int ldo, int *outLens);
int  gjbin_cuda_last_error(void);
void gjbin_cuda_release(void);
extern int gjbin_cuda_g_enabled;
int  gjbin_cuda_set_enabled(int on);
int  gjbin_cuda_enabled(void);
}
#endif

#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
#include <immintrin.h>
#endif

namespace gjbin {

typedef uint64_t u64;
typedef uint32_t u32;
typedef unsigned __int128 u128;
typedef int64_t i64;
typedef __int128 i128;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
extern "C" {
u64 gjbin_add_n(u64 *r, const u64 *a, const u64 *b, size_t n);
u64 gjbin_sub_n(u64 *r, const u64 *a, const u64 *b, size_t n);
u64 gjbin_mul_1(u64 *r, const u64 *a, size_t n, u64 c);
}
#endif

#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
// AVX2 投机多点加法/减法：逐 4-limb 并行求 raw sum/diff 与 generate/borrow 位，
// 假设不存在 propagate 位（sum==~0 或 diff==0）；若 pacc 命中则返回 ~0ULL 交回标量。
// 因为无 propagate 时 carry-in 只取决于前一 limb 的 generate，故向量迭代之间无串行进位链。
alignas(32) static const u64 GJ_CV32[32][4] = {
    {0, 0, 0, 0},
    {1, 0, 0, 0},
    {0, 1, 0, 0},
    {1, 1, 0, 0},
    {0, 0, 1, 0},
    {1, 0, 1, 0},
    {0, 1, 1, 0},
    {1, 1, 1, 0},
    {0, 0, 0, 1},
    {1, 0, 0, 1},
    {0, 1, 0, 1},
    {1, 1, 0, 1},
    {0, 0, 1, 1},
    {1, 0, 1, 1},
    {0, 1, 1, 1},
    {1, 1, 1, 1},
    {0, 0, 0, 0},
    {1, 0, 0, 0},
    {0, 1, 0, 0},
    {1, 1, 0, 0},
    {0, 0, 1, 0},
    {1, 0, 1, 0},
    {0, 1, 1, 0},
    {1, 1, 1, 0},
    {0, 0, 0, 1},
    {1, 0, 0, 1},
    {0, 1, 0, 1},
    {1, 1, 0, 1},
    {0, 0, 1, 1},
    {1, 0, 1, 1},
    {0, 1, 1, 1},
    {1, 1, 1, 1},
};
static const size_t GJBIN_AVX2_MIN = 256;

__attribute__((target("avx2"), noinline, unused))
static u64 gjbin_add_n_avx2_core(u64 *r, const u64 *a, const u64 *b, size_t n) {
    const __m256i sign = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    const __m256i ones = _mm256_set1_epi64x(-1);
    __m256i pacc = _mm256_setzero_si256();
    size_t i = 0;
    u64 cin = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i sv = _mm256_add_epi64(va, vb);
        __m256i gv = _mm256_cmpgt_epi64(_mm256_xor_si256(va, sign), _mm256_xor_si256(sv, sign));
        pacc = _mm256_or_si256(pacc, _mm256_cmpeq_epi64(sv, ones));
        unsigned gm = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(gv));
        unsigned cm = (gm << 1) | (unsigned)cin;
        sv = _mm256_add_epi64(sv, _mm256_load_si256((const __m256i *)GJ_CV32[cm]));
        _mm256_storeu_si256((__m256i *)(r + i), sv);
        cin = gm >> 3;
    }
    if (_mm256_movemask_pd(_mm256_castsi256_pd(pacc)) != 0) return ~0ULL;
    for (; i < n; i++) {
        u128 t = (u128)a[i] + b[i] + cin;
        r[i] = (u64)t; cin = (u64)(t >> 64);
    }
    return cin;
}

__attribute__((target("avx2"), noinline, unused))
static u64 gjbin_sub_n_avx2_core(u64 *r, const u64 *a, const u64 *b, size_t n) {
    const __m256i sign = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    const __m256i zero = _mm256_setzero_si256();
    __m256i pacc = _mm256_setzero_si256();
    size_t i = 0;
    u64 bin = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i dv = _mm256_sub_epi64(va, vb);
        __m256i gv = _mm256_cmpgt_epi64(_mm256_xor_si256(vb, sign), _mm256_xor_si256(va, sign));
        pacc = _mm256_or_si256(pacc, _mm256_cmpeq_epi64(dv, zero));
        unsigned gm = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(gv));
        unsigned cm = (gm << 1) | (unsigned)bin;
        dv = _mm256_sub_epi64(dv, _mm256_load_si256((const __m256i *)GJ_CV32[cm]));
        _mm256_storeu_si256((__m256i *)(r + i), dv);
        bin = gm >> 3;
    }
    if (_mm256_movemask_pd(_mm256_castsi256_pd(pacc)) != 0) return ~0ULL;
    for (; i < n; i++) {
        u64 av = a[i], bv = b[i];
        u64 t = av - bv; u64 b1 = (av < bv);
        u64 t2 = t - bin; u64 b2 = (t < bin);
        r[i] = t2; bin = b1 | b2;
    }
    return bin;
}

static inline u64 gjbin_add_n_fast(u64 *r, const u64 *a, const u64 *b, size_t n) {
    if (n >= GJBIN_AVX2_MIN) {
        u64 c = gjbin_add_n_avx2_core(r, a, b, n);
        if (c != ~0ULL) return c;
    }
    return gjbin_add_n(r, a, b, n);
}
static inline u64 gjbin_sub_n_fast(u64 *r, const u64 *a, const u64 *b, size_t n) {
    if (n >= GJBIN_AVX2_MIN) {
        u64 c = gjbin_sub_n_avx2_core(r, a, b, n);
        if (c != ~0ULL) return c;
    }
    return gjbin_sub_n(r, a, b, n);
}
#endif

inline int clz64(u64 x) {
    if (!x) return 64;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#else
    int n = 0;
    while (!(x & (1ULL << 63))) { x <<= 1; n++; }
    return n;
#endif
}

// 128/64 无符号除法：hi < d（否则 divq 会 #DE）。返回商，rem 输出余数。
inline u64 div128by64(u64 hi, u64 lo, u64 d, u64 &rem) {
#if defined(__x86_64__) || defined(__amd64__)
    u64 q;
    __asm__("divq %%rcx" : "=a"(q), "=d"(rem) : "a"(lo), "d"(hi), "c"(d) : "cc");
    return q;
#else
    u128 cur = ((u128)hi << 64) | (u128)lo;
    rem = (u64)(cur % d);
    return (u64)(cur / d);
#endif
}
// 判断 q * b <= a（q<2^64, b<2^128, a<2^128），用 64 位分块乘避免 128 位溢出
inline bool mul64x128Le(u64 q, u128 b, u128 a) {
    u64 b0 = (u64)b, b1 = (u64)(b >> 64);
    u128 p0 = (u128)b0 * q;
    u128 p1 = (u128)b1 * q;
    u64 lo0 = (u64)p0, hi0 = (u64)(p0 >> 64);
    u64 lo1 = (u64)p1, hi1 = (u64)(p1 >> 64);
    u64 r1 = lo1 + hi0;
    u64 c = (r1 < lo1) ? 1ULL : 0ULL;
    u64 r2 = hi1 + c;
    u64 ah = (u64)(a >> 64), al = (u64)a;
    if (r2 != 0) return false;
    if (r1 != ah) return r1 < ah;
    return lo0 <= al;
}
// 128/128 除法，前件：a / b < 2^64。避开 __udivti3 软除法（Lehmer 窗口用）
inline u64 div128Fast(u128 a, u128 b) {
    u64 bh = (u64)(b >> 64);
    if (bh == 0) {
        u64 rem;
        return div128by64((u64)(a >> 64), (u64)a, (u64)b, rem);
    }
    u64 ah = (u64)(a >> 64), al = (u64)a, bl = (u64)b;
    static const long double TWO64 = 18446744073709551616.0L;
    long double num = (long double)ah * TWO64 + (long double)al;
    long double den = (long double)bh * TWO64 + (long double)bl;
    long double est = num / den;
    u64 q = (est >= 18446744073709551615.0L) ? ~0ULL : (u64)est;
    while (q && !mul64x128Le(q, b, a)) q--;
    u128 rem = a - (u128)q * b;
    while (rem >= b) { q++; rem -= b; }
    return q;
}
inline int ctz64(u64 x) {
    if (!x) return 64;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int n = 0;
    while (!(x & 1ULL)) { x >>= 1; n++; }
    return n;
#endif
}

// ------------------------------------------------------------
//  BigInt: 无符号绝对值 d (little-endian)
// ------------------------------------------------------------
class BigInt;
namespace gjdec { BigInt parseRecArr(const u64 *ch, int k); }

class BigInt {
public:
    GjVec d;
    bool neg;

    BigInt() : neg(false) {}
    BigInt(u64 v) : neg(false) { if (v) d.push_back(v); }
    BigInt(int v) : neg(false) {
        if (v < 0) { neg = true; u64 u = (u64)(-(i64)v); if (u) d.push_back(u); }
        else if (v) d.push_back((u64)v);
    }
    BigInt(long long v) : neg(false) {
        if (v < 0) { neg = true; u64 u = (u64)(-(v + 1)) + 1ULL; if (u) d.push_back(u); }
        else if (v) d.push_back((u64)v);
    }
    explicit BigInt(const std::string &s) : neg(false) {
        size_t i = 0;
        if (!s.empty() && (s[0] == '-' || s[0] == '+')) { neg = (s[0] == '-'); i = 1; }
        if (i >= s.size()) throw std::invalid_argument("GJBIN: empty number");
        if (i + 1 < s.size() && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
            i += 2;
            for (; i < s.size(); i++) {
                char c = s[i]; int v;
                if (c >= '0' && c <= '9') v = c - '0';
                else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
                else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
                else throw std::invalid_argument("GJBIN: bad hex");
                shlBitsInPlace(4);
                if (d.empty()) d.push_back((u64)v);
                else d[0] |= (u64)v;
            }
            norm();
            if (isZero()) neg = false;
            return;
        }
        for (size_t k = i; k < s.size(); k++) {
            char c = s[k];
            if (c < '0' || c > '9') throw std::invalid_argument("GJBIN: bad decimal");
        }
        {   // 每次 18 位: *10^18 + 块 (10^18 < 2^60, 单 limb)
            const u64 DECCH = 1000000000000000000ULL;
            size_t len = s.size() - i;
            size_t pos = i;
            if (len > 600) {
                // divide and conquer parse: split into 18-digit chunks and merge with pow18 cache
                size_t chunks = (len + 17) / 18;
                int k = 0; while (((size_t)1 << k) < chunks) k++;
                GjVec ch((size_t)1 << k, 0);
                size_t idx = 0;
                size_t p = s.size();
                while (p > i) {
                    size_t q2 = (p - i >= 18) ? p - 18 : i;
                    u64 v = 0;
                    for (size_t t = q2; t < p; t++) v = v * 10 + (u64)(s[t] - '0');
                    ch[idx++] = v;
                    p = q2;
                }
                BigInt tmp = gjdec::parseRecArr(ch.data(), k);
                d.swap(tmp.d);
                norm();
                if (isZero()) neg = false;
                return;
            }
            size_t first = len % 18; if (first == 0) first = 18;
            u64 c0 = 0;
            for (size_t k = 0; k < first; k++) c0 = c0 * 10 + (u64)(s[pos + k] - '0');
            pos += first;
            if (c0) d.push_back(c0);
            while (pos < s.size()) {
                u64 ch = 0;
                for (size_t k = 0; k < 18; k++) ch = ch * 10 + (u64)(s[pos + k] - '0');
                pos += 18;
                mulSmallInPlace(DECCH);
                addSmallInPlace(ch);
            }
        }
        norm();
        if (isZero()) neg = false;
    }

    void norm() {
        while (!d.empty() && d.back() == 0) d.pop_back();
        if (d.empty()) neg = false;
    }
    bool isZero() const { return d.empty(); }
    bool isOne() const { return !neg && d.size() == 1 && d[0] == 1; }
    bool isOdd() const { return !d.empty() && (d[0] & 1ULL); }
    bool isEven() const { return d.empty() || !(d[0] & 1ULL); }
    bool isNeg() const { return neg && !d.empty(); }
    size_t bitLength() const {
        if (d.empty()) return 0;
        return (d.size() - 1) * 64 + (size_t)(64 - clz64(d.back()));
    }
    u64 ctz() const {
        if (d.empty()) return 0;
        for (size_t i = 0; i < d.size(); i++) {
            if (d[i]) return i * 64 + (u64)ctz64(d[i]);
        }
        return (u64)d.size() * 64;
    }
    bool getBit(size_t i) const {
        size_t w = i >> 6;
        if (w >= d.size()) return false;
        return ((d[w] >> (i & 63)) & 1ULL) != 0;
    }

    void shlBitsInPlace(size_t s) {
        if (d.empty() || s == 0) return;
        size_t ws = s >> 6; int bs = (int)(s & 63);
        size_t oldn = d.size();
        GjVec nd(oldn + ws + (bs ? 1 : 0), 0);
        if (bs == 0) {
            for (size_t i = 0; i < oldn; i++) nd[i + ws] = d[i];
        } else {
            u64 carry = 0;
            for (size_t i = 0; i < oldn; i++) {
                u64 v = d[i];
                nd[i + ws] = (v << bs) | carry;
                carry = v >> (64 - bs);
            }
            nd[oldn + ws] = carry;
        }
        d.swap(nd);
        norm();
    }
    void shrBitsInPlace(size_t s) {
        if (d.empty() || s == 0) return;
        size_t ws = s >> 6; int bs = (int)(s & 63);
        if (ws >= d.size()) { d.clear(); neg = false; return; }
        size_t newn = d.size() - ws;
        if (bs == 0) {
            for (size_t i = 0; i < newn; i++) d[i] = d[i + ws];
        } else {
            for (size_t i = 0; i < newn; i++) {
                u64 lo = d[i + ws] >> bs;
                u64 hi = (i + ws + 1 < d.size()) ? (d[i + ws + 1] << (64 - bs)) : 0;
                d[i] = lo | hi;
            }
        }
        d.resize(newn);
        norm();
    }
    void shrOne() {
        u64 carry = 0;
        for (size_t i = d.size(); i-- > 0;) {
            u64 v = d[i];
            d[i] = (v >> 1) | (carry << 63);
            carry = v & 1ULL;
        }
        norm();
    }
    void mulSmallInPlace(u64 m) {
        if (d.empty() || m == 1) return;
        if (m == 0) { d.clear(); neg = false; return; }
        u64 carry = 0;
        for (size_t i = 0; i < d.size(); i++) {
            u128 cur = (u128)d[i] * m + carry;
            d[i] = (u64)cur; carry = (u64)(cur >> 64);
        }
        if (carry) d.push_back(carry);
    }
    void addSmallInPlace(u64 m) {
        if (m == 0) return;
        u128 cur = (u128)m + (d.empty() ? 0 : d[0]);
        if (d.empty()) d.push_back((u64)cur);
        else d[0] = (u64)cur;
        u64 carry = (u64)(cur >> 64);
        size_t i = 1;
        while (carry && i < d.size()) {
            cur = (u128)d[i] + carry;
            d[i] = (u64)cur; carry = (u64)(cur >> 64); i++;
        }
        if (carry) d.push_back(carry);
    }
    // 仅用于非负绝对值: *this += b
    void addAbsInPlace(const BigInt &b) {
        size_t n = d.size() < b.d.size() ? b.d.size() : d.size();
        if (d.size() < n) d.resize(n, 0);
        u64 carry = 0;
        for (size_t i = 0; i < n; i++) {
            u64 av = d[i];
            u64 bv = i < b.d.size() ? b.d[i] : 0;
            u128 cur = (u128)av + bv + carry;
            d[i] = (u64)cur; carry = (u64)(cur >> 64);
        }
        if (carry) d.push_back(carry);
        neg = false;
    }
    // 仅用于非负绝对值且 *this >= b: *this -= b
    void subAbsInPlace(const BigInt &b) {
        u64 borrow = 0;
        for (size_t i = 0; i < d.size(); i++) {
            u64 av = d[i];
            u64 bv = i < b.d.size() ? b.d[i] : 0;
            u64 t = av - bv;
            u64 b1 = (av < bv);
            u64 t2 = t - borrow;
            u64 b2 = (t < borrow);
            d[i] = t2;
            borrow = b1 | b2;
        }
        norm();
    }

    std::string toHex() const {
        if (d.empty()) return "0";
        std::string out; out.reserve(d.size() * 16 + 1);
        if (neg) out.push_back('-');
        char buf[20];
        u64 top = d.back();
        int n = 0;
        while (top) { int v = (int)(top & 15); buf[n++] = (char)(v < 10 ? '0' + v : 'a' + v - 10); top >>= 4; }
        while (n) out.push_back(buf[--n]);
        for (size_t k = d.size() - 1; k-- > 0;) {
            u64 v = d[k];
            for (int j = 15; j >= 0; j--) {
                int x = (int)((v >> (j * 4)) & 15);
                out.push_back((char)(x < 10 ? '0' + x : 'a' + x - 10));
            }
        }
        return out;
    }
    std::string toDec() const;      // 实现见 divmod 之后 (分治进制转换)
    std::string str() const { return toDec(); }
    friend std::ostream &operator<<(std::ostream &os, const BigInt &x) { return os << x.toDec(); }
    friend bool operator==(const BigInt &a, const BigInt &b) { return a.neg == b.neg && a.d == b.d; }
    friend bool operator!=(const BigInt &a, const BigInt &b) { return !(a == b); }
};

// ------------------------------------------------------------
//  基础绝对值运算
// ------------------------------------------------------------
inline int cmpAbs(const BigInt &a, const BigInt &b) {
    if (a.d.size() != b.d.size()) return a.d.size() < b.d.size() ? -1 : 1;
    for (size_t i = a.d.size(); i-- > 0;) {
        if (a.d[i] != b.d[i]) return a.d[i] < b.d[i] ? -1 : 1;
    }
    return 0;
}
inline int cmp(const BigInt &a, const BigInt &b) {
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    int c = cmpAbs(a, b);
    return a.neg ? -c : c;
}
inline BigInt absVal(const BigInt &a) { BigInt r = a; r.neg = false; return r; }
inline BigInt negate(const BigInt &a) { BigInt r = a; if (!r.isZero()) r.neg = !r.neg; return r; }

#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
extern "C" u64 gjbin_add_n(u64 *r, const u64 *a, const u64 *b, size_t n);
extern "C" u64 gjbin_sub_n(u64 *r, const u64 *a, const u64 *b, size_t n);
#endif

__attribute__((always_inline)) inline BigInt addAbs(const BigInt &a, const BigInt &b) {
    BigInt r;
    size_t na = a.d.size(), nb = b.d.size();
    if (na == nb) {
        if (na == 0) return r;
        r.d.resize(na);
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
        u64 carry = gjbin_add_n_fast(r.d.data(), a.d.data(), b.d.data(), na);
#else
        u64 carry = 0;
        for (size_t i = 0; i < na; i++) {
            u128 cur = (u128)a.d[i] + b.d[i] + carry;
            r.d[i] = (u64)cur; carry = (u64)(cur >> 64);
        }
#endif
        if (carry) r.d.push_back(1);
        return r;   // 规范输入同长相加，最高 limb 非零（或进位 push 1），必规范
    }
    size_t n = na < nb ? na : nb, m = na < nb ? nb : na;
    r.d.resize(m);
    u64 carry = 0;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (n) carry = gjbin_add_n_fast(r.d.data(), a.d.data(), b.d.data(), n);
    else carry = 0;
    const GjVec &lg = (na >= nb) ? a.d : b.d;
    for (size_t i = n; i < m; i++) r.d[i] = lg[i];
#else
    for (size_t i = 0; i < n; i++) {
        u128 cur = (u128)a.d[i] + b.d[i] + carry;
        r.d[i] = (u64)cur; carry = (u64)(cur >> 64);
    }
    const GjVec &lg = (na >= nb) ? a.d : b.d;
    for (size_t i = n; i < m; i++) r.d[i] = lg[i];
#endif
    while (carry && n < m) {
        u64 v = r.d[n] + carry;
        carry = (v < carry) ? 1 : 0;
        r.d[n] = v; n++;
    }
    if (carry) r.d.push_back(1);
    // 加法：归一化输入之和必归一化（最高 limb 非零），无需 norm 检查
    return r;
}
// require |a| >= |b|
__attribute__((always_inline)) inline BigInt subAbs(const BigInt &a, const BigInt &b) {
    BigInt r;
    size_t na = a.d.size(), nb = b.d.size();
    if (na == nb) {
        if (na == 0) return r;
        r.d.resize(na);
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
        gjbin_sub_n_fast(r.d.data(), a.d.data(), b.d.data(), na);
#else
        u64 borrow = 0;
        for (size_t i = 0; i < na; i++) {
            u64 av = a.d[i], bv = b.d[i];
            u64 t = av - bv; u64 b1 = (av < bv);
            u64 t2 = t - borrow; u64 b2 = (t < borrow);
            r.d[i] = t2; borrow = b1 | b2;
        }
#endif
        if (r.d.back() == 0) r.norm();
        return r;
    }
    r.d.resize(na);
    size_t n = na < nb ? na : nb;
    u64 borrow = 0;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (n) borrow = gjbin_sub_n_fast(r.d.data(), a.d.data(), b.d.data(), n);
    else borrow = 0;
    for (size_t i = n; i < na; i++) r.d[i] = a.d[i];
#else
    for (size_t i = 0; i < n; i++) {
        u64 av = a.d[i], bv = b.d[i];
        u64 t = av - bv; u64 b1 = (av < bv);
        u64 t2 = t - borrow; u64 b2 = (t < borrow);
        r.d[i] = t2; borrow = b1 | b2;
    }
    for (size_t i = n; i < na; i++) r.d[i] = a.d[i];
#endif
    while (borrow && n < na) {
        u64 v = r.d[n];
        r.d[n] = v - 1;
        borrow = (v == 0) ? 1 : 0;
        n++;
    }
    r.norm();
    return r;
}
inline BigInt add(const BigInt &a, const BigInt &b) {
    if (a.neg == b.neg) {
        BigInt r = addAbs(a, b);
        r.neg = a.neg;   // 同号且二者皆规范（零必非负）；零+零 neg=false
        return r;
    }
    int c = cmpAbs(a, b);
    if (c == 0) return BigInt();
    if (c > 0) { BigInt r = subAbs(a, b); r.neg = a.neg; return r; }
    BigInt r = subAbs(b, a); r.neg = b.neg; return r;
}
inline BigInt sub(const BigInt &a, const BigInt &b) {
    if (a.neg != b.neg) {
        BigInt r = addAbs(a, b);
        r.neg = a.neg;
        return r;
    }
    int c = cmpAbs(a, b);
    if (c == 0) return BigInt();
    if (c > 0) { BigInt r = subAbs(a, b); r.neg = a.neg; return r; }
    BigInt r = subAbs(b, a); r.neg = !a.neg; return r;
}
inline BigInt addSmall(const BigInt &a, u64 v) {
    if (a.neg) {
        BigInt b(v);
        BigInt r = add(a, b); return r;
    }
    BigInt r = a; r.addSmallInPlace(v); return r;
}
inline BigInt mulSmall(const BigInt &a, u64 m) {
    BigInt r = a; r.mulSmallInPlace(m); return r;
}
inline BigInt shlBits(const BigInt &a, size_t s) {
    if (a.isZero() || s == 0) return a;
    BigInt r = a; r.shlBitsInPlace(s); return r;
}
inline BigInt shrBits(const BigInt &a, size_t s) {
    if (a.isZero() || s == 0) return a;
    BigInt r = a; r.shrBitsInPlace(s); return r;
}

// ------------------------------------------------------------
//  乘法: <=32 limb 用 schoolbook(mulRaw)；>32 limb 用 Karatsuba(gjmul)；
//  规模大到代价模型(gjntt::nttWins)判定 NTT 更省的，走三素数 NTT(gjntt)
// ------------------------------------------------------------
// ------------------------------------------------------------
//  手写 x86-64 汇编内核 (Win64 ABI, mulx + adcx + adox)
//  需要 BMI2 + ADX (支持 BMI2 + ADX 的 x86-64 CPU 均有)
// ------------------------------------------------------------
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
extern "C" u64 gjbin_addmul1u(u64 *r, const u64 *a, size_t n, u64 b);
extern "C" u64 gjbin_submul1u(u64 *un, const u64 *v, size_t n, u64 q);
extern "C" u64 gjbin_submul_ret(u64 *un, const u64 *v, size_t n, u64 q);
extern "C" void gjbin_mul_basecase(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);

__asm__(
".text\n"
".intel_syntax noprefix\n"
// u64 gjbin_addmul1u(u64 *r, const u64 *a, size_t n, u64 b)
// Win64: rcx=r, rdx=a, r8=n, r9=b -> rax=carry ; r[0..n) += a[0..n)*b
// rbx=r, r10=a, rcx=剩余计数, rdx=b, r9=hi_prev, rax=lo, r11=hi_new
// 关键: 每 limb 的 hi 靠 adox 加进下一 limb 的 lo, 进位拆成 CF(adcx)+OF(adox) 两位
//       沿两个 flag 链传递; 循环控制只用 lea / jrcxz 以免破坏 CF/OF
".weak gjbin_addmul1u\n"
"gjbin_addmul1u:\n"
"push rbx\n"
"mov rbx, rcx\n"
"mov rcx, r8\n"
"mov r10, rdx\n"
"mov rdx, r9\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"test r8, r8\n"
"jz .Ladd1_done\n"
"test r8, 1\n"
"jz .Ladd1_loop2\n"
"mulx r11, rax, qword ptr [r10]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx]\n"
"mov qword ptr [rbx], rax\n"
"mov r9, r11\n"
"lea rbx, [rbx+8]\n"
"lea r10, [r10+8]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Ladd1_done\n"
".Ladd1_loop2:\n"
"mulx r11, rax, qword ptr [r10]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx]\n"
"mov qword ptr [rbx], rax\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+8]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+8]\n"
"mov qword ptr [rbx+8], rax\n"
"mov r9, r11\n"
"lea rbx, [rbx+16]\n"
"lea r10, [r10+16]\n"
"lea rcx, [rcx-2]\n"
"jrcxz .Ladd1_done\n"
"jmp .Ladd1_loop2\n"
".Ladd1_done:\n"
"mov rax, r9\n"
"setc r11b\n"
"seto r10b\n"
"movzx r11d, r11b\n"
"movzx r10d, r10b\n"
"add rax, r11\n"
"add rax, r10\n"
"pop rbx\n"
"ret\n"
".att_syntax prefix\n");

__asm__(
".text\n"
".intel_syntax noprefix\n"
// void gjbin_mul_basecase(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb)
// Win64: rcx=r, rdx=a, r8=na, r9=b, [rsp+40]=nb
// 第0行直接乘写 r[0..nb]; 余下 r[nb+1..] 清零; 后续行按8-limb 展开累加
".weak gjbin_mul_basecase\n"
"gjbin_mul_basecase:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push rsi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r14, r8\n"
"mov r15, r9\n"
"mov rbp, qword ptr [rsp+104]\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"mov rdi, r12\n"
"mov rcx, rbp\n"
"mov rbx, rbp\n"
"and rbx, 7\n"
"shr rcx, 3\n"
"xor r9d, r9d\n"
"test rcx, rcx\n"
"jz .Lmb1_initrem\n"
".Lmb1_loop8:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"add rax, r9\n"
"mov qword ptr [rdi+0], rax\n"
"adc r11, 0\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+8]\n"
"add rax, r9\n"
"mov qword ptr [rdi+8], rax\n"
"adc r11, 0\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"add rax, r9\n"
"mov qword ptr [rdi+16], rax\n"
"adc r11, 0\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+24]\n"
"add rax, r9\n"
"mov qword ptr [rdi+24], rax\n"
"adc r11, 0\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"add rax, r9\n"
"mov qword ptr [rdi+32], rax\n"
"adc r11, 0\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+40]\n"
"add rax, r9\n"
"mov qword ptr [rdi+40], rax\n"
"adc r11, 0\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"add rax, r9\n"
"mov qword ptr [rdi+48], rax\n"
"adc r11, 0\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+56]\n"
"add rax, r9\n"
"mov qword ptr [rdi+56], rax\n"
"adc r11, 0\n"
"mov r9, r11\n"
"lea rdi, [rdi+64]\n"
"lea r10, [r10+64]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lmb1_after8\n"
"jmp .Lmb1_loop8\n"
".Lmb1_after8:\n"
"mov rcx, rbx\n"
"jrcxz .Lmb1_carry\n"
"jmp .Lmb1_rem\n"
".Lmb1_initrem:\n"
"mov rcx, rbx\n"
"jrcxz .Lmb1_carry\n"
".Lmb1_rem:\n"
"mulx r11, rax, qword ptr [r10]\n"
"add rax, r9\n"
"mov qword ptr [rdi], rax\n"
"adc r11, 0\n"
"mov r9, r11\n"
"lea rdi, [rdi+8]\n"
"lea r10, [r10+8]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lmb1_carry\n"
"jmp .Lmb1_rem\n"
".Lmb1_carry:\n"
"mov qword ptr [rdi], r9\n"
"lea rdi, [rdi+8]\n"
"lea rcx, [r14-1]\n"
"xor eax, eax\n"
"rep stosq\n"
"mov esi, 1\n"
".Lmb_outer:\n"
"cmp rsi, r14\n"
"jae .Lmb_done\n"
"lea rdi, [r12 + rsi*8]\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13 + rsi*8]\n"
"mov rcx, rbp\n"
"mov rbx, rbp\n"
"and rbx, 7\n"
"shr rcx, 3\n"
"test rcx, rcx\n"
"jz .Lmb_initrem\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
".Lmb_loop8:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+8]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+24]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+40]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+56]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mov r9, r11\n"
"lea rdi, [rdi+64]\n"
"lea r10, [r10+64]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lmb_after_loop8\n"
"jmp .Lmb_loop8\n"
".Lmb_after_loop8:\n"
"mov rcx, rbx\n"
"jrcxz .Lmb_carry\n"
"jmp .Lmb_rem\n"
".Lmb_initrem:\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mov rcx, rbx\n"
"jrcxz .Lmb_carry\n"
".Lmb_rem:\n"
"mulx r11, rax, qword ptr [r10]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi]\n"
"mov qword ptr [rdi], rax\n"
"mov r9, r11\n"
"lea rdi, [rdi+8]\n"
"lea r10, [r10+8]\n"
"loop .Lmb_rem\n"
".Lmb_carry:\n"
"mov rax, r9\n"
"setc r11b\n"
"seto r10b\n"
"movzx r11d, r11b\n"
"movzx r10d, r10b\n"
"add rax, r11\n"
"add rax, r10\n"
"lea r10, [rsi + rbp]\n"
"add qword ptr [r12 + r10*8], rax\n"
"jnc .Lmb_next\n"
".Lmb_prop:\n"
"add r10, 1\n"
"add qword ptr [r12 + r10*8], 1\n"
"jc .Lmb_prop\n"
".Lmb_next:\n"
"inc rsi\n"
"jmp .Lmb_outer\n"
".Lmb_done:\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rsi\n"
"pop rdi\n"
"pop rbp\n"
"pop rbx\n"
"ret\n"
" .att_syntax prefix\n");
// 加法链内核: r[0..n) = a[0..n) + b[0..n) + cin，返回进位 (0/1)
// Win64: rcx=r, rdx=a, r8=b, r9=n, [rsp+40]=cin
extern "C" u64 gjbin_add_nc(u64 *r, const u64 *a, const u64 *b, size_t n, u64 cin);
extern "C" u64 gjbin_add_n(u64 *r, const u64 *a, const u64 *b, size_t n);
// 减法链内核: r[0..n) = a[0..n) - b[0..n) - bin，返回借位 (0/1)
extern "C" u64 gjbin_sub_nc(u64 *r, const u64 *a, const u64 *b, size_t n, u64 bin);
extern "C" u64 gjbin_sub_n(u64 *r, const u64 *a, const u64 *b, size_t n);

__asm__(
".text\n"
".intel_syntax noprefix\n"
// 四个函数各自独立展开（8 limb/组，不互相 call；lea/dec/jnz 不破坏 CF）
".weak gjbin_add_nc\n""gjbin_add_nc:\n""mov r10, qword ptr [rsp+40]\n""mov r11, r9\n""and r11d, 7\n""shr r9, 3\n""test r11, r11\n""jz .Lgjbin_add_nc_norem\n""test r9, r9\n""jz .Lgjbin_add_nc_remonly\n""bt r10, 0\n"".Lgjbin_add_nc_rem:\n""mov rax, qword ptr [rdx]\n""adc rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_add_nc_rem\n""jmp .Lgjbin_add_nc_grp\n"".Lgjbin_add_nc_remonly:\n""bt r10, 0\n"".Lgjbin_add_nc_rem2:\n""mov rax, qword ptr [rdx]\n""adc rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_add_nc_rem2\n""jmp .Lgjbin_add_nc_done\n"".Lgjbin_add_nc_norem:\n""test r9, r9\n""jz .Lgjbin_add_nc_zero\n""bt r10, 0\n"".Lgjbin_add_nc_grp:\n""mov rax, qword ptr [rdx+0]\n""adc rax, qword ptr [r8+0]\n""mov qword ptr [rcx+0], rax\n""mov rax, qword ptr [rdx+8]\n""adc rax, qword ptr [r8+8]\n""mov qword ptr [rcx+8], rax\n""mov rax, qword ptr [rdx+16]\n""adc rax, qword ptr [r8+16]\n""mov qword ptr [rcx+16], rax\n""mov rax, qword ptr [rdx+24]\n""adc rax, qword ptr [r8+24]\n""mov qword ptr [rcx+24], rax\n""mov rax, qword ptr [rdx+32]\n""adc rax, qword ptr [r8+32]\n""mov qword ptr [rcx+32], rax\n""mov rax, qword ptr [rdx+40]\n""adc rax, qword ptr [r8+40]\n""mov qword ptr [rcx+40], rax\n""mov rax, qword ptr [rdx+48]\n""adc rax, qword ptr [r8+48]\n""mov qword ptr [rcx+48], rax\n""mov rax, qword ptr [rdx+56]\n""adc rax, qword ptr [r8+56]\n""mov qword ptr [rcx+56], rax\n""lea rdx, [rdx+64]\n""lea r8, [r8+64]\n""lea rcx, [rcx+64]\n""dec r9\n""jnz .Lgjbin_add_nc_grp\n""jmp .Lgjbin_add_nc_done\n"".Lgjbin_add_nc_zero:\n""bt r10, 0\n"".Lgjbin_add_nc_done:\n""setc al\n""movzx eax, al\n""ret\n"".weak gjbin_add_n\n""gjbin_add_n:\n""xor r10d, r10d\n""mov r11, r9\n""and r11d, 7\n""shr r9, 3\n""test r11, r11\n""jz .Lgjbin_add_n_norem\n""test r9, r9\n""jz .Lgjbin_add_n_remonly\n""bt r10, 0\n"".Lgjbin_add_n_rem:\n""mov rax, qword ptr [rdx]\n""adc rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_add_n_rem\n""jmp .Lgjbin_add_n_grp\n"".Lgjbin_add_n_remonly:\n""bt r10, 0\n"".Lgjbin_add_n_rem2:\n""mov rax, qword ptr [rdx]\n""adc rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_add_n_rem2\n""jmp .Lgjbin_add_n_done\n"".Lgjbin_add_n_norem:\n""test r9, r9\n""jz .Lgjbin_add_n_zero\n""bt r10, 0\n"".Lgjbin_add_n_grp:\n""mov rax, qword ptr [rdx+0]\n""adc rax, qword ptr [r8+0]\n""mov qword ptr [rcx+0], rax\n""mov rax, qword ptr [rdx+8]\n""adc rax, qword ptr [r8+8]\n""mov qword ptr [rcx+8], rax\n""mov rax, qword ptr [rdx+16]\n""adc rax, qword ptr [r8+16]\n""mov qword ptr [rcx+16], rax\n""mov rax, qword ptr [rdx+24]\n""adc rax, qword ptr [r8+24]\n""mov qword ptr [rcx+24], rax\n""mov rax, qword ptr [rdx+32]\n""adc rax, qword ptr [r8+32]\n""mov qword ptr [rcx+32], rax\n""mov rax, qword ptr [rdx+40]\n""adc rax, qword ptr [r8+40]\n""mov qword ptr [rcx+40], rax\n""mov rax, qword ptr [rdx+48]\n""adc rax, qword ptr [r8+48]\n""mov qword ptr [rcx+48], rax\n""mov rax, qword ptr [rdx+56]\n""adc rax, qword ptr [r8+56]\n""mov qword ptr [rcx+56], rax\n""lea rdx, [rdx+64]\n""lea r8, [r8+64]\n""lea rcx, [rcx+64]\n""dec r9\n""jnz .Lgjbin_add_n_grp\n""jmp .Lgjbin_add_n_done\n"".Lgjbin_add_n_zero:\n""bt r10, 0\n"".Lgjbin_add_n_done:\n""setc al\n""movzx eax, al\n""ret\n"".weak gjbin_sub_nc\n""gjbin_sub_nc:\n""mov r10, qword ptr [rsp+40]\n""mov r11, r9\n""and r11d, 7\n""shr r9, 3\n""test r11, r11\n""jz .Lgjbin_sub_nc_norem\n""test r9, r9\n""jz .Lgjbin_sub_nc_remonly\n""bt r10, 0\n"".Lgjbin_sub_nc_rem:\n""mov rax, qword ptr [rdx]\n""sbb rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_sub_nc_rem\n""jmp .Lgjbin_sub_nc_grp\n"".Lgjbin_sub_nc_remonly:\n""bt r10, 0\n"".Lgjbin_sub_nc_rem2:\n""mov rax, qword ptr [rdx]\n""sbb rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_sub_nc_rem2\n""jmp .Lgjbin_sub_nc_done\n"".Lgjbin_sub_nc_norem:\n""test r9, r9\n""jz .Lgjbin_sub_nc_zero\n""bt r10, 0\n"".Lgjbin_sub_nc_grp:\n""mov rax, qword ptr [rdx+0]\n""sbb rax, qword ptr [r8+0]\n""mov qword ptr [rcx+0], rax\n""mov rax, qword ptr [rdx+8]\n""sbb rax, qword ptr [r8+8]\n""mov qword ptr [rcx+8], rax\n""mov rax, qword ptr [rdx+16]\n""sbb rax, qword ptr [r8+16]\n""mov qword ptr [rcx+16], rax\n""mov rax, qword ptr [rdx+24]\n""sbb rax, qword ptr [r8+24]\n""mov qword ptr [rcx+24], rax\n""mov rax, qword ptr [rdx+32]\n""sbb rax, qword ptr [r8+32]\n""mov qword ptr [rcx+32], rax\n""mov rax, qword ptr [rdx+40]\n""sbb rax, qword ptr [r8+40]\n""mov qword ptr [rcx+40], rax\n""mov rax, qword ptr [rdx+48]\n""sbb rax, qword ptr [r8+48]\n""mov qword ptr [rcx+48], rax\n""mov rax, qword ptr [rdx+56]\n""sbb rax, qword ptr [r8+56]\n""mov qword ptr [rcx+56], rax\n""lea rdx, [rdx+64]\n""lea r8, [r8+64]\n""lea rcx, [rcx+64]\n""dec r9\n""jnz .Lgjbin_sub_nc_grp\n""jmp .Lgjbin_sub_nc_done\n"".Lgjbin_sub_nc_zero:\n""bt r10, 0\n"".Lgjbin_sub_nc_done:\n""setc al\n""movzx eax, al\n""ret\n"".weak gjbin_sub_n\n""gjbin_sub_n:\n""xor r10d, r10d\n""mov r11, r9\n""and r11d, 7\n""shr r9, 3\n""test r11, r11\n""jz .Lgjbin_sub_n_norem\n""test r9, r9\n""jz .Lgjbin_sub_n_remonly\n""bt r10, 0\n"".Lgjbin_sub_n_rem:\n""mov rax, qword ptr [rdx]\n""sbb rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_sub_n_rem\n""jmp .Lgjbin_sub_n_grp\n"".Lgjbin_sub_n_remonly:\n""bt r10, 0\n"".Lgjbin_sub_n_rem2:\n""mov rax, qword ptr [rdx]\n""sbb rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_sub_n_rem2\n""jmp .Lgjbin_sub_n_done\n"".Lgjbin_sub_n_norem:\n""test r9, r9\n""jz .Lgjbin_sub_n_zero\n""bt r10, 0\n"".Lgjbin_sub_n_grp:\n""mov rax, qword ptr [rdx+0]\n""sbb rax, qword ptr [r8+0]\n""mov qword ptr [rcx+0], rax\n""mov rax, qword ptr [rdx+8]\n""sbb rax, qword ptr [r8+8]\n""mov qword ptr [rcx+8], rax\n""mov rax, qword ptr [rdx+16]\n""sbb rax, qword ptr [r8+16]\n""mov qword ptr [rcx+16], rax\n""mov rax, qword ptr [rdx+24]\n""sbb rax, qword ptr [r8+24]\n""mov qword ptr [rcx+24], rax\n""mov rax, qword ptr [rdx+32]\n""sbb rax, qword ptr [r8+32]\n""mov qword ptr [rcx+32], rax\n""mov rax, qword ptr [rdx+40]\n""sbb rax, qword ptr [r8+40]\n""mov qword ptr [rcx+40], rax\n""mov rax, qword ptr [rdx+48]\n""sbb rax, qword ptr [r8+48]\n""mov qword ptr [rcx+48], rax\n""mov rax, qword ptr [rdx+56]\n""sbb rax, qword ptr [r8+56]\n""mov qword ptr [rcx+56], rax\n""lea rdx, [rdx+64]\n""lea r8, [r8+64]\n""lea rcx, [rcx+64]\n""dec r9\n""jnz .Lgjbin_sub_n_grp\n""jmp .Lgjbin_sub_n_done\n"".Lgjbin_sub_n_zero:\n""bt r10, 0\n"".Lgjbin_sub_n_done:\n""setc al\n""movzx eax, al\n""ret\n"".att_syntax prefix\n");
__asm__(
".text\n"
".intel_syntax noprefix\n"
".weak gjbin_mul_1\n"
"gjbin_mul_1:\n"
"push rbx\n"
"mov r10, rdx\n"
"mov rdx, r9\n"
"xor r9d, r9d\n"
"mov rbx, r8\n"
"and ebx, 3\n"
"shr r8, 2\n"
"test r8, r8\n"
"jz .Lmul1_remchk\n"
".Lmul1_grp:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"add rax, r9\n"
"adc r11, 0\n"
"mov qword ptr [rcx+0], rax\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+8]\n"
"add rax, r9\n"
"adc r11, 0\n"
"mov qword ptr [rcx+8], rax\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"add rax, r9\n"
"adc r11, 0\n"
"mov qword ptr [rcx+16], rax\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+24]\n"
"add rax, r9\n"
"adc r11, 0\n"
"mov qword ptr [rcx+24], rax\n"
"mov r9, r11\n"
"lea r10, [r10+32]\n"
"lea rcx, [rcx+32]\n"
"dec r8\n"
"jnz .Lmul1_grp\n"
".Lmul1_remchk:\n"
"test rbx, rbx\n"
"jz .Lmul1_done\n"
".Lmul1_rem:\n"
"mulx r11, rax, qword ptr [r10]\n"
"add rax, r9\n"
"adc r11, 0\n"
"mov qword ptr [rcx], rax\n"
"mov r9, r11\n"
"lea r10, [r10+8]\n"
"lea rcx, [rcx+8]\n"
"dec rbx\n"
"jnz .Lmul1_rem\n"
".Lmul1_done:\n"
"mov rax, r9\n"
"pop rbx\n"
"ret\n"
".att_syntax prefix\n");

#endif

__asm__(
".text\n"
".intel_syntax noprefix\n"
// u64 gjbin_submul1u(u64 *un, const u64 *v, size_t n, u64 q)
// Win64: rcx=un, rdx=v, r8=n, r9=q; un[0..n+1) -= q*v[0..n); 返回最终借位
".weak gjbin_submul1u\n""gjbin_submul1u:\n"
"push rbx\n""push rsi\n""push rdi\n"
"mov rdi, rcx\n""mov r10, rdx\n""mov rdx, r9\n""mov rcx, r8\n"
"xor r9d, r9d\n""xor esi, esi\n""xor ebx, ebx\n"
"stc\n"
"jrcxz .Lsm1f_end\n"
".Lsm1f_loop:\n"
"mulx r11, rax, qword ptr [r10]\n"
"adox rax, r9\n"
"mov rbx, qword ptr [rdi]\n"
"not rax\n"
"adcx rbx, rax\n"
"mov qword ptr [rdi], rbx\n"
"mov r9, r11\n"
"lea r10, [r10+8]\n""lea rdi, [rdi+8]\n""lea rcx, [rcx-1]\n"
"jrcxz .Lsm1f_end\n""jmp .Lsm1f_loop\n"
".Lsm1f_end:\n"
"adox r9, rsi\n"
"mov rbx, qword ptr [rdi]\n"
"not r9\n"
"adcx rbx, r9\n"
"mov qword ptr [rdi], rbx\n"
"setnc al\n""movzx eax, al\n"
"pop rdi\n""pop rsi\n""pop rbx\n""ret\n"
".att_syntax prefix\n");

__asm__(
".text\n"
".intel_syntax noprefix\n"
// u64 gjbin_submul_ret(u64 *un, const u64 *v, size_t n, u64 q)
// un[0..n) -= q*v[0..n); 返回应再从 un[n] 减去的借位/高积 (不改 un[n])
".weak gjbin_submul_ret\n"
"gjbin_submul_ret:\n"
"push rbx\n"
"push rdi\n"
"mov rdi, rcx\n"
"mov r10, rdx\n"
"mov rdx, r9\n"
"mov rcx, r8\n"
"mov rbx, rcx\n"
"and rbx, 7\n"
"shr rcx, 3\n"
"test rcx, rcx\n"
"jz .Lsm1r_initrem\n"
"xor r9d, r9d\n"
"xor r8d, r8d\n"
"stc\n"
".Lsm1r_loop8:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+0]\n"
"not rax\n"
"adcx r9, rax\n"
"mov qword ptr [rdi+0], r9\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+8]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+8]\n"
"not rax\n"
"adcx r9, rax\n"
"mov qword ptr [rdi+8], r9\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+16]\n"
"not rax\n"
"adcx r9, rax\n"
"mov qword ptr [rdi+16], r9\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+24]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+24]\n"
"not rax\n"
"adcx r9, rax\n"
"mov qword ptr [rdi+24], r9\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+32]\n"
"not rax\n"
"adcx r9, rax\n"
"mov qword ptr [rdi+32], r9\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+40]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+40]\n"
"not rax\n"
"adcx r9, rax\n"
"mov qword ptr [rdi+40], r9\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+48]\n"
"not rax\n"
"adcx r9, rax\n"
"mov qword ptr [rdi+48], r9\n"
"mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+56]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+56]\n"
"not rax\n"
"adcx r9, rax\n"
"mov qword ptr [rdi+56], r9\n"
"mov r9, r11\n"
"lea r10, [r10+64]\n"
"lea rdi, [rdi+64]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lsm1r_after8\n"
"jmp .Lsm1r_loop8\n"
".Lsm1r_after8:\n"
"mov rcx, rbx\n"
"jrcxz .Lsm1r_end\n"
"jmp .Lsm1r_rem\n"
".Lsm1r_initrem:\n"
"xor r9d, r9d\n"
"xor r8d, r8d\n"
"stc\n"
"mov rcx, rbx\n"
"jrcxz .Lsm1r_end\n"
".Lsm1r_rem:\n"
"mulx r11, rax, qword ptr [r10]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi]\n"
"not rax\n"
"adcx r9, rax\n"
"mov qword ptr [rdi], r9\n"
"mov r9, r11\n"
"lea r10, [r10+8]\n"
"lea rdi, [rdi+8]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lsm1r_end\n"
"jmp .Lsm1r_rem\n"
".Lsm1r_end:\n"
"adox r9, r8\n"
"setnc al\n"
"movzx eax, al\n"
"add r9, rax\n"
"mov rax, r9\n"
"pop rdi\n"
"pop rbx\n"
"ret\n"
" .att_syntax prefix\n");
inline void mulRaw(const u64 *a, size_t na, const u64 *b, size_t nb, u64 *r) {
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    // 手写汇编 mulx/adcx/adox 版 (na==nb 时内部走 gjbin_addmul1u 逐行进位)
    gjbin_mul_basecase(r, a, na, b, nb);
#else
    std::memset(r, 0, (na + nb) * sizeof(u64));
    for (size_t i = 0; i < na; i++) {
        u64 ai = a[i];
        u64 carry = 0;
        size_t j = 0;
        for (; j < nb; j++) {
            u128 cur = (u128)ai * b[j] + r[i + j] + carry;
            r[i + j] = (u64)cur; carry = (u64)(cur >> 64);
        }
        size_t k = i + j;
        while (carry) {
            u128 cur = (u128)r[k] + carry;
            r[k] = (u64)cur; carry = (u64)(cur >> 64); k++;
        }
    }
#endif
}

// 平方: r[0..2n) = a[0..n)^2   (n>=1)
// 对称性: 只算上三角 offdiag = sum_{i<j} a_i*a_j*B^(i+j) (每行一次汇编 addmul1u, 共 n(n-1)/2 limb 乘),
//         再整体乘 2, 最后加对角 a_i^2
inline void sqrRaw(const u64 *a, size_t n, u64 *r) {
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    std::memset(r, 0, 2 * n * sizeof(u64));
    for (size_t i = 0; i + 1 < n; i++) {
        u64 c = gjbin_addmul1u(r + 2 * i + 1, a + i + 1, n - i - 1, a[i]);
        size_t k = n + i;
        u128 cur = (u128)r[k] + c; r[k] = (u64)cur; c = (u64)(cur >> 64);
        while (c) {
            k++;
            cur = (u128)r[k] + c; r[k] = (u64)cur; c = (u64)(cur >> 64);
        }
    }
    u64 sh = 0;
    for (size_t k = 0; k < 2 * n; k++) {
        u64 v = r[k];
        r[k] = (v << 1) | sh;
        sh = v >> 63;
    }
    for (size_t i = 0; i < n; i++) {
        u128 sq = (u128)a[i] * a[i];
        u64 lo = (u64)sq, hi = (u64)(sq >> 64);
        size_t k = 2 * i;
        u128 cur = (u128)r[k] + lo; r[k] = (u64)cur; u64 c = (u64)(cur >> 64);
        k = 2 * i + 1;
        cur = (u128)r[k] + hi + c; r[k] = (u64)cur; c = (u64)(cur >> 64);
        k++;
        while (c) {
            cur = (u128)r[k] + c; r[k] = (u64)cur; c = (u64)(cur >> 64);
            k++;
        }
    }
#else
    mulRaw(a, n, a, n, r);
#endif
}
// ------------------------------------------------------------
//  Karatsuba (中等规模) + NTT 三素数卷积 (大规模)
//  limb 为 2^64 进制; NTT 时拆成 32 位字做 3 模卷积再 CRT 回转
// ------------------------------------------------------------
#ifndef GJBIN_TOOM_THRESH
#define GJBIN_TOOM_THRESH 768
#endif
#ifndef GJBIN_TOOM_MUL_THRESH
#define GJBIN_TOOM_MUL_THRESH 256
#endif
#ifndef GJBIN_KARA_THRESH
#define GJBIN_KARA_THRESH 48
#endif
#ifndef GJBIN_KPAR_MIN
#define GJBIN_KPAR_MIN 112
#endif
#ifndef GJBIN_KPAR_MAX
#define GJBIN_KPAR_MAX 220
#endif

#ifndef GJBIN_SQR_KARA_THRESH
#define GJBIN_SQR_KARA_THRESH 56
#endif
#ifndef GJBIN_NTT_THRESH
#define GJBIN_NTT_THRESH 1024
#endif   // NTT 下限门槛: 达到后才由代价模型决定是否走 NTT

namespace gjmul {

// dst[0..dn) += src[0..sn)   (sn <= dn)
inline void addInto(u64 *dst, size_t dn, const u64 *src, size_t sn) {
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (sn) {
        u64 carry = gjbin_add_n(dst, dst, src, sn);
        size_t i = sn;
        while (carry && i < dn) {
            u64 s = dst[i] + 1;
            carry = (s == 0);
            dst[i] = s;
            i++;
        }
    }
#else
    u64 carry = 0;
    size_t i = 0;
    for (; i < sn; i++) {
        u64 s = dst[i] + src[i];
        u64 c1 = (s < src[i]);
        u64 s2 = s + carry;
        u64 c2 = (s2 < carry);
        dst[i] = s2;
        carry = c1 | c2;
    }
    for (; carry && i < dn; i++) {
        u64 s = dst[i] + carry;
        carry = (s < carry);
        dst[i] = s;
    }
#endif
}

// dst[0..dn) -= src[0..sn)   (假定 dst >= src)
inline void subFrom(u64 *dst, size_t dn, const u64 *src, size_t sn) {
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (sn) {
        u64 borrow = gjbin_sub_n(dst, dst, src, sn);
        size_t i = sn;
        while (borrow && i < dn) {
            u64 t = dst[i] - 1;
            borrow = (dst[i] == 0);
            dst[i] = t;
            i++;
        }
    }
#else
    u64 borrow = 0;
    size_t i = 0;
    for (; i < sn; i++) {
        u64 t = dst[i] - src[i];
        u64 b1 = (dst[i] < src[i]);
        u64 t2 = t - borrow;
        u64 b2 = (t < borrow);
        dst[i] = t2;
        borrow = b1 | b2;
    }
    for (; borrow && i < dn; i++) {
        u64 t = dst[i] - borrow;
        borrow = (dst[i] < borrow);
        dst[i] = t;
    }
#endif
}

inline void sumHalvesP(const u64 *x, size_t h, size_t t, u64 *out) {
    // t = ceil(n/2) >= h；out[0..t) = x[0..h) + x[h..h+t) (x 不足处按 0)
    if (h) std::memcpy(out, x, h * sizeof(u64));
    for (size_t i = h; i < t; i++) out[i] = 0;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    u64 carry = t ? gjbin_add_n(out, out, x + h, t) : 0;
#else
    u64 carry = 0;
    for (size_t i = 0; i < t; i++) {
        u64 a = out[i], bv = x[h + i];
        u64 s = a + bv;
        u64 c1 = (s < bv);
        u64 s2 = s + carry;
        u64 c2 = (s2 < carry);
        out[i] = s2;
        carry = c1 | c2;
    }
#endif
    out[t] = carry;
}

// ---- arena 版 Karatsuba: 所有中间量都取自调用方传入的 sc 暂存区, 递归中零 new ----
// 暂存区需求: 每一层占用 2h + 2t + (2m+2) + 2m (或 + m), 递归深度 log2 => 约 8*min(na,nb)+256 limb
inline void karaEqParImpl(const u64 *a, const u64 *b, size_t n, u64 *r, u64 *sc);
inline size_t mulKaraNeed(size_t na, size_t nb);
inline size_t sqrKaraNeed(size_t n);
inline void karaEqA(const u64 *a, const u64 *b, size_t n, u64 *r, u64 *sc) {
    if (n >= GJBIN_KPAR_MIN && n <= GJBIN_KPAR_MAX) { karaEqParImpl(a, b, n, r, sc); return; }
    if (n <= GJBIN_KARA_THRESH) { mulRaw(a, n, b, n, r); return; }
    size_t h = n >> 1, t = n - h;
    size_t m = t + 1;
    // 不再单独分配 p0/p2：低位积直接写 r[0..2h)，高位积直接写 r[2h..2n)
    u64 *p1 = sc;
    u64 *sa = p1 + 2 * m + 2;
    u64 *sb = sa + m;
    u64 *sub = sb + m;
    karaEqA(a, b, h, r, sub);
    karaEqA(a + h, b + h, t, r + 2 * h, sub);
    sumHalvesP(a, h, t, sa);
    sumHalvesP(b, h, t, sb);
    karaEqA(sa, sb, m, p1, sub);
    subFrom(p1, 2 * m + 2, r, 2 * h);
    subFrom(p1, 2 * m + 2, r + 2 * h, 2 * t);
    addInto(r + h, 2 * n - h, p1, 2 * m);
}


// ---- Toom-3 (0, 1, -1, 2, ∞) 乘法/平方, 仅等长走这里; 暂存区全部来自调用方 sc ----
inline void tvZero(u64 *p, size_t L) { std::memset(p, 0, L * sizeof(u64)); }
inline int tvCmpMag(const u64 *x, const u64 *y, size_t L) {
    for (size_t i = L; i-- > 0;) if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
    return 0;
}
inline void tvAddMag(u64 *o, const u64 *x, const u64 *y, size_t L) {
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (L) gjbin_add_n(o, x, y, L);
#else
    u64 c = 0;
    for (size_t i = 0; i < L; i++) {
        u64 a = x[i], b = y[i];
        u64 s = a + b; u64 c1 = (s < a) ? 1 : 0;
        u64 s2 = s + c; u64 c2 = (s2 < c) ? 1 : 0;
        o[i] = s2; c = c1 | c2;
    }
#endif
}
inline void tvSubMag(u64 *o, const u64 *x, const u64 *y, size_t L) { // |x|>=|y|
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (L) gjbin_sub_n(o, x, y, L);
#else
    u64 b = 0;
    for (size_t i = 0; i < L; i++) {
        u64 a = x[i], d = y[i];
        u64 t = a - d; u64 b1 = (a < d) ? 1 : 0;
        u64 t2 = t - b; u64 b2 = (t < b) ? 1 : 0;
        o[i] = t2; b = b1 | b2;
    }
#endif
}
struct TVal { u64 *p; size_t L; bool neg; };
inline void tvSet(TVal &v, u64 *out, size_t L, bool neg) { v.p = out; v.L = L; v.neg = neg; }
inline TVal tvAdd(TVal x, TVal y, u64 *out, size_t L) {
    if (x.neg == y.neg) { tvAddMag(out, x.p, y.p, L); return {out, L, x.neg}; }
    int c = tvCmpMag(x.p, y.p, L);
    if (c == 0) { tvZero(out, L); return {out, L, false}; }
    if (c > 0) { tvSubMag(out, x.p, y.p, L); return {out, L, x.neg}; }
    tvSubMag(out, y.p, x.p, L); return {out, L, y.neg};
}
inline TVal tvSub(TVal x, TVal y, u64 *out, size_t L) {
    if (x.neg != y.neg) { tvAddMag(out, x.p, y.p, L); return {out, L, x.neg}; }
    int c = tvCmpMag(x.p, y.p, L);
    if (c == 0) { tvZero(out, L); return {out, L, false}; }
    if (c > 0) { tvSubMag(out, x.p, y.p, L); return {out, L, x.neg}; }
    tvSubMag(out, y.p, x.p, L); return {out, L, !x.neg};
}
inline TVal tvShl(TVal x, unsigned sh, u64 *out, size_t L) {
    u64 carry = 0;
    for (size_t i = 0; i < L; i++) {
        u64 v = x.p[i];
        out[i] = (v << sh) | carry;
        carry = v >> (64 - sh);
    }
    return {out, L, x.neg};
}
inline TVal tvDiv2(TVal x, u64 *out, size_t L) {
    u64 carry = 0;
    for (size_t i = L; i-- > 0;) {
        u64 v = x.p[i];
        out[i] = (v >> 1) | (carry << 63);
        carry = v & 1;
    }
    return {out, L, x.neg};
}
inline TVal tvDiv3(TVal x, u64 *out, size_t L) {
    u128 rem = 0;
    for (size_t i = L; i-- > 0;) {
        u128 cur = (rem << 64) | (u128)x.p[i];
        out[i] = (u64)(cur / 3);
        rem = cur % 3;
    }
    return {out, L, x.neg};
}
inline void tvLoadPart(const u64 *a, size_t na, size_t t, int idx, u64 *out, size_t EL) {
    std::memset(out, 0, EL * sizeof(u64));
    size_t st = (size_t)idx * t;
    if (st < na) {
        size_t cnt = na - st; if (cnt > t) cnt = t; if (cnt > EL) cnt = EL;
        if (cnt) std::memcpy(out, a + st, cnt * sizeof(u64));
    }
}
// 计算 a 在 point ∈ {0,1,-1,2,4} 处的值, 写入 out(EL limbs), sign 给出符号
inline void tvEval(const u64 *a, size_t na, size_t t, int point, u64 *out, size_t EL,
                   u64 *tmp1, u64 *tmp2, bool &neg) {
    neg = false;
    if (point == 0) { tvLoadPart(a, na, t, 0, out, EL); return; }
    if (point == 4) { tvLoadPart(a, na, t, 2, out, EL); return; }
    if (point == 1) {
        tvLoadPart(a, na, t, 0, out, EL);
        tvLoadPart(a, na, t, 1, tmp1, EL); tvAddMag(out, out, tmp1, EL);
        tvLoadPart(a, na, t, 2, tmp1, EL); tvAddMag(out, out, tmp1, EL);
        return;
    }
    if (point == -1) {
        tvLoadPart(a, na, t, 0, tmp1, EL);
        tvLoadPart(a, na, t, 2, tmp2, EL);
        tvAddMag(out, tmp1, tmp2, EL);                // a0 + a2
        tvLoadPart(a, na, t, 1, tmp1, EL);            // a1
        if (tvCmpMag(out, tmp1, EL) >= 0) tvSubMag(out, out, tmp1, EL);
        else { tvSubMag(tmp2, tmp1, out, EL); std::memcpy(out, tmp2, EL * sizeof(u64)); neg = true; }
        return;
    }
    // point == 2: a0 + 2 a1 + 4 a2
    tvLoadPart(a, na, t, 0, out, EL);
    tvLoadPart(a, na, t, 1, tmp1, EL);
    TVal v1{tmp1, EL, false}; TVal sh1 = tvShl(v1, 1, tmp1, EL); (void)sh1; // in-place shift: low->high ok
    tvAddMag(out, out, tmp1, EL);
    tvLoadPart(a, na, t, 2, tmp2, EL);
    TVal v2{tmp2, EL, false}; TVal sh2 = tvShl(v2, 2, tmp2, EL); (void)sh2;
    tvAddMag(out, out, tmp2, EL);
}
// 插值: p[0..4] 为 W limb 的乘积(可带符号), 拼接到 r[0..rlen)
inline void toomInterp(u64 **P, bool pm1neg, size_t W, size_t t, size_t rlen, u64 *r, u64 *sc) {
    u64 *buf = sc;
    u64 *w2 = buf; buf += W;
    u64 *u1 = buf; buf += W;
    u64 *u2 = buf; buf += W;
    u64 *c1 = buf; buf += W;
    u64 *c3 = buf; buf += W;
    u64 *x  = buf; buf += W;
    u64 *y  = buf; buf += W;
    u64 *z  = buf; buf += W;
    TVal p0{P[0], W, false}, p1{P[1], W, false}, pm1{P[2], W, pm1neg}, p2{P[3], W, false}, p4{P[4], W, false};
    // w2 = (p1 + pm1)/2 - p0 - p4
    tvAdd(p1, pm1, x, W);
    TVal tw2 = tvDiv2(TVal{x, W, false}, w2, W);
    tw2 = tvSub(tw2, p0, w2, W);
    tw2 = tvSub(tw2, p4, w2, W);
    // u1 = (p1 - pm1)/2
    tvSub(p1, pm1, x, W);
    TVal tu1 = tvDiv2(TVal{x, W, false}, u1, W);
    // u2 = (p2 - p0 - 16 p4 - 4 w2)/2
    TVal tz = tvSub(p2, p0, z, W);
    TVal sy = tvShl(p4, 4, y, W); tz = tvSub(tz, sy, z, W);
    sy = tvShl(tw2, 2, y, W); tz = tvSub(tz, sy, z, W);
    TVal tu2 = tvDiv2(tz, u2, W);
    // c3 = (u2 - u1)/3 ; c1 = u1 - c3
    tvSub(tu2, tu1, x, W);
    TVal tc3 = tvDiv3(TVal{x, W, false}, c3, W);
    TVal tc1 = tvSub(tu1, tc3, c1, W);
    u64 *coef[5] = {P[0], tc1.p, tw2.p, tc3.p, P[4]};
    tvZero(r, rlen);
    for (int k = 0; k < 5; k++) {
        size_t off = (size_t)k * t;
        if (off >= rlen) continue;
        size_t cnt = W; if (off + cnt > rlen) cnt = rlen - off;
        addInto(r + off, rlen - off, coef[k], cnt);
    }
}
inline void mulKaraA(const u64 *a, size_t na, const u64 *b, size_t nb, u64 *r, u64 *sc);
inline void sqrKaraA(const u64 *a, size_t n, u64 *r, u64 *sc);
#ifndef GJBIN_PAR_MIN
#define GJBIN_PAR_MIN 200
#endif
#ifndef GJBIN_PAR_MAX
#define GJBIN_PAR_MAX 1500
#endif
struct ParJob {
    void (*fn)(int, void *);
    void *ctx;
    int total;
    std::atomic<int> next, finished, exited;
};
struct SpinPool {
    std::atomic<bool> busy;
    std::atomic<unsigned> gen;
    ParJob slots[32];
    int slotGen;
    static const int NW = 2;
    DWORD_PTR cpuPick[NW];
    int cpuCnt;
    static int pickCpus(DWORD_PTR *out) {
#if defined(_WIN32)
        int cnt = 0;
        DWORD cur = GetCurrentProcessorNumber();
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len == 0) return 0;
        std::vector<char> buf(len);
        if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) return 0;
        for (char *p = buf.data(); p < buf.data() + len; ) {
            auto *q = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p;
            if (q->Relationship == RelationProcessorCore && q->Processor.GroupCount > 0) {
                DWORD_PTR mask = q->Processor.GroupMask[0].Mask;
                if (cur < 64 && !(mask & ((DWORD_PTR)1 << cur))) {
                    for (int b = 0; b < 64; b++) if (mask & ((DWORD_PTR)1 << b)) {
                        if (cnt < NW) out[cnt++] = ((DWORD_PTR)1 << b);
                        break;
                    }
                }
            }
            if (q->Size == 0) break;
            p += q->Size;
        }
        return cnt;
#else
        (void)out; return 0;
#endif
    }
    SpinPool() : busy(false), gen(0), slotGen(0), cpuCnt(0) {
        cpuCnt = pickCpus(cpuPick);
        for (int i = 0; i < NW; i++) {
            DWORD_PTR cpu = (i < cpuCnt) ? cpuPick[i] : (DWORD_PTR)-1;
            std::thread([this, cpu] { worker(cpu); }).detach();
        }
    }
    void worker(DWORD_PTR cpu) {
#if defined(_WIN32)
        if (cpu != (DWORD_PTR)-1) SetThreadAffinityMask(GetCurrentThread(), cpu);
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#else
        (void)cpu;
#endif
        unsigned seen = 0;
        for (;;) {
            int spins = 0;
            while (gen.load(std::memory_order_acquire) == seen) {
                if (++spins < 200000) { __builtin_ia32_pause(); }
                else { __builtin_ia32_pause(); spins = 200000; }
            }
            seen = gen.load(std::memory_order_acquire);
            ParJob *j = &slots[seen & 31];
            for (;;) {
                int idx = j->next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= j->total) break;
                j->fn(idx, j->ctx);
                j->finished.fetch_add(1, std::memory_order_release);
            }
            j->exited.fetch_add(1, std::memory_order_release);
        }
    }
    void run(int total, void (*fn)(int, void *), void *ctx) {
        if (busy.exchange(true, std::memory_order_acquire)) {
            for (int i = 0; i < total; i++) fn(i, ctx);
            return;
        }
        
        int ng = slotGen + 1;
        slotGen = ng;
        ParJob &j = slots[ng & 31];
        j.fn = fn; j.ctx = ctx; j.total = total;
        j.next.store(0); j.finished.store(0); j.exited.store(0);
        
        gen.store((unsigned)ng, std::memory_order_release);
        for (;;) {
            int idx = j.next.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total) break;
            fn(idx, ctx);
            j.finished.fetch_add(1, std::memory_order_release);
        }
        while (j.finished.load(std::memory_order_acquire) < total) __builtin_ia32_pause();

        busy.store(false, std::memory_order_release);

    }
};
inline SpinPool &spinPool() { static SpinPool *p = new SpinPool(); return *p; }
struct Kara3ParCtx {
    const u64 *a[3], *b[3];
    size_t n[3];
    u64 *r[3], *sc[3];
};
inline void kara3ParTask(int i, void *vp) {
    Kara3ParCtx *c = (Kara3ParCtx *)vp;
    karaEqA(c->a[i], c->b[i], c->n[i], c->r[i], c->sc[i]);
}
inline void karaEqParImpl(const u64 *a, const u64 *b, size_t n, u64 *r, u64 *sc) {
    size_t h = n >> 1, t = n - h;
    size_t m = t + 1;
    u64 *p1 = sc;
    u64 *sa = p1 + 2 * m + 2;
    u64 *sb = sa + m;
    u64 *base = sb + m;
    sumHalvesP(a, h, t, sa);
    sumHalvesP(b, h, t, sb);
    size_t childNeed = mulKaraNeed(m, m) + 16;
    Kara3ParCtx c;
    c.a[0] = a; c.b[0] = b; c.n[0] = h; c.r[0] = r; c.sc[0] = base;
    c.a[1] = a + h; c.b[1] = b + h; c.n[1] = t; c.r[1] = r + 2 * h; c.sc[1] = base + childNeed;
    c.a[2] = sa; c.b[2] = sb; c.n[2] = m; c.r[2] = p1; c.sc[2] = base + 2 * childNeed;
    spinPool().run(3, kara3ParTask, &c);
    subFrom(p1, 2 * m + 2, r, 2 * h);
    subFrom(p1, 2 * m + 2, r + 2 * h, 2 * t);
    addInto(r + h, 2 * n - h, p1, 2 * m);
}
struct Toom3ParCtx {
    const u64 *ea[5], *eb[5];
    u64 *P[5], *cs[5];
    size_t EL;
};
inline void toom3MulTask(int i, void *vp) {
    Toom3ParCtx *c = (Toom3ParCtx *)vp;
    mulKaraA(c->ea[i], c->EL, c->eb[i], c->EL, c->P[i], c->cs[i]);
}
inline void toom3SqrTask(int i, void *vp) {
    Toom3ParCtx *c = (Toom3ParCtx *)vp;
    sqrKaraA(c->ea[i], c->EL, c->P[i], c->cs[i]);
}
inline void toom3MulA(const u64 *a, size_t n, const u64 *b, u64 *r, u64 *sc) {
    if (n >= GJBIN_PAR_MIN && n <= GJBIN_PAR_MAX) {
        size_t t = (n + 2) / 3;
        size_t EL = t + 2;
        size_t W = 2 * EL + 4;
        Toom3ParCtx c;
        for (int i = 0; i < 5; i++) { c.P[i] = sc; sc += W; tvZero(c.P[i], W); }
        u64 *ea0 = sc; sc += 5 * EL;
        u64 *eb0 = sc; sc += 5 * EL;
        u64 *t1 = sc; sc += EL;
        u64 *t2 = sc; sc += EL;
        size_t C = mulKaraNeed(EL, EL) + 16;
        for (int i = 0; i < 5; i++) { c.ea[i] = ea0 + i * EL; c.eb[i] = eb0 + i * EL; c.cs[i] = sc; sc += C; }
        c.EL = EL;
        static const int pts[5] = {0, 1, -1, 2, 4};
        bool pm1neg = false;
        for (int i = 0; i < 5; i++) {
            bool na_, nb_;
            tvEval(a, n, t, pts[i], (u64*)c.ea[i], EL, t1, t2, na_);
            tvEval(b, n, t, pts[i], (u64*)c.eb[i], EL, t1, t2, nb_);
            if (pts[i] == -1) pm1neg = (na_ != nb_);
        }
        u64 *save = sc;
        spinPool().run(5, toom3MulTask, &c);
        toomInterp(c.P, pm1neg, W, t, 2 * n, r, save);
        return;
    }
    // 等长 n>=threshold, r[0..2n)
    size_t t = (n + 2) / 3;
    size_t EL = t + 2;
    size_t W = 2 * EL + 4;
    u64 *P[5];
    for (int i = 0; i < 5; i++) { P[i] = sc; sc += W; tvZero(P[i], W); }
    u64 *ea = sc; sc += EL;
    u64 *eb = sc; sc += EL;
    u64 *t1 = sc; sc += EL;
    u64 *t2 = sc; sc += EL;
    u64 *childSc = sc;
    static const int pts[5] = {0, 1, -1, 2, 4};
    bool pm1neg = false;
    for (int i = 0; i < 5; i++) {
        bool na_, nb_;
        tvEval(a, n, t, pts[i], ea, EL, t1, t2, na_);
        tvEval(b, n, t, pts[i], eb, EL, t1, t2, nb_);
        mulKaraA(ea, EL, eb, EL, P[i], childSc);
        if (pts[i] == -1) pm1neg = (na_ != nb_);
    }
    u64 *save = sc;
    toomInterp(P, pm1neg, W, t, 2 * n, r, save);
}
inline void toom3SqrA(const u64 *a, size_t n, u64 *r, u64 *sc) {
    if (n >= GJBIN_PAR_MIN && n <= GJBIN_PAR_MAX) {
        size_t t = (n + 2) / 3;
        size_t EL = t + 2;
        size_t W = 2 * EL + 4;
        Toom3ParCtx c;
        for (int i = 0; i < 5; i++) { c.P[i] = sc; sc += W; tvZero(c.P[i], W); }
        u64 *ea0 = sc; sc += 5 * EL;
        u64 *t1 = sc; sc += EL;
        u64 *t2 = sc; sc += EL;
        size_t C = sqrKaraNeed(EL) + 16;
        for (int i = 0; i < 5; i++) { c.ea[i] = ea0 + i * EL; c.cs[i] = sc; sc += C; }
        c.EL = EL;
        static const int pts[5] = {0, 1, -1, 2, 4};
        for (int i = 0; i < 5; i++) {
            bool neg_;
            tvEval(a, n, t, pts[i], (u64*)c.ea[i], EL, t1, t2, neg_);
        }
        u64 *save = sc;
        spinPool().run(5, toom3SqrTask, &c);
        toomInterp(c.P, false, W, t, 2 * n, r, save);
        return;
    }
    size_t t = (n + 2) / 3;
    size_t EL = t + 2;
    size_t W = 2 * EL + 4;
    u64 *P[5];
    for (int i = 0; i < 5; i++) { P[i] = sc; sc += W; tvZero(P[i], W); }
    u64 *ea = sc; sc += EL;
    u64 *t1 = sc; sc += EL;
    u64 *t2 = sc; sc += EL;
    u64 *childSc = sc;
    static const int pts[5] = {0, 1, -1, 2, 4};
    for (int i = 0; i < 5; i++) {
        bool neg_;
        tvEval(a, n, t, pts[i], ea, EL, t1, t2, neg_);
        sqrKaraA(ea, EL, P[i], childSc);
    }
    u64 *save = sc;
    toomInterp(P, false, W, t, 2 * n, r, save);
}

inline void mulKaraA(const u64 *a, size_t na, const u64 *b, size_t nb, u64 *r, u64 *sc) {
    if (na > nb) { std::swap(a, b); std::swap(na, nb); }
    if (na < GJBIN_KARA_THRESH) { mulRaw(a, na, b, nb, r); return; }
    if (na == nb && na >= GJBIN_TOOM_MUL_THRESH) { toom3MulA(a, na, b, r, sc); return; }
    if (na == nb) { karaEqA(a, b, na, r, sc); return; }
    std::memset(r, 0, (na + nb) * sizeof(u64));
    u64 *tmp = sc;
    u64 *sub = tmp + na + nb + 2;
    size_t off = 0;
    while (off < nb) {
        size_t c = (nb - off < na) ? (nb - off) : na;
        std::memset(tmp, 0, (na + nb + 2) * sizeof(u64));
        mulKaraA(a, na, b + off, c, tmp, sub);
        addInto(r + off, na + nb - off, tmp, na + c);
        off += c;
    }
}

struct Sqr3ParCtx {
    const u64 *a[3];
    size_t n[3];
    u64 *r[3], *sc[3];
};
inline void sqr3ParTask(int i, void *vp) {
    Sqr3ParCtx *c = (Sqr3ParCtx *)vp;
    sqrKaraA(c->a[i], c->n[i], c->r[i], c->sc[i]);
}
inline void sqrKaraParImpl(const u64 *a, size_t n, u64 *r, u64 *sc) {
    size_t h = n >> 1, t = n - h;
    size_t m = t + 1;
    u64 *p1 = sc;
    u64 *sa = p1 + 2 * m + 2;
    u64 *base = sa + m;
    sumHalvesP(a, h, t, sa);
    size_t childNeed = sqrKaraNeed(m) + 16;
    Sqr3ParCtx c;
    c.a[0] = a;     c.n[0] = h; c.r[0] = r;       c.sc[0] = base;
    c.a[1] = a + h; c.n[1] = t; c.r[1] = r + 2*h; c.sc[1] = base + childNeed;
    c.a[2] = sa;    c.n[2] = m; c.r[2] = p1;      c.sc[2] = base + 2 * childNeed;
    spinPool().run(3, sqr3ParTask, &c);
    subFrom(p1, 2 * m + 2, r, 2 * h);
    subFrom(p1, 2 * m + 2, r + 2 * h, 2 * t);
    addInto(r + h, 2 * n - h, p1, 2 * m);
}
inline void sqrKaraA(const u64 *a, size_t n, u64 *r, u64 *sc) {
    if (n <= GJBIN_SQR_KARA_THRESH) { sqrRaw(a, n, r); return; }
    if (n >= GJBIN_KPAR_MIN && n <= GJBIN_KPAR_MAX) { sqrKaraParImpl(a, n, r, sc); return; }
    if (n >= GJBIN_TOOM_THRESH) { toom3SqrA(a, n, r, sc); return; }
    size_t h = n >> 1, t = n - h;
    size_t m = t + 1;
    u64 *p1 = sc;
    u64 *sa = p1 + 2 * m + 2;
    u64 *sub = sa + m;
    sqrKaraA(a, h, r, sub);
    sqrKaraA(a + h, t, r + 2 * h, sub);
    sumHalvesP(a, h, t, sa);
    sqrKaraA(sa, m, p1, sub);
    subFrom(p1, 2 * m + 2, r, 2 * h);
    subFrom(p1, 2 * m + 2, r + 2 * h, 2 * t);
    addInto(r + h, 2 * n - h, p1, 2 * m);
}

// 每条线程一份复用的暂存区 (只增不减, 反复调用不再分配)
inline GjVec &karaScratch() {
    static thread_local GjVec v;
    return v;
}

// a: na, b: nb -> r: na+nb (Karatsuba 包装: 暂存区取自线程复用缓冲)
inline size_t mulKaraNeed(size_t na, size_t nb) {
    if (na > nb) std::swap(na, nb);
    if (na < GJBIN_KARA_THRESH) return 0;
    if (na == nb) {
        if (na >= GJBIN_TOOM_MUL_THRESH) {
            size_t t = (na + 2) / 3, EL = t + 2, W = 2 * EL + 4;
            if (na >= GJBIN_PAR_MIN && na <= GJBIN_PAR_MAX) {
                size_t C = mulKaraNeed(EL, EL) + 16;
                return 13 * W + 12 * EL + 5 * C + 64;
            }
            return 13 * W + 4 * EL + mulKaraNeed(EL, EL) + 64;
        }
        size_t h = na >> 1, t = na - h, m = t + 1;
        if (na >= GJBIN_KPAR_MIN && na <= GJBIN_KPAR_MAX) {
            size_t m2 = na - h + 1;
            return (2 * m2 + 2) + 2 * m2 + 3 * (mulKaraNeed(m2, m2) + 16) + 64;
        }
        size_t cm = 0;
        size_t c0 = mulKaraNeed(h, h); if (c0 > cm) cm = c0;
        size_t c1 = mulKaraNeed(t, t); if (c1 > cm) cm = c1;
        size_t c2 = mulKaraNeed(m, m); if (c2 > cm) cm = c2;
        return (2 * m + 2) + 2 * m + cm + 64;
    }
    size_t need = (na + nb + 2) + mulKaraNeed(na, na);
    size_t rem = nb % na;
    if (rem) {
        size_t rn = (na + nb + 2) + mulKaraNeed(rem, na);
        if (rn > need) need = rn;
    }
    return need;
}
inline size_t sqrKaraNeed(size_t n) {
    if (n <= GJBIN_SQR_KARA_THRESH) return 0;
    if (n >= GJBIN_KPAR_MIN && n <= GJBIN_KPAR_MAX) {
        size_t h = n >> 1, t = n - h, m = t + 1;
        return (2 * m + 2) + m + 3 * (sqrKaraNeed(m) + 16) + 64;
    }
    if (n >= GJBIN_TOOM_THRESH) {
        size_t t = (n + 2) / 3, EL = t + 2, W = 2 * EL + 4;
        if (n >= GJBIN_PAR_MIN && n <= GJBIN_PAR_MAX) {
            size_t C = sqrKaraNeed(EL) + 16;
            return 13 * W + 7 * EL + 5 * C + 64;
        }
        return 13 * W + 3 * EL + sqrKaraNeed(EL) + 64;
    }
    size_t h = n >> 1, t = n - h, m = t + 1;
    size_t cm = 0;
    size_t c0 = sqrKaraNeed(h); if (c0 > cm) cm = c0;
    size_t c1 = sqrKaraNeed(t); if (c1 > cm) cm = c1;
    size_t c2 = sqrKaraNeed(m); if (c2 > cm) cm = c2;
    return (2 * m + 2) + m + cm + 64;
}
inline void mulKara(const u64 *a, size_t na, const u64 *b, size_t nb, u64 *r) {
    if (na > nb) { std::swap(a, b); std::swap(na, nb); }
    if (na < GJBIN_KARA_THRESH) { mulRaw(a, na, b, nb, r); return; }
    // 近等长（如 130x131）：补零成等长，直接走更快的等长 Karatsuba 路径，
    // 避免不等长分块产生的额外 memset/addInto 与碎块递归。
    if (nb > na && nb <= na + (na >> 2)) {
        size_t eqNeed = mulKaraNeed(nb, nb);
        size_t total = nb + 2 * nb + eqNeed + 8;
        GjVec &sc = karaScratch();
        if (sc.size() < total) sc.resize(total, 0);
        u64 *ap = sc.data();
        std::memcpy(ap, a, na * sizeof(u64));
        std::memset(ap + na, 0, (nb - na) * sizeof(u64));
        u64 *pr = ap + nb;
        u64 *sub = pr + 2 * nb;
        mulKaraA(ap, nb, b, nb, pr, sub);
        std::memcpy(r, pr, (na + nb) * sizeof(u64));
        return;
    }
    size_t need = mulKaraNeed(na, nb);
    GjVec &sc = karaScratch();
    if (sc.size() < need) sc.resize(need, 0);
    mulKaraA(a, na, b, nb, r, sc.data());
}

// 平方的 Karatsuba 版 (arena, 暂存区同上)
inline void sqrKara(const u64 *a, size_t n, u64 *r) {
    if (n <= GJBIN_SQR_KARA_THRESH) { sqrRaw(a, n, r); return; }
    size_t need = sqrKaraNeed(n);
    GjVec &sc = karaScratch();
    if (sc.size() < need) sc.resize(need, 0);
    sqrKaraA(a, n, r, sc.data());
}

} // namespace gjmul

namespace gjntt {

static const u32 NC_P1 = 998244353u, NC_P2 = 1004535809u, NC_P3 = 469762049u;
static const u32 NC_G1 = 3u, NC_G2 = 3u, NC_G3 = 3u;
static const u64 NC_INV12 = 669690699ULL;          // P1^-1 mod P2
static const u64 NC_INV123 = 354521948ULL;         // (P1*P2)^-1 mod P3
static const u64 NC_P12 = 1002772198720536577ULL;  // P1*P2

inline u32 modPow32(u64 a, u64 e, u32 p) {
    u64 r = 1; a %= p;
    while (e) { if (e & 1) r = r * a % p; a = a * a % p; e >>= 1; }
    return (u32)r;
}

// 线程局部旋转因子表缓存: rt[half + j] 为长度 len=2*half 的循环的 w^j
template<u32 P>
struct NttTw {
    std::vector<u32> fwd, inv;
    size_t n;
    u32 root;
    NttTw() : n(0), root(0) {}
};

template<u32 P>
inline void ntt(std::vector<u32> &a, bool inv, u32 root) {
    size_t n = a.size();
    static thread_local NttTw<P> tw;
    if (tw.n != n || tw.root != root) {
        tw.n = n; tw.root = root;
        tw.fwd.assign(n, 0); tw.inv.assign(n, 0);
        u32 r0 = root, r1 = modPow32(root, P - 2, P);
        for (size_t len = 2; len <= n; len <<= 1) {
            u32 wl0 = modPow32(r0, (P - 1) / len, P);
            u32 wl1 = modPow32(r1, (P - 1) / len, P);
            size_t half = len >> 1;
            tw.fwd[half] = 1; tw.inv[half] = 1;
            for (size_t j = 1; j < half; j++) {
                tw.fwd[half + j] = (u32)((u64)tw.fwd[half + j - 1] * wl0 % P);
                tw.inv[half + j] = (u32)((u64)tw.inv[half + j - 1] * wl1 % P);
            }
        }
    }
    if (!inv) {
        // DIF 正向：自然序输入 -> 位倒序输出；不再单独做位倒序置换
        for (size_t len = n; len >= 2; len >>= 1) {
            size_t half = len >> 1;
            const u32 *w = tw.fwd.data() + half;
            for (size_t i = 0; i < n; i += len) {
                u32 *lo = a.data() + i, *hi = lo + half;
                size_t j = 0;
                for (; j + 4 <= half; j += 4) {
                    u32 u0 = lo[j], u1 = lo[j + 1], u2 = lo[j + 2], u3 = lo[j + 3];
                    u32 v0 = hi[j], v1 = hi[j + 1], v2 = hi[j + 2], v3 = hi[j + 3];
                    u32 x0 = u0 + v0; x0 -= P & (u32)(-(int)(x0 >= P));
                    u32 x1 = u1 + v1; x1 -= P & (u32)(-(int)(x1 >= P));
                    u32 x2 = u2 + v2; x2 -= P & (u32)(-(int)(x2 >= P));
                    u32 x3 = u3 + v3; x3 -= P & (u32)(-(int)(x3 >= P));
                    int y0 = (int)u0 - (int)v0; y0 += (int)(P & (u32)(y0 >> 31));
                    int y1 = (int)u1 - (int)v1; y1 += (int)(P & (u32)(y1 >> 31));
                    int y2 = (int)u2 - (int)v2; y2 += (int)(P & (u32)(y2 >> 31));
                    int y3 = (int)u3 - (int)v3; y3 += (int)(P & (u32)(y3 >> 31));
                    lo[j] = x0; lo[j + 1] = x1; lo[j + 2] = x2; lo[j + 3] = x3;
                    hi[j]     = (u32)((u64)(u32)y0 * w[j] % P);
                    hi[j + 1] = (u32)((u64)(u32)y1 * w[j + 1] % P);
                    hi[j + 2] = (u32)((u64)(u32)y2 * w[j + 2] % P);
                    hi[j + 3] = (u32)((u64)(u32)y3 * w[j + 3] % P);
                }
                for (; j < half; j++) {
                    u32 u = lo[j], v = hi[j];
                    u32 x = u + v; x -= P & (u32)(-(int)(x >= P));
                    int yy = (int)u - (int)v; yy += (int)(P & (u32)(yy >> 31));
                    lo[j] = x;
                    hi[j] = (u32)((u64)(u32)yy * w[j] % P);
                }
            }
        }
    } else {
        // DIT 逆向：位倒序输入 -> 自然序输出；不再单独做位倒序置换
        for (size_t len = 2; len <= n; len <<= 1) {
            size_t half = len >> 1;
            const u32 *w = tw.inv.data() + half;
            for (size_t i = 0; i < n; i += len) {
                u32 *lo = a.data() + i, *hi = lo + half;
                size_t j = 0;
                for (; j + 4 <= half; j += 4) {
                    u32 u0 = lo[j], u1 = lo[j + 1], u2 = lo[j + 2], u3 = lo[j + 3];
                    u32 v0 = (u32)((u64)hi[j] * w[j] % P);
                    u32 v1 = (u32)((u64)hi[j + 1] * w[j + 1] % P);
                    u32 v2 = (u32)((u64)hi[j + 2] * w[j + 2] % P);
                    u32 v3 = (u32)((u64)hi[j + 3] * w[j + 3] % P);
                    u32 x0 = u0 + v0; x0 -= P & (u32)(-(int)(x0 >= P));
                    u32 x1 = u1 + v1; x1 -= P & (u32)(-(int)(x1 >= P));
                    u32 x2 = u2 + v2; x2 -= P & (u32)(-(int)(x2 >= P));
                    u32 x3 = u3 + v3; x3 -= P & (u32)(-(int)(x3 >= P));
                    int y0 = (int)u0 - (int)v0; y0 += (int)(P & (u32)(y0 >> 31));
                    int y1 = (int)u1 - (int)v1; y1 += (int)(P & (u32)(y1 >> 31));
                    int y2 = (int)u2 - (int)v2; y2 += (int)(P & (u32)(y2 >> 31));
                    int y3 = (int)u3 - (int)v3; y3 += (int)(P & (u32)(y3 >> 31));
                    lo[j] = x0; lo[j + 1] = x1; lo[j + 2] = x2; lo[j + 3] = x3;
                    hi[j] = (u32)y0; hi[j + 1] = (u32)y1; hi[j + 2] = (u32)y2; hi[j + 3] = (u32)y3;
                }
                for (; j < half; j++) {
                    u32 u = lo[j];
                    u32 v = (u32)((u64)hi[j] * w[j] % P);
                    u32 x = u + v; x -= P & (u32)(-(int)(x >= P));
                    int yy = (int)u - (int)v; yy += (int)(P & (u32)(yy >> 31));
                    lo[j] = x; hi[j] = (u32)yy;
                }
            }
        }
        u32 ninv = modPow32((u64)n, P - 2, P);
        for (size_t i = 0; i < n; i++) a[i] = (u32)((u64)a[i] * ninv % P);
    }
}

template<u32 P, u32 G>
inline void conv(const std::vector<u32> &A, const std::vector<u32> &B, bool square,
                 size_t n, std::vector<u32> &out) {
    static thread_local std::vector<u32> fa, fb;
    fa.assign(n, 0);
    for (size_t i = 0; i < A.size(); i++) fa[i] = A[i] % P;
    ntt<P>(fa, false, G);
    if (square) {
        for (size_t i = 0; i < n; i++) fa[i] = (u32)((u64)fa[i] * fa[i] % P);
    } else {
        fb.assign(n, 0);
        for (size_t i = 0; i < B.size(); i++) fb[i] = B[i] % P;
        ntt<P>(fb, false, G);
        for (size_t i = 0; i < n; i++) fa[i] = (u32)((u64)fa[i] * fb[i] % P);
    }
    ntt<P>(fa, true, G);
    out.assign(fa.begin(), fa.end());
}

inline void nttMulRaw(const u64 *a, size_t na, const u64 *b, size_t nb, u64 *r, bool square) {
    size_t wa = 2 * na;
    size_t wb = square ? wa : 2 * nb;
    size_t need = wa + wb - 1;
    size_t n = 1; while (n < need) n <<= 1;
    static thread_local std::vector<u32> A, B, C1, C2, C3, W;
    A.resize(wa);
    for (size_t i = 0; i < na; i++) { A[2 * i] = (u32)(a[i] & 0xffffffffULL); A[2 * i + 1] = (u32)(a[i] >> 32); }
    if (!square) {
        B.resize(wb);
        for (size_t i = 0; i < nb; i++) { B[2 * i] = (u32)(b[i] & 0xffffffffULL); B[2 * i + 1] = (u32)(b[i] >> 32); }
    }
    conv<NC_P1, NC_G1>(A, B, square, n, C1);
    conv<NC_P2, NC_G2>(A, B, square, n, C2);
    conv<NC_P3, NC_G3>(A, B, square, n, C3);
    W.assign(need + 4, 0);
    size_t wc = 0;
    u128 carry = 0;
    for (size_t i = 0; i < need; i++) {
        u64 c1 = C1[i], c2 = C2[i], c3 = C3[i];
        u64 d2 = (c2 + NC_P2 - c1) % NC_P2;
        u64 t2 = d2 * NC_INV12 % NC_P2;
        u64 x12 = c1 + NC_P1 * t2;                     // < P1*P2 < 2^63，可用 u64
        u64 x3 = x12 % NC_P3;
        u64 d3 = (c3 + NC_P3 - x3) % NC_P3;
        u64 t3 = d3 * NC_INV123 % NC_P3;
        u128 x = (u128)x12 + (u128)NC_P12 * t3;
        u128 cur = x + carry;
        W[wc++] = (u32)(cur & 0xffffffffULL);
        carry = cur >> 32;
    }
    while (carry) { W[wc++] = (u32)(carry & 0xffffffffULL); carry >>= 32; }
    size_t outn = na + nb;
    for (size_t i = 0; i < outn; i++) {
        u64 lo = (2 * i < wc) ? W[2 * i] : 0;
        u64 hi = (2 * i + 1 < wc) ? W[2 * i + 1] : 0;
        r[i] = lo | (hi << 32);
    }
}

// 经验代价模型(标定于x86-64 桌面 CPU, g++ -O2):
//   Karatsuba  ~ 4.2e-3 * hi * lo^0.585  (微秒)
//   NTT(n)     ~ 7.1e-3 * n * log2(n)    (微秒; n=nextpow2(2(na+nb)-1); 平方走两遍变换乘 2/3)
// 仅当 hi <= 2*lo 且 ntt 估算更快时选 NTT
inline bool nttWins(size_t na, size_t nb, bool square) {
    size_t lo = na < nb ? na : nb, hi = na < nb ? nb : na;
    if (hi > 2 * lo) return false;
    size_t need = 2 * (na + nb) - 1;
    if (need > (size_t)1 << 21) return false;
    size_t n = 1; unsigned lg = 0;
    while (n < need) { n <<= 1; lg++; }
    double kc = 2.0e-3 * (double)hi * std::pow((double)lo, 0.585);
    double nc = 5.6e-3 * (double)n * (double)lg * (square ? 0.68 : 1.0);
    return nc < kc;
}

} // namespace gjntt

#if GJBIN_ENABLE_CUDA
namespace gpu_detail {

struct CudaState { int probed, usable, fails; CudaState() : probed(0), usable(0), fails(0) {} };
inline CudaState &state() { static thread_local CudaState s; return s; }

inline bool deviceOk() {
    CudaState &s = state();
    if (!s.probed) {
        s.probed = 1;
        s.usable = (gjbin_cuda_probe() == 0) ? 1 : 0;
    }
    return s.usable != 0;
}

// 自动分流开关：必须"运行时已 Enable"且设备可用
inline bool usable() {
    if (!gjbin_cuda_enabled()) return false;
    return deviceOk();
}

inline int transformLen(size_t na, size_t nb) {
    size_t needw = 2 * (na + nb) - 1;
    int n = 1;
    while ((size_t)n < needw) n <<= 1;
    return n;
}

inline bool autoWants(size_t na, size_t nb) {
    if (!usable()) return false;
    int n = transformLen(na, nb);
    return n >= (int)GJBIN_CUDA_MIN_LIMBS && n <= (1 << 21);
}

// 调 GPU 做一次乘法。direct=true 时无视总开关（Gpu::Mul 显式调用用）。
inline bool callMul(const BigInt &a, const BigInt &b, bool square, bool direct, BigInt &out) {
    int la = (int)a.d.size(), lb = (int)b.d.size();
    if (la <= 0 || lb <= 0) return false;
    int n = transformLen((size_t)la, (size_t)lb);
    if (n > (1 << 21)) return false;
    int need = la + lb;
    GjVec od((size_t)need + 4, 0);
    int outLen = 0;
    int rc = direct
        ? gjbin_cuda_mul_direct(a.d.data(), la, b.d.data(), lb, od.data(), &outLen, square ? 1 : 0)
        : gjbin_cuda_mul(a.d.data(), la, b.d.data(), lb, od.data(), &outLen, square ? 1 : 0);
    CudaState &st = state();
    if (rc != 0 || outLen < 0 || outLen > need) {
        if (++st.fails >= 3) st.usable = 0;      // 连续失败 3 次就熄火，全部回退 CPU
        return false;
    }
    st.fails = 0;
    od.resize((size_t)outLen);
    out.d.swap(od);
    out.neg = false;
    return true;
}

} // namespace gpu_detail
#endif

inline BigInt mulAbs(const BigInt &a, const BigInt &b) {
    if (a.isZero() || b.isZero()) return BigInt();
    size_t na = a.d.size(), nb = b.d.size();
    size_t lo = na < nb ? na : nb;
    bool same = (&a == &b);
#if GJBIN_ENABLE_CUDA
    if (gpu_detail::autoWants(na, nb)) {
        BigInt gr;
        if (gpu_detail::callMul(a, b, same, false, gr)) return gr;
    }
#endif
    BigInt r;
    r.d.assign(na + nb, 0);
    if (same && lo < GJBIN_KARA_THRESH) {
        sqrRaw(a.d.data(), na, r.d.data());
    } else if (same && lo >= GJBIN_NTT_THRESH && gjntt::nttWins(na, nb, true)) {
        gjntt::nttMulRaw(a.d.data(), na, a.d.data(), na, r.d.data(), true);
    } else if (same) {
        gjmul::sqrKara(a.d.data(), na, r.d.data());
    } else if (lo < GJBIN_KARA_THRESH) {
        mulRaw(a.d.data(), na, b.d.data(), nb, r.d.data());
    } else if (lo >= GJBIN_NTT_THRESH && gjntt::nttWins(na, nb, false)) {
        gjntt::nttMulRaw(a.d.data(), na, b.d.data(), nb, r.d.data(), false);
    } else {
        gjmul::mulKara(a.d.data(), na, b.d.data(), nb, r.d.data());
    }
    r.norm();
    return r;
}
inline BigInt mul(const BigInt &a, const BigInt &b) {
    BigInt r = mulAbs(a, b);
    r.neg = (a.neg != b.neg) && !r.isZero();
    return r;
}

// ------------------------------------------------------------
//  无符号除法: Knuth Algorithm D (base 2^64)
//  另提供二进制除法用于对拍/非常小规模
// ------------------------------------------------------------
inline void divmodSmall(const BigInt &a, u64 m, BigInt &q, u64 &rem) {
    if (m == 0) throw std::runtime_error("GJBIN: division by zero");
    q.d.assign(a.d.size(), 0);
    u64 r = 0;
    for (size_t i = a.d.size(); i-- > 0;) {
        q.d[i] = div128by64(r, a.d[i], m, r);
    }
    q.neg = false; q.norm();
    rem = r;
}
inline u64 modSmall(const BigInt &a, u64 m) {
    if (m == 1) return 0;
    if (m <= 1000000000ULL) {
        u64 base; (void)div128by64(1, 0, m, base);
        u64 r = 0;
        for (size_t i = a.d.size(); i-- > 0;) {
            r = (r * base + (a.d[i] % m)) % m;
        }
        return r;
    }
    u128 r = 0;
    for (size_t i = a.d.size(); i-- > 0;) {
        r = ((((r << 64) | (u128)a.d[i]) % m));
    }
    return (u64)r;
}

// Binary long division (simple & exact)
inline void divmodAbsBinary(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    if (b.isZero()) throw std::runtime_error("GJBIN: division by zero");
    if (cmpAbs(a, b) < 0) { q = BigInt(); r = absVal(a); return; }
    size_t shift = a.bitLength() - b.bitLength();
    r = absVal(a);
    q.d.assign((shift >> 6) + 1, 0);
    BigInt sub = shlBits(b, shift);
    for (size_t k = shift + 1; k-- > 0;) {
        if (cmpAbs(r, sub) >= 0) {
            r = subAbs(r, sub);
            r.neg = false;
            q.d[k >> 6] |= (1ULL << (k & 63));
        }
        if (k) sub.shrBitsInPlace(1);
    }
    q.neg = false; q.norm();
    r.neg = false; r.norm();
}

// Knuth D
inline void divmodAbsKnuth(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    if (b.isZero()) throw std::runtime_error("GJBIN: division by zero");
    if (cmpAbs(a, b) < 0) { q = BigInt(); r = absVal(a); return; }
    if (b.d.size() == 1) {
        u64 rem = 0;
        divmodSmall(a, b.d[0], q, rem);
        r = BigInt(rem);
        return;
    }
    const size_t n = b.d.size();
    const int s = clz64(b.d.back());
    GjVec vn(n, 0);
    if (s == 0) {
        vn = b.d;
    } else {
        u64 carry = 0;
        for (size_t i = 0; i < n; i++) {
            u64 cur = b.d[i];
            vn[i] = (cur << s) | carry;
            carry = cur >> (64 - s);
        }
    }
    const size_t uLen = a.d.size();
    const size_t mLen = uLen - n;
    GjVec un(uLen + 1, 0);
    if (s == 0) {
        for (size_t i = 0; i < uLen; i++) un[i] = a.d[i];
        un[uLen] = 0;
    } else {
        u64 carry = 0;
        for (size_t i = 0; i < uLen; i++) {
            u64 cur = a.d[i];
            un[i] = (cur << s) | carry;
            carry = cur >> (64 - s);
        }
        un[uLen] = carry;
    }
    GjVec qd(mLen + 1, 0);
    const u64 vTop = vn[n - 1];
    const u64 vNext = vn[n - 2];
    const u128 BASE128 = ((u128)1) << 64;
    for (size_t jj = mLen + 1; jj-- > 0;) {
        size_t j = jj;
        u128 num = ((u128)un[j + n] << 64) | (u128)un[j + n - 1];
        u128 qhat, rhat;
        if (un[j + n] >= vTop) {
            qhat = BASE128 - 1;
            rhat = num - qhat * (u128)vTop;
        } else {
            u64 rr; qhat = div128by64(un[j + n], un[j + n - 1], vTop, rr); rhat = rr;
        }
        while (rhat < BASE128 &&
               qhat * (u128)vNext > ((rhat << 64) | (u128)un[j + n - 2])) {
            qhat--;
            rhat += vTop;
        }
        u64 qh = (u64)qhat;
        // multiply-subtract
        u64 carry = 0, borrow = 0;
        for (size_t i = 0; i < n; i++) {
            u128 prod = (u128)qh * vn[i] + carry;
            u64 plo = (u64)prod;
            carry = (u64)(prod >> 64);
            u64 ui = un[j + i];
            u64 t = ui - plo;
            u64 b1 = (ui < plo);
            u64 t2 = t - borrow;
            u64 b2 = (t < borrow);
            un[j + i] = t2;
            borrow = b1 | b2;
        }
        u64 ui = un[j + n];
        u64 t = ui - carry;
        u64 b1 = (ui < carry);
        u64 t2 = t - borrow;
        u64 b2 = (t < borrow);
        un[j + n] = t2;
        bool under = (b1 | b2) != 0;
        if (under) {
            qh--;
            u64 c = 0;
            for (size_t i = 0; i < n; i++) {
                u128 sum = (u128)un[j + i] + vn[i] + c;
                un[j + i] = (u64)sum;
                c = (u64)(sum >> 64);
            }
            un[j + n] += c;
        }
        qd[j] = qh;
    }
    q.d.assign(qd.begin(), qd.end());
    q.neg = false; q.norm();
    // remainder = un[0..n-1] >> s
    r.d.assign(n, 0);
    if (s == 0) {
        for (size_t i = 0; i < n; i++) r.d[i] = un[i];
    } else {
        for (size_t i = 0; i < n; i++) {
            u64 lo = un[i] >> s;
            u64 hi = (i + 1 < n) ? (un[i + 1] << (64 - s)) : 0;
            r.d[i] = lo | hi;
        }
    }
    r.neg = false; r.norm();
}


#ifndef GJBIN_DIV_DC_MIN
#define GJBIN_DIV_DC_MIN 48
#endif
// ------------------------------------------------------------
//  gjdiv: Divide-and-conquer division (Burnikel-Ziegler), raw limb 向量
//    前提: 除数最高 limb 的 bit63 必须为 1 (规格化); 顶层入口会先整体左移规格化
// ------------------------------------------------------------
namespace gjdiv {

inline void trimG(GjVec &v) { while (!v.empty() && v.back() == 0) v.pop_back(); }

inline int vCmpG(const GjVec &a, const GjVec &b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (size_t i = a.size(); i-- > 0;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

inline GjVec vAddG(const GjVec &a, const GjVec &b) {
    const GjVec *px = &a, *py = &b;
    if (px->size() < py->size()) std::swap(px, py);
    size_t n = px->size(), m = py->size();
    GjVec r(n + 1, 0);
    u64 c = 0;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (m) c = gjbin_add_n(r.data(), px->data(), py->data(), m);
    if (n > m) std::memcpy(r.data() + m, px->data() + m, (n - m) * sizeof(u64));
#else
    for (size_t i = 0; i < m; i++) { u64 s = px->at(i) + py->at(i); u64 c1=(s<px->at(i)); u64 s2=s+c; c=(s2<s)?1:(c1|(s2<s?1:0)); r[i]=s2; }
    for (size_t i = m; i < n; i++) r[i] = px->at(i);
#endif
    size_t i = m;
    for (; c && i < n; i++) { u64 v = r[i] + c; c = (v < c) ? 1 : 0; r[i] = v; }
    r[n] = c;
    trimG(r);
    return r;
}

// a - b (要求 a >= b)
inline GjVec vSubG(const GjVec &a, const GjVec &b) {
    size_t n = a.size(), m = b.size();
    GjVec r(n, 0);
    u64 borrow = 0;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (m) borrow = gjbin_sub_n(r.data(), a.data(), b.data(), m);
    if (n > m) std::memcpy(r.data() + m, a.data() + m, (n - m) * sizeof(u64));
#else
    for (size_t i = 0; i < m; i++) {
        u64 av = a[i], bv = b[i];
        u64 t = av - bv; u64 b1 = (av < bv);
        u64 t2 = t - borrow; u64 b2 = (t < borrow);
        r[i] = t2; borrow = b1 | b2;
    }
    for (size_t i = m; i < n; i++) r[i] = a[i];
#endif
    size_t i = m;
    for (; borrow && i < n; i++) { u64 v = r[i]; r[i] = v - 1; borrow = (v == 0) ? 1 : 0; }
    trimG(r);
    return r;
}

inline void vDecG(GjVec &v) {
    size_t i = 0;
    while (i < v.size()) {
        if (v[i]) { v[i]--; break; }
        v[i] = ~0ULL; i++;
    }
    trimG(v);
}
inline void vIncG(GjVec &v) {
    size_t i = 0;
    while (i < v.size()) {
        v[i]++;
        if (v[i]) return;
        i++;
    }
    v.push_back(1);
}

inline GjVec vMulG(const GjVec &a, const GjVec &b) {
    if (a.empty() || b.empty()) return GjVec();
    size_t na = a.size(), nb = b.size();
    GjVec r(na + nb, 0);
    size_t lo = na < nb ? na : nb;
    if (lo < GJBIN_KARA_THRESH) mulRaw(a.data(), na, b.data(), nb, r.data());
    else if (lo >= GJBIN_NTT_THRESH && gjntt::nttWins(na, nb, false))
        gjntt::nttMulRaw(a.data(), na, b.data(), nb, r.data(), false);
    else gjmul::mulKara(a.data(), na, b.data(), nb, r.data());
    trimG(r);
    return r;
}

inline GjVec vBlkG(const GjVec &v, size_t off, size_t len) {
    size_t cnt = (off < v.size()) ? (v.size() - off < len ? v.size() - off : len) : 0;
    GjVec r(cnt ? cnt : len, 0);
    if (cnt) std::memcpy(r.data(), v.data() + off, cnt * sizeof(u64));
    trimG(r);
    return r;
}

// hi * beta^m + lo
inline GjVec vCatG(const GjVec &hi, const GjVec &lo, size_t m) {
    size_t sz = (m + hi.size() > lo.size()) ? (m + hi.size()) : lo.size();
    GjVec r(sz, 0);
    if (!hi.empty()) std::memcpy(r.data() + m, hi.data(), hi.size() * sizeof(u64));
    if (!lo.empty()) std::memcpy(r.data(), lo.data(), lo.size() * sizeof(u64));
    trimG(r);
    return r;
}

inline GjVec shlVG(const GjVec &v, unsigned s) {
    if (v.empty() || s == 0) return v;
    GjVec r(v.size() + 1, 0);
    u64 carry = 0;
    for (size_t i = 0; i < v.size(); i++) { r[i] = (v[i] << s) | carry; carry = v[i] >> (64 - s); }
    r[v.size()] = carry;
    trimG(r);
    return r;
}
inline GjVec shrVG(const GjVec &v, unsigned s) {
    if (v.empty() || s == 0) return v;
    GjVec r(v.size(), 0);
    for (size_t i = 0; i < v.size(); i++) {
        u64 lo = v[i] >> s;
        u64 hi = (i + 1 < v.size()) ? (v[i + 1] << (64 - s)) : 0;
        r[i] = lo | hi;
    }
    trimG(r);
    return r;
}

// 课堂版 Knuth D (raw), 要求 b 已规格化 (b.back() bit63=1)
inline void knuthRawG(const GjVec &a, const GjVec &b,
                      GjVec &q, GjVec &r) {
    if (vCmpG(a, b) < 0) { q.clear(); r = a; trimG(r); return; }
    size_t n = b.size();
    if (n == 1) {
        u64 dv = b[0], rem = 0;
        q.assign(a.size(), 0);
        for (size_t i = a.size(); i-- > 0;) {
            q[i] = div128by64(rem, a[i], dv, rem);
        }
        trimG(q);
        r.clear(); if (rem) r.push_back(rem);
        return;
    }
    const GjVec &vn = b;
    GjVec un(a.size() + 1, 0);
    for (size_t i = 0; i < a.size(); i++) un[i] = a[i];
    size_t mLen = a.size() - n;
    q.assign(mLen + 1, 0);
    u64 vTop = vn[n - 1], vNext = vn[n - 2];
    const u128 BASE = ((u128)1) << 64;
    for (size_t jj = mLen + 1; jj-- > 0;) {
        size_t j = jj;
        u128 num = ((u128)un[j + n] << 64) | (u128)un[j + n - 1];
        u128 qhat, rhat;
        if (un[j + n] >= vTop) { qhat = BASE - 1; rhat = num - qhat * (u128)vTop; }
        else { u64 rr; qhat = div128by64(un[j + n], un[j + n - 1], vTop, rr); rhat = rr; }
        while (rhat < BASE && qhat * (u128)vNext > ((rhat << 64) | (u128)un[j + n - 2])) {
            qhat--; rhat += vTop;
        }
        u64 qh = (u64)qhat;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
        u64 borrow = gjbin_submul1u(un.data() + j, vn.data(), n, qh);
        if (borrow) {
            qh--;
            u64 c = gjbin_add_n(un.data() + j, un.data() + j, vn.data(), n);
            un[j + n] += c;
        }
#else
        u64 carry = 0, borrow = 0;
        for (size_t i = 0; i < n; i++) {
            u128 prod = (u128)qh * vn[i] + carry;
            u64 plo = (u64)prod;
            carry = (u64)(prod >> 64);
            u64 ui = un[j + i];
            u64 t = ui - plo; u64 b1 = (ui < plo);
            u64 t2 = t - borrow; u64 b2 = (t < borrow);
            un[j + i] = t2; borrow = b1 | b2;
        }
        u64 ui = un[j + n];
        u64 t = ui - carry; u64 b1 = (ui < carry);
        u64 t2 = t - borrow; u64 b2 = (t < borrow);
        un[j + n] = t2;
        if (b1 | b2) {
            qh--;
            u64 c = 0;
            for (size_t i = 0; i < n; i++) {
                u128 s2 = (u128)un[j + i] + vn[i] + c;
                un[j + i] = (u64)s2; c = (u64)(s2 >> 64);
            }
            un[j + n] += c;
        }
#endif
        q[j] = qh;
    }
    trimG(q);
    r.assign(un.begin(), un.begin() + n);
    trimG(r);
}

#ifndef GJBIN_BZ_BASE
#define GJBIN_BZ_BASE 131
#endif
static const size_t BZ_BASE = GJBIN_BZ_BASE;

inline void div2n1nG(const GjVec &A, const GjVec &B, size_t n,
                     GjVec &Q, GjVec &R);

// X: <= 3m limb (trimmed), B: 2m limb trimmed 且规格化, 前件 X < B*beta^m
inline void div3n2nG(const GjVec &X, const GjVec &B, size_t m,
                     GjVec &Q, GjVec &R) {
    GjVec b0 = vBlkG(B, 0, m), b1 = vBlkG(B, m, m);
    GjVec x0 = vBlkG(X, 0, m), x1 = vBlkG(X, m, m), x2 = vBlkG(X, 2 * m, m);
    GjVec R1;
    if (vCmpG(x2, b1) < 0) {
        GjVec top = vCatG(x2, x1, m);
        div2n1nG(top, b1, m, Q, R1);
    } else {
        Q.assign(m, ~0ULL);
        GjVec t1 = vSubG(x2, b1);
        R1 = vAddG(vCatG(t1, x1, m), b1);
    }
    GjVec prod = vMulG(Q, b0);
    GjVec cur = vCatG(R1, x0, m);
    while (vCmpG(cur, prod) < 0) {
        vDecG(Q);
        cur = vAddG(cur, B);
    }
    R = vSubG(cur, prod);
    while (vCmpG(R, B) >= 0) {
        vIncG(Q);
        R = vSubG(R, B);
    }
}

// A: trimmed, A < B*beta^n; B: 恰 n limb, trimmed, 规格化
inline void div2n1nG(const GjVec &A, const GjVec &B, size_t n,
                     GjVec &Q, GjVec &R) {
    if (vCmpG(A, B) < 0) { Q.clear(); R = A; trimG(R); return; }
    if (n & 1) {
        // 低端补一个 0 digit (乘 beta), n+1 变偶数
        GjVec A2(A.size() + 1, 0), B2(B.size() + 1, 0);
        for (size_t i = 0; i < A.size(); i++) A2[i + 1] = A[i];
        for (size_t i = 0; i < B.size(); i++) B2[i + 1] = B[i];
        GjVec Q2, R2;
        div2n1nG(A2, B2, n + 1, Q2, R2);
        Q = Q2;
        if (R2.size() <= 1) R.clear();
        else { R.assign(R2.begin() + 1, R2.end()); trimG(R); }
        return;
    }
    if (n <= BZ_BASE) { knuthRawG(A, B, Q, R); return; }
    size_t m = n / 2;
    GjVec a0 = vBlkG(A, 0, m), a1 = vBlkG(A, m, m);
    GjVec a2 = vBlkG(A, 2 * m, m), a3 = vBlkG(A, 3 * m, m);
    GjVec H = vCatG(vCatG(a3, a2, m), a1, m);
    GjVec Q1, R1, Q2, R2;
    div3n2nG(H, B, m, Q1, R1);
    GjVec M = vCatG(R1, a0, m);
    div3n2nG(M, B, m, Q2, R2);
    Q = vCatG(Q1, Q2, m);
    R = R2;
}


// ---- BZ 零分配版: 所有中间量来自线程复用 arena, 递归中不 new ----
struct BzV { u64 *p; size_t n; };
struct BzA {
    u64 *base; size_t used, cap;
    u64 *alloc(size_t n) {
        if (used + n > cap) throw std::runtime_error("GJBIN: BZ arena overflow");
        u64 *r = base + used; used += n; return r;
    }
};
inline BzV bzTrim(u64 *p, size_t n) { while (n && p[n - 1] == 0) n--; return {p, n}; }
inline int bzCmp(BzV a, BzV b) {
    if (a.n != b.n) return a.n < b.n ? -1 : 1;
    for (size_t i = a.n; i-- > 0;) if (a.p[i] != b.p[i]) return a.p[i] < b.p[i] ? -1 : 1;
    return 0;
}
inline BzV bzBlk(BzV v, size_t off, size_t len, BzA &ar) {
    (void)ar;
    if (off >= v.n) return {nullptr, 0};
    size_t cnt = v.n - off; if (cnt > len) cnt = len;
    u64 *p = v.p + off;
    while (cnt && p[cnt - 1] == 0) cnt--;
    return {p, cnt};
}
inline BzV bzCat(BzV hi, BzV lo, size_t m, BzA &ar) {
    if (!hi.n) return lo;
    size_t sz = m + hi.n; if (lo.n > sz) sz = lo.n;
    u64 *p = ar.alloc(sz);
    if (lo.n) std::memcpy(p, lo.p, lo.n * sizeof(u64));
    if (lo.n < m) std::memset(p + lo.n, 0, (m - lo.n) * sizeof(u64));
    std::memcpy(p + m, hi.p, hi.n * sizeof(u64));
    return bzTrim(p, sz);
}
inline BzV bzCat3(BzV a3, BzV a2, BzV a1, size_t m, BzA &ar) {
    size_t sz = 3 * m;
    u64 *p = ar.alloc(sz);
    std::memset(p, 0, sz * sizeof(u64));
    if (a1.n) std::memcpy(p, a1.p, (a1.n < m ? a1.n : m) * sizeof(u64));
    if (a2.n) std::memcpy(p + m, a2.p, (a2.n < m ? a2.n : m) * sizeof(u64));
    if (a3.n) std::memcpy(p + 2 * m, a3.p, (a3.n < m ? a3.n : m) * sizeof(u64));
    return bzTrim(p, sz);
}
inline BzV bzAdd(BzV a, BzV b, BzA &ar) {
    if (a.n < b.n) std::swap(a, b);
    size_t n = a.n, m = b.n;
    u64 *p = ar.alloc(n + 1);
    u64 c = 0;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (m) c = gjbin_add_n(p, a.p, b.p, m);
    if (n > m) std::memcpy(p + m, a.p + m, (n - m) * sizeof(u64));
#else
    for (size_t i = 0; i < m; i++) {
        u64 s = a.p[i] + b.p[i]; u64 c1 = (s < a.p[i]) ? 1 : 0;
        u64 s2 = s + c; u64 c2 = (s2 < c) ? 1 : 0;
        p[i] = s2; c = c1 | c2;
    }
    if (n > m) std::memcpy(p + m, a.p + m, (n - m) * sizeof(u64));
#endif
    size_t i = m;
    for (; c && i < n; i++) { u64 v = p[i] + c; c = (v < c) ? 1 : 0; p[i] = v; }
    p[n] = c;
    return bzTrim(p, n + 1);
}
inline BzV bzSub(BzV a, BzV b, BzA &ar) { // 要求 a >= b
    size_t n = a.n, m = b.n;
    u64 *p = ar.alloc(n);
    u64 br = 0;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (m) br = gjbin_sub_n(p, a.p, b.p, m);
    if (n > m) std::memcpy(p + m, a.p + m, (n - m) * sizeof(u64));
#else
    for (size_t i = 0; i < m; i++) {
        u64 av = a.p[i], bv = b.p[i];
        u64 t = av - bv; u64 b1 = (av < bv) ? 1 : 0;
        u64 t2 = t - br; u64 b2 = (t < br) ? 1 : 0;
        p[i] = t2; br = b1 | b2;
    }
    if (n > m) std::memcpy(p + m, a.p + m, (n - m) * sizeof(u64));
#endif
    size_t i = m;
    for (; br && i < n; i++) { u64 v = p[i]; p[i] = v - 1; br = (v == 0) ? 1 : 0; }
    return bzTrim(p, n);
}
inline BzV bzMul(BzV a, BzV b, BzA &ar) {
    if (!a.n || !b.n) return {nullptr, 0};
    size_t na = a.n, nb = b.n;
    u64 *p = ar.alloc(na + nb);
    size_t lo = na < nb ? na : nb;
    if (lo < GJBIN_KARA_THRESH) mulRaw(a.p, na, b.p, nb, p);
    else gjmul::mulKara(a.p, na, b.p, nb, p);
    return bzTrim(p, na + nb);
}
inline void bzDec(BzV &v, BzA &ar) {
    size_t i = 0;
    while (i < v.n) { if (v.p[i]) { v.p[i]--; break; } v.p[i] = ~0ULL; i++; }
    v.n = v.n; while (v.n && v.p[v.n - 1] == 0) v.n--;
    (void)ar;
}
inline BzV bzInc(BzV v, BzA &ar) {
    u64 *p = ar.alloc(v.n + 1);
    std::memcpy(p, v.p, v.n * sizeof(u64));
    size_t i = 0;
    while (i < v.n) { p[i]++; if (p[i]) break; i++; }
    if (i == v.n) p[v.n] = 1;
    return bzTrim(p, v.n + 1);
}
// ---- 预逆元 3/2 除法叶子 (Moller-Granlund / GMP sbpi1 思路) ----
inline void gjdiv_umul(u64 &hi, u64 &lo, u64 a, u64 b) {
    u128 p = (u128)a * b; hi = (u64)(p >> 64); lo = (u64)p;
}
inline void gjdiv_addss(u64 &hi, u64 &lo, u64 ah, u64 al, u64 bh, u64 bl) {
    u128 s = (((u128)ah << 64) | al) + (((u128)bh << 64) | bl);
    hi = (u64)(s >> 64); lo = (u64)s;
}
inline void gjdiv_subss(u64 &hi, u64 &lo, u64 ah, u64 al, u64 bh, u64 bl) {
    u128 s = (((u128)ah << 64) | al) - (((u128)bh << 64) | bl);
    hi = (u64)(s >> 64); lo = (u64)s;
}
inline u64 gjdiv_calc_dinv(u64 d1, u64 d0) {
    u64 r2 = (~0ULL) - d1, r1 = (~0ULL) - d0, r0 = ~0ULL;
    u64 rem;
    u64 q = div128by64(r2, r1, d1, rem);
    for (;;) {
        u128 p0 = (u128)q * d0; u64 lo0 = (u64)p0, c0 = (u64)(p0 >> 64);
        u128 p1 = (u128)q * d1 + c0; u64 lo1 = (u64)p1, hi1 = (u64)(p1 >> 64);
        bool le = (hi1 < r2) || (hi1 == r2 && (lo1 < r1 || (lo1 == r1 && lo0 <= r0)));
        if (le) return q;
        q--;
    }
}
inline void gjdiv_udiv3by2(u64 &q, u64 &r1, u64 &r0, u64 n2, u64 n1, u64 n0,
                           u64 d1, u64 d0, u64 dinv) {
    u64 q0; gjdiv_umul(q, q0, n2, dinv);
    gjdiv_addss(q, q0, q, q0, n2, n1);
    r1 = (u64)(n1 - d1 * q);
    gjdiv_subss(r1, r0, r1, n0, d1, d0);
    u64 t1, t0; gjdiv_umul(t1, t0, d0, q);
    gjdiv_subss(r1, r0, r1, r0, t1, t0);
    q++;
    u64 mask = -(u64)(r1 >= q0);
    q += mask;
    gjdiv_addss(r1, r0, r1, r0, mask & d1, mask & d0);
    if (r1 >= d1) {
        if (r1 > d1 || r0 >= d0) { q++; gjdiv_subss(r1, r0, r1, r0, d1, d0); }
    }
}
inline void bzSbpi1Leaf(BzV A, BzV B, BzV &Q, BzV &R, BzA &ar) {
    size_t nn = A.n, dn = B.n;
    u64 *un = ar.alloc(nn + 1);
    std::memcpy(un, A.p, nn * sizeof(u64));
    un[nn] = 0;
    size_t m = nn - dn;
    u64 *qp = ar.alloc(m + 1);
    int qh = 0;
    if (nn >= dn) {
        int c = 0;
        for (size_t i = dn; i-- > 0;) {
            u64 x = un[nn - dn + i], y = B.p[i];
            if (x != y) { c = (x > y) ? 1 : -1; break; }
        }
        if (c >= 0) { qh = 1; gjbin_sub_n(un + m, un + m, B.p, dn); }
    }
    qp[m] = (u64)qh;
    size_t dn2 = dn - 2;
    u64 d1 = B.p[dn - 1], d0 = B.p[dn - 2];
    u64 dinv = gjdiv_calc_dinv(d1, d0);
    u64 *np = un + (nn - 2);
    u64 n1 = np[1];
    for (size_t it = m; it > 0; it--) {
        np--;
        if (n1 == d1 && np[1] == d0) {
            u64 q = ~0ULL;
            (void)gjbin_submul_ret(np - dn2, B.p, dn, q);
            n1 = np[1];
            qp[it - 1] = q;
        } else {
            u64 q, n0;
            gjdiv_udiv3by2(q, n1, n0, n1, np[1], np[0], d1, d0, dinv);
            u64 cy = gjbin_submul_ret(np - dn2, B.p, dn2, q);
            u64 cy1 = (n0 < cy); n0 -= cy;
            cy = (n1 < cy1); n1 -= cy1;
            np[0] = n0;
            if (cy) {
                u64 c = gjbin_add_n(np - dn2, np - dn2, B.p, dn2 + 1);
                n1 += d1 + c;
                q--;
            }
            qp[it - 1] = q;
        }
    }
    np[1] = n1;
    Q = bzTrim(qp, m + 1);
    R = bzTrim(un, dn);
}
inline void bzKnuth(BzV A, BzV B, BzV &Q, BzV &R, BzA &ar) {
    if (bzCmp(A, B) < 0) { Q = {nullptr, 0}; R = A; return; }
    if (B.n >= 3) { bzSbpi1Leaf(A, B, Q, R, ar); return; }
    size_t n = B.n;
    if (n == 1) {
        u64 dv = B.p[0], rem = 0;
        u64 *qp = ar.alloc(A.n);
        for (size_t i = A.n; i-- > 0;) qp[i] = div128by64(rem, A.p[i], dv, rem);
        Q = bzTrim(qp, A.n);
        if (rem) { u64 *rp = ar.alloc(1); rp[0] = rem; R = {rp, 1}; }
        else R = {nullptr, 0};
        return;
    }
    u64 *vn = B.p;
    u64 *un = ar.alloc(A.n + 1);
    std::memcpy(un, A.p, A.n * sizeof(u64));
    un[A.n] = 0;
    size_t mLen = A.n - n;
    u64 *qp = ar.alloc(mLen + 1);
    u64 vTop = vn[n - 1], vNext = vn[n - 2];
    const u128 BASE = ((u128)1) << 64;
    for (size_t jj = mLen + 1; jj-- > 0;) {
        size_t j = jj;
        u128 num = ((u128)un[j + n] << 64) | (u128)un[j + n - 1];
        u128 qhat, rhat;
        if (un[j + n] >= vTop) { qhat = BASE - 1; rhat = num - qhat * (u128)vTop; }
        else { u64 rr; qhat = div128by64(un[j + n], un[j + n - 1], vTop, rr); rhat = rr; }
        while (rhat < BASE && qhat * (u128)vNext > ((rhat << 64) | (u128)un[j + n - 2])) {
            qhat--; rhat += vTop;
        }
        u64 qh = (u64)qhat;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
        u64 borrow = gjbin_submul1u(un + j, vn, n, qh);
        if (borrow) {
            qh--;
            u64 c = gjbin_add_n(un + j, un + j, vn, n);
            un[j + n] += c;
        }
#else
        u64 carry = 0, borrow = 0;
        for (size_t i = 0; i < n; i++) {
            u128 prod = (u128)qh * vn[i] + carry;
            u64 plo = (u64)prod;
            carry = (u64)(prod >> 64);
            u64 ui = un[j + i];
            u64 t = ui - plo; u64 b1 = (ui < plo);
            u64 t2 = t - borrow; u64 b2 = (t < borrow);
            un[j + i] = t2; borrow = b1 | b2;
        }
        u64 ui = un[j + n];
        u64 t = ui - carry; u64 b1 = (ui < carry);
        u64 t2 = t - borrow; u64 b2 = (t < borrow);
        un[j + n] = t2;
        if (b1 | b2) {
            qh--;
            u64 c = 0;
            for (size_t i = 0; i < n; i++) {
                u128 s2 = (u128)un[j + i] + vn[i] + c;
                un[j + i] = (u64)s2; c = (u64)(s2 >> 64);
            }
            un[j + n] += c;
        }
#endif
        qp[j] = qh;
    }
    Q = bzTrim(qp, mLen + 1);
    u64 *rp = ar.alloc(n);
    std::memcpy(rp, un, n * sizeof(u64));
    R = bzTrim(rp, n);
}
inline void bzDiv2n1n(BzV A, BzV B, size_t n, BzV &Q, BzV &R, BzA &ar);
inline void bzDiv3n2n(BzV X, BzV B, size_t m, BzV &Q, BzV &R, BzA &ar) {
    BzV b0 = bzBlk(B, 0, m, ar), b1 = bzBlk(B, m, m, ar);
    BzV x0 = bzBlk(X, 0, m, ar), x1 = bzBlk(X, m, m, ar), x2 = bzBlk(X, 2 * m, m, ar);
    BzV R1;
    if (bzCmp(x2, b1) < 0) {
        BzV top = bzBlk(X, m, 2 * m, ar);
        bzDiv2n1n(top, b1, m, Q, R1, ar);
    } else {
        u64 *qp = ar.alloc(m); for (size_t i = 0; i < m; i++) qp[i] = ~0ULL;
        Q = {qp, m};
        BzV t1 = bzSub(x2, b1, ar);
        R1 = bzAdd(bzCat(t1, x1, m, ar), b1, ar);
    }
    BzV prod = bzMul(Q, b0, ar);
    BzV cur = bzCat(R1, x0, m, ar);
    while (bzCmp(cur, prod) < 0) {
        bzDec(Q, ar);
        cur = bzAdd(cur, B, ar);
    }
    R = bzSub(cur, prod, ar);
    while (bzCmp(R, B) >= 0) {
        Q = bzInc(Q, ar);
        R = bzSub(R, B, ar);
    }
}
inline void bzDiv2n1n(BzV A, BzV B, size_t n, BzV &Q, BzV &R, BzA &ar) {
    if (bzCmp(A, B) < 0) { Q = {nullptr, 0}; R = A; return; }
    if (n <= BZ_BASE) { bzKnuth(A, B, Q, R, ar); return; }
    if (n & 1) {
        u64 *ap = ar.alloc(A.n + 1); ap[0] = 0;
        std::memcpy(ap + 1, A.p, A.n * sizeof(u64));
        u64 *bp = ar.alloc(B.n + 1); bp[0] = 0;
        std::memcpy(bp + 1, B.p, B.n * sizeof(u64));
        BzV Q2, R2;
        bzDiv2n1n({ap, A.n + 1}, {bp, B.n + 1}, n + 1, Q2, R2, ar);
        Q = Q2;
        if (R2.n <= 1) R = {nullptr, 0};
        else {
            u64 *rp = ar.alloc(R2.n - 1);
            std::memcpy(rp, R2.p + 1, (R2.n - 1) * sizeof(u64));
            R = bzTrim(rp, R2.n - 1);
        }
        return;
    }
    size_t m = n / 2;
    BzV a0 = bzBlk(A, 0, m, ar);
    BzV H = bzBlk(A, m, 3 * m, ar);
    BzV Q1, R1, Q2, R2;
    bzDiv3n2n(H, B, m, Q1, R1, ar);
    BzV M = bzCat(R1, a0, m, ar);
    bzDiv3n2n(M, B, m, Q2, R2, ar);
    Q = bzCat(Q1, Q2, m, ar);
    R = R2;
}
// ---- 商专用近似除法 (GMP dcpi1_divappr_q 思路): 递归只对上半做精确除 ----
inline u64 bzSubPad(u64 *dst, const u64 *src, size_t n, size_t sn) {
    u64 br = 0;
    if (sn) { if (sn > n) sn = n; br = gjbin_sub_n(dst, dst, src, sn); }
    size_t i = sn;
    while (br && i < n) { u64 v = dst[i]; dst[i] = v - 1; br = (v == 0) ? 1 : 0; i++; }
    return br;
}
inline u64 bzAddFull(u64 *dst, const u64 *src, size_t n) {
    return n ? gjbin_add_n(dst, dst, src, n) : 0;
}
inline u64 bzDecLimbs(u64 *p, size_t n) {
    for (size_t i = 0; i < n; i++) { if (p[i]) { p[i]--; return 0; } p[i] = ~0ULL; }
    return 1;
}
inline void bzDivApprN(u64 *np, const u64 *dp, size_t n, u64 *qp, u64 &qhOut, BzA &ar) {
    // np[0..2n) 可被原地修改; dp[0..n) 最高 limb 已归一化; qp 得到 n limbs, qhOut 为额外高位
    if (n <= BZ_BASE) {
        (void)ar;
        size_t nn = 2 * n;
        u64 qh = 0;
        int c = 0;
        for (size_t i = n; i-- > 0;) { u64 x = np[n + i], y = dp[i]; if (x != y) { c = (x > y) ? 1 : -1; break; } }
        if (c >= 0) { qh = 1; gjbin_sub_n(np + n, np + n, dp, n); }
        size_t dlen = n - 2;
        const u64 *dptr = dp;
        u64 d1 = dp[n - 1], d0 = dp[n - 2];
        u64 dinv = gjdiv_calc_dinv(d1, d0);
        u64 *npp = np + nn - 2;
        u64 n1 = npp[1];
        long ci = (long)n - (long)(dlen + 2);
        u64 *qpp = qp + n;
        for (; ci >= 0; ci--) {
            npp--;
            if (n1 == d1 && npp[1] == d0) {
                u64 q = ~0ULL;
                gjbin_submul_ret(npp - dlen, dptr, dlen + 2, q);
                n1 = npp[1];
                *--qpp = q;
            } else {
                u64 q, n0;
                gjdiv_udiv3by2(q, n1, n0, n1, npp[1], npp[0], d1, d0, dinv);
                u64 cy = gjbin_submul_ret(npp - dlen, dptr, dlen, q);
                u64 cy1 = (n0 < cy); n0 -= cy;
                cy = (n1 < cy1); n1 -= cy1;
                npp[0] = n0;
                if (cy) {
                    u64 cc = gjbin_add_n(npp - dlen, npp - dlen, dptr, dlen + 1);
                    n1 += d1 + cc;
                    q--;
                }
                *--qpp = q;
            }
        }
        u64 flag = ~0ULL;
        for (size_t it = dlen; it > 0; it--) {
            npp--;
            if (n1 >= (d1 & flag)) {
                u64 q = ~0ULL;
                u64 cy = gjbin_submul_ret(npp - dlen, dptr, dlen + 2, q);
                if (n1 != cy) {
                    if (n1 < (cy & flag)) {
                        q--;
                        gjbin_add_n(npp - dlen, npp - dlen, dptr, dlen + 2);
                    } else flag = 0;
                }
                n1 = npp[1];
                *--qpp = q;
            } else {
                u64 q, n0;
                gjdiv_udiv3by2(q, n1, n0, n1, npp[1], npp[0], d1, d0, dinv);
                u64 cy = gjbin_submul_ret(npp - dlen, dptr, dlen, q);
                u64 cy1 = (n0 < cy); n0 -= cy;
                cy = (n1 < cy1); n1 -= cy1;
                npp[0] = n0;
                if (cy) {
                    u64 cc = gjbin_add_n(npp - dlen, npp - dlen, dptr, dlen + 1);
                    n1 += d1 + cc;
                    q--;
                }
                *--qpp = q;
            }
            dlen--; dptr++;
        }
        npp--;
        if (n1 >= (d1 & flag)) {
            u64 q = ~0ULL;
            u64 cy = gjbin_submul_ret(npp, dptr, 2, q);
            if (n1 != cy) {
                if (n1 < (cy & flag)) {
                    q--;
                    u64 a0 = npp[0], a1 = npp[1];
                    u64 s0 = a0 + dptr[0]; u64 c0 = (s0 < a0);
                    u64 s1 = a1 + dptr[1] + c0;
                    npp[0] = s0; npp[1] = s1;
                } else flag = 0;
            }
            n1 = npp[1];
        } else {
            u64 q, n0;
            gjdiv_udiv3by2(q, n1, n0, n1, npp[1], npp[0], d1, d0, dinv);
            npp[1] = n1; npp[0] = n0;
            *--qpp = q;
        }
        qhOut = qh;
        return;
    }
    size_t lo = n >> 1, hi = n - lo;
    BzV Qh, Rh;
    bzDiv2n1n({np + 2 * lo, 2 * hi}, {(u64*)(dp + lo), hi}, hi, Qh, Rh, ar);
    for (size_t i = 0; i < 2 * hi; i++) np[2 * lo + i] = (i < Rh.n) ? Rh.p[i] : 0;
    for (size_t i = 0; i < hi; i++) qp[lo + i] = (i < Qh.n) ? Qh.p[i] : 0;
    u64 qh = (Qh.n > hi) ? Qh.p[hi] : 0;
    BzV qcore;
    { size_t qn = Qh.n < hi ? Qh.n : hi; while (qn && Qh.p[qn - 1] == 0) qn--; qcore = {Qh.p, qn}; }
    size_t blon = lo; while (blon && dp[blon - 1] == 0) blon--;
    BzV prod = bzMul(qcore, {(u64*)dp, blon}, ar);
    u64 cy = bzSubPad(np + lo, prod.p, n, prod.n);
    if (qh) cy += bzSubPad(np + n, dp, lo, lo);
    while (cy != 0) {
        qh -= bzDecLimbs(qp + lo, hi);
        cy -= bzAddFull(np + lo, dp, n);
    }
    u64 ql = 0;
    bzDivApprN(np + hi, dp + hi, lo, qp, ql, ar);
    if (ql != 0) { for (size_t i = 0; i < lo; i++) qp[i] = ~0ULL; }
    qhOut = qh;
}
inline GjVec &bzArenaVec();
// 仅商: 输入 trimmed a,b; 返回 q; 多算一位“保护 limb”吸收近似 +1 误差
inline bool divVecApproxRaw(const u64 *ap, size_t na, const u64 *bp, size_t nb, GjVec &q) {

    if (na < nb || nb < 3 || na > 2 * nb) return false;
    unsigned s = (unsigned)clz64(bp[nb - 1]);
    size_t n = nb;
    size_t naN = na;
    if (s && ((ap[na - 1] >> (64 - s)) != 0)) naN++;
    if (naN > 2 * n) return false;
    GjVec &buf = bzArenaVec();
    size_t need = 4096 * n + 65536;
    if (buf.size() < need) buf.resize(need, 0);
    BzA ar; ar.base = buf.data(); ar.used = 0; ar.cap = buf.size();
    const u64 *bpn = bp;
    if (s) {
        u64 *bn = ar.alloc(n);
        u64 carry = 0;
        for (size_t i = 0; i < n; i++) { u64 v = bpn[i]; bn[i] = (v << s) | carry; carry = v >> (64 - s); }
        bpn = bn;
    }
    // 归一化 A 的第 i 个 limb（按需拼接，不整体拷贝）
    auto getA = [&](size_t i) -> u64 {
        if (i >= naN || i >= na + 1) return 0;
        if (i > na) return 0;
        if (s == 0) return (i < na) ? ap[i] : 0;
        u64 lo = (i < na) ? (ap[i] << s) : 0;
        u64 hi = (i && i - 1 < na) ? (ap[i - 1] >> (64 - s)) : 0;
        return lo | hi;
    };
    // A_shift = A * B0 (左移一个 limb); 高段 Ah = limbs [n..2n] (n+1 limbs) 除以 B 得 qtop(1 limb)+Rh
    u64 *Ah = ar.alloc(n + 1);
    for (size_t i = 0; i <= n; i++) Ah[i] = getA(n - 1 + i);
    BzV Qtop, Rh;
    size_t ahN = n + 1; while (ahN && Ah[ahN - 1] == 0) ahN--;
    if (ahN < n) return false;
    bzSbpi1Leaf({Ah, ahN}, {(u64*)bpn, n}, Qtop, Rh, ar);
    if (Qtop.n > 1) return false;
    u64 qtop = Qtop.n ? Qtop.p[0] : 0;
    // R = Rh * B^n + (A<<limb 的低 n limbs)
    u64 *R = ar.alloc(2 * n);
    R[0] = 0;
    for (size_t i = 1; i < n; i++) R[i] = getA(i - 1);
    for (size_t i = 0; i < n; i++) R[n + i] = (i < Rh.n) ? Rh.p[i] : 0;
    u64 *Qlow = ar.alloc(n);
    u64 qh = 0;
    bzDivApprN(R, bpn, n, Qlow, qh, ar);
    if (qh != 0) return false;
    u64 guard = Qlow[0];
    if (guard == 0) return false;
    q.resize(n);
    for (size_t i = 0; i + 1 < n; i++) q[i] = Qlow[i + 1];
    q[n - 1] = qtop;
    while (!q.empty() && q.back() == 0) q.pop_back();
    return true;
}
inline bool divVecApprox(const GjVec &a, const GjVec &b, GjVec &q) {
    if (b.size() <= 48 || b.empty() || a.empty()) return false;
    return divVecApproxRaw(a.data(), a.size(), b.data(), b.size(), q);
}
inline GjVec &bzArenaVec() {
    static thread_local GjVec v;
    return v;
}
inline void bzDivmodStream(const GjVec &aN, const GjVec &bN, unsigned s,
                           GjVec *qpOut, GjVec &rOut, bool wantQ) {
    size_t n = bN.size(), na = aN.size();
    size_t need = 256 * n + 4096;
    GjVec &buf = bzArenaVec();
    if (buf.size() < need) buf.resize(need, 0);
    BzA ar; ar.base = buf.data(); ar.used = 0; ar.cap = buf.size();
    GjVec Qp;
    if (wantQ) Qp.assign(na + 1, 0);
    GjVec Rhold;
    size_t full = na / n;
    size_t rem = na - full * n;
    size_t ci = full;
    if (rem) {
        // 最高位不足一个 B 长度：直接作为初始余数
        Rhold.assign(aN.begin() + full * n, aN.end());
        while (!Rhold.empty() && Rhold.back() == 0) Rhold.pop_back();
    } else if (full) {
        size_t off = (full - 1) * n;
        BzV chunk{(u64*)aN.data() + off, n};
        while (chunk.n && chunk.p[chunk.n - 1] == 0) chunk.n--;
        int cmpTop = bzCmp(chunk, {(u64*)bN.data(), n});
        if (cmpTop < 0) {
            Rhold.assign(chunk.p, chunk.p + chunk.n);
            ci = full - 1;
        } else {
            Rhold.assign(aN.begin() + off, aN.begin() + off + n);
            if (cmpTop > 0) gjbin_sub_n(Rhold.data(), Rhold.data(), bN.data(), n);
            else Rhold.clear();
            while (!Rhold.empty() && Rhold.back() == 0) Rhold.pop_back();
            if (wantQ) Qp[off] = 1;
            ci = full - 1;
        }
    }
    for (; ci-- > 0;) {
        size_t off = ci * n;
        ar.used = 0;
        BzV R{Rhold.empty() ? nullptr : Rhold.data(), Rhold.size()};
        BzV chunk = bzBlk({(u64*)aN.data(), aN.size()}, off, n, ar);
        BzV X = bzCat(R, chunk, n, ar);
        BzV Qi, Ri;
        bzDiv2n1n(X, {(u64*)bN.data(), n}, n, Qi, Ri, ar);
        if (wantQ && Qi.n) std::memcpy(Qp.data() + off, Qi.p, Qi.n * sizeof(u64));
        Rhold.assign(Ri.p, Ri.p + Ri.n);
    }
    if (wantQ) {
        while (!Qp.empty() && Qp.back() == 0) Qp.pop_back();
        qpOut->swap(Qp);
    }
    size_t Rn = Rhold.size();
    if (s == 0) rOut.swap(Rhold);
    else {
        rOut.assign(Rn, 0);
        for (size_t i = 0; i < Rn; i++) {
            u64 lo = Rhold[i] >> s;
            u64 hi = (i + 1 < Rn) ? (Rhold[i + 1] << (64 - s)) : 0;
            rOut[i] = lo | hi;
        }
        while (!rOut.empty() && rOut.back() == 0) rOut.pop_back();
    }
}
// 顶层: a, b 任意 trimmed 向量; 返回 q、r (trimmed)
inline void divmodVecG(const GjVec &a, const GjVec &b,
                       GjVec &q, GjVec &r) {
    if (b.empty()) throw std::runtime_error("GJBIN: division by zero");
    if (vCmpG(a, b) < 0) { q.clear(); r = a; trimG(r); return; }
    unsigned s = (unsigned)clz64(b.back());
    GjVec bNtmp;
    const GjVec &bN = s ? (bNtmp = shlVG(b, s)) : b;
    size_t n = bN.size();
    if (n <= BZ_BASE) {
        GjVec aNtmp;
        const GjVec &aN = s ? (aNtmp = shlVG(a, s)) : a;
        GjVec R;
        {
            GjVec &buf = bzArenaVec();
            size_t need = 64 * n + 4096;
            if (buf.size() < need) buf.resize(need, 0);
            BzA ar; ar.base = buf.data(); ar.used = 0; ar.cap = buf.size();
            BzV Qb, Rb;
            bzKnuth({(u64*)aN.data(), aN.size()}, {(u64*)bN.data(), bN.size()}, Qb, Rb, ar);
            if (Qb.n) q.assign(Qb.p, Qb.p + Qb.n); else q.clear();
            if (Rb.n) R.assign(Rb.p, Rb.p + Rb.n); else R.clear();
        }
        r = s ? shrVG(R, s) : R;
        return;
    }
    GjVec aNtmp;
    const GjVec &aN = s ? (aNtmp = shlVG(a, s)) : a;
    bzDivmodStream(aN, bN, s, &q, r, true);
}
inline void modVecExactG(const GjVec &a, const GjVec &b, GjVec &r) {
    if (b.empty()) throw std::runtime_error("GJBIN: division by zero");
    if (vCmpG(a, b) < 0) { r = a; trimG(r); return; }
    unsigned s = (unsigned)clz64(b.back());
    GjVec bNtmp;
    const GjVec &bN = s ? (bNtmp = shlVG(b, s)) : b;
    size_t n = bN.size();
    if (n <= BZ_BASE) {
        GjVec aNtmp;
        const GjVec &aN = s ? (aNtmp = shlVG(a, s)) : a;
        GjVec R;
        {
            GjVec &buf = bzArenaVec();
            size_t need = 64 * n + 4096;
            if (buf.size() < need) buf.resize(need, 0);
            BzA ar; ar.base = buf.data(); ar.used = 0; ar.cap = buf.size();
            BzV Qb, Rb;
            bzKnuth({(u64*)aN.data(), aN.size()}, {(u64*)bN.data(), bN.size()}, Qb, Rb, ar);
            if (Rb.n) R.assign(Rb.p, Rb.p + Rb.n); else R.clear();
        }
        r = s ? shrVG(R, s) : R;
        return;
    }
    GjVec aNtmp;
    const GjVec &aN = s ? (aNtmp = shlVG(a, s)) : a;
    GjVec dummy;
    bzDivmodStream(aN, bN, s, nullptr, r, false);
}
// 小除数（nb <= BZ_BASE）裸指针精确除法：归一化与商余都放在线程 arena，
// 不走 GjVec 的 Av/Bv 拷贝与多次分配；返回的 Q/R 指向 arena（有效至下次 arena 调用）。
inline void divmodRawBzG(const u64 *A, size_t na, const u64 *B, size_t nb, BzV &Q, BzV &R) {
    while (na && A[na - 1] == 0) na--;
    while (nb && B[nb - 1] == 0) nb--;
    if (!nb) throw std::runtime_error("GJBIN: division by zero");
    bool lt = (na < nb);
    if (na == nb) {
        int c = 0;
        for (size_t i = na; i-- > 0;) if (A[i] != B[i]) { c = (A[i] < B[i]) ? -1 : 1; break; }
        lt = c < 0;
    }
    GjVec &buf = bzArenaVec();
    if (lt) {
        Q = {nullptr, 0};
        size_t need = na + 16;
        if (buf.size() < need) buf.resize(need, 0);
        u64 *rp = buf.data();
        if (na) std::memcpy(rp, A, na * sizeof(u64));
        R = {rp, na};
        return;
    }
    unsigned s = (unsigned)clz64(B[nb - 1]);
    size_t need = 64 * nb + na + 4096;
    if (buf.size() < need) buf.resize(need, 0);
    BzA ar; ar.base = buf.data(); ar.used = 0; ar.cap = buf.size();
    u64 *bn;
    if (s) {
        bn = ar.alloc(nb);
        u64 carry = 0;
        for (size_t i = 0; i < nb; i++) { u64 v = B[i]; bn[i] = (v << s) | carry; carry = v >> (64 - s); }
    } else bn = (u64*)B;
    u64 *an;
    if (s) {
        an = ar.alloc(na);
        u64 carry = 0;
        for (size_t i = 0; i < na; i++) { u64 v = A[i]; an[i] = (v << s) | carry; carry = v >> (64 - s); }
        if (carry) { u64 *an2 = ar.alloc(na + 1); std::memcpy(an2, an, na * sizeof(u64)); an2[na] = carry; an = an2; na++; }
    } else an = (u64*)A;
    BzV Qb, Rb;
    bzKnuth({an, na}, {bn, nb}, Qb, Rb, ar);
    Q = Qb;
    if (s && Rb.n) {
        u64 *rp = ar.alloc(Rb.n);
        for (size_t i = 0; i < Rb.n; i++) {
            u64 lo = Rb.p[i] >> s;
            u64 hi = (i + 1 < Rb.n) ? (Rb.p[i + 1] << (64 - s)) : 0;
            rp[i] = lo | hi;
        }
        size_t rn = Rb.n;
        while (rn && rp[rn - 1] == 0) rn--;
        R = {rp, rn};
    } else R = Rb;
}
} // namespace gjdiv

inline void divmodAbs(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    if (b.d.size() >= GJBIN_DIV_DC_MIN && a.d.size() >= b.d.size()) {
        gjdiv::divmodVecG(a.d, b.d, q.d, r.d);
        q.neg = false; r.neg = false;
        q.norm(); r.norm();
        return;
    }
    divmodAbsKnuth(a, b, q, r);
}
inline void divmod(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    bool na = a.isNeg(), nb = b.isNeg();
    if (!na && !nb) { divmodAbs(a, b, q, r); q.neg = false; r.neg = false; return; }
    BigInt aa = absVal(a), bb = absVal(b);
    divmodAbs(aa, bb, q, r);
    q.neg = (na != nb) && !q.isZero();
    r.neg = na && !r.isZero();
}
inline BigInt div(const BigInt &a, const BigInt &b) {
    if (!a.neg && !b.neg && !b.d.empty() && b.d.size() > 48 &&
        a.d.size() >= b.d.size() && a.d.size() <= 2 * b.d.size()) {
        BigInt q;
        if (gjdiv::divVecApprox(a.d, b.d, q.d)) { q.neg = false; q.norm(); return q; }
    }
    BigInt q, r; divmod(a, b, q, r); return q;
}
inline BigInt mod(const BigInt &a, const BigInt &b) {
    if (!a.neg && !b.neg && !b.d.empty() && b.d.size() > 48 && a.d.size() >= b.d.size()) {
        BigInt r;
        gjdiv::modVecExactG(a.d, b.d, r.d);
        r.neg = false; r.norm(); return r;
    }
    BigInt q, r; divmod(a, b, q, r); return r;
}
inline BigInt modPos(const BigInt &a, const BigInt &m) {
    if (!a.neg && cmpAbs(a, m) < 0) return a;   // 已在 [0, m) 内, 免一次除法
    BigInt r = mod(a, m);
    if (r.isNeg()) r = add(r, m);
    return r;
}

// ------------------------------------------------------------
//  toDec: 分治进制转换 (base 10^18 块, 递归二分裂)
//    P[k] = (10^18)^(2^k), 静态缓存; x = q*P[k-1] + r 递归展开。
//    小规模直接反复 divmodSmall。
// ------------------------------------------------------------
namespace gjdec {
const u64 DECCH = 1000000000000000000ULL;

struct PowCache {
    std::mutex mu;
    std::deque<BigInt> v;                 // deque: push_back 不使已有元素引用失效
    PowCache() { v.push_back(BigInt(DECCH)); }
};
inline const BigInt &pow18(int k) {
    static PowCache c;
    std::lock_guard<std::mutex> lk(c.mu);
    while ((int)c.v.size() <= k) {
        const BigInt &last = c.v.back();
        c.v.push_back(mulAbs(last, last));
    }
    return c.v[k];
}
// 分治解析: ch 为 2^k 个 18 位块 (低位在前, 不足高位补 0)
inline BigInt parseRecArr(const u64 *ch, int k) {
#ifndef GJBIN_PARSE_LEAF
#define GJBIN_PARSE_LEAF 5
#endif
    if (k <= GJBIN_PARSE_LEAF) {
        BigInt r;
        size_t n = (size_t)1 << k;
        for (size_t i = n; i-- > 0;) {
            r.mulSmallInPlace(DECCH);
            r.addSmallInPlace(ch[i]);
        }
        return r;
    }
    size_t half = (size_t)1 << (k - 1);
    BigInt lo = parseRecArr(ch, k - 1);
    BigInt hi = parseRecArr(ch + half, k - 1);
    if (hi.isZero()) return lo;
    return add(mulAbs(hi, pow18(k - 1)), lo);
}
inline void rec(const BigInt &x, int k, GjVec &out) {
#ifndef GJBIN_DEC_LEAF
#define GJBIN_DEC_LEAF 32
#endif
    if (k <= 3 || x.d.size() <= GJBIN_DEC_LEAF) {
        size_t need = (size_t)1 << k;
        GjVec cur(x.d.begin(), x.d.end());
        size_t got = 0;
        while (got < need && !cur.empty()) {
            u64 r = 0;
            for (size_t i = cur.size(); i-- > 0;)
                cur[i] = div128by64(r, cur[i], DECCH, r);
            while (!cur.empty() && cur.back() == 0) cur.pop_back();
            out.push_back(r);
            got++;
        }
        out.insert(out.end(), need - got, 0);
        return;
    }
    int kh = k - 1;
    const BigInt &pw = pow18(kh);
    BigInt q, r;
    divmodAbs(x, pw, q, r);        // x = q*pw + r, r 是低位
    rec(r, kh, out);
    rec(q, kh, out);
}
} // namespace gjdec

inline std::string BigInt::toDec() const {
    if (d.empty()) return "0";
    GjVec parts;
    size_t bits = bitLength();
    if (bits <= 4096) {
        GjVec cur(d.begin(), d.end());
        while (!cur.empty()) {
            u64 rem = 0;
            for (size_t i = cur.size(); i-- > 0;)
                cur[i] = div128by64(rem, cur[i], gjdec::DECCH, rem);
            while (!cur.empty() && cur.back() == 0) cur.pop_back();
            parts.push_back(rem);
        }
        if (parts.empty()) parts.push_back(0);
    } else {
        size_t digits = (bits * 30103ULL) / 100000ULL + 1;   // 十进制位数上界
        size_t chunks = digits / 18 + 2;
        int k = 0;
        while (((size_t)1 << k) < chunks) k++;
        BigInt mag; mag.d = d; mag.neg = false;
        gjdec::rec(mag, k, parts);
        while (parts.size() > 1 && parts.back() == 0) parts.pop_back();
        if (parts.empty()) parts.push_back(0);
    }
    u64 top = parts.back();
    size_t topDigits = 1;
    for (u64 t = top; t >= 10; t /= 10) topDigits++;
    size_t total = (neg ? 1 : 0) + topDigits + 18 * (parts.size() - 1);
    std::string out;
    out.resize(total);
    size_t pos = total;
    for (size_t i = 0; i + 1 < parts.size(); i++) {
        u64 v = parts[i];
        for (int j = 0; j < 18; j++) { out[--pos] = (char)('0' + (v % 10)); v /= 10; }
    }
    for (size_t j = 0; j < topDigits; j++) { out[--pos] = (char)('0' + (top % 10)); top /= 10; }
    if (neg) out[0] = '-';
    return out;
}

// ------------------------------------------------------------
//  二进制 GCD / 扩展 GCD / 模逆
// ------------------------------------------------------------
inline BigInt gcdBinary(const BigInt &a, const BigInt &b) {
    BigInt u = absVal(a), v = absVal(b);
    if (u.isZero()) return v;
    if (v.isZero()) return u;
    size_t cap = (u.d.size() > v.d.size() ? u.d.size() : v.d.size()) + 2;
    u.d.reserve(cap); v.d.reserve(cap);
    u64 tzU = u.ctz(), tzV = v.ctz();
    u64 shift = tzU < tzV ? tzU : tzV;
    u.shrBitsInPlace((size_t)tzU);
    v.shrBitsInPlace((size_t)tzV);
    while (!v.isZero()) {
        if (cmpAbs(u, v) > 0) std::swap(u, v);
        v.subAbsInPlace(u);
        if (!v.isZero()) v.shrBitsInPlace((size_t)v.ctz());
    }
    if (shift) u.shlBitsInPlace((size_t)shift);
    return u;
}
inline BigInt gcdLehmer(const BigInt &a, const BigInt &b);   // 定义见 egcdLehmer 之后
inline BigInt gcd(const BigInt &a, const BigInt &b) {
    if (a.d.size() >= 3 && b.d.size() >= 2) {       // 大数走 Lehmer 批量(只带 X/Y 两行)
        BigInt A = absVal(a), B = absVal(b);
        if (A.isZero()) return B;
        if (B.isZero()) return A;
        return gcdLehmer(A, B);
    }
    return gcdBinary(a, b);
}

// ---------------------------------------------------------------------------
// Lehmer 批量欧几里得
//   用最高 128 位近似跑一串欧几里得步，把商累积成 2x2 小矩阵（i64 内），
//   再一次性把矩阵作用到大数上。1024 位输入下，成百次大数减法被压成二十来次矩阵乘法。
// ---------------------------------------------------------------------------
namespace leh {

inline size_t bitCount(const GjVec &v) {
    size_t n = v.size();
    if (!n) return 0;
    return (n - 1) * 64 + (size_t)(64 - clz64(v[n - 1]));
}

inline void trimV(GjVec &v) { while (!v.empty() && v.back() == 0) v.pop_back(); }

struct SNum {
    GjVec a;
    bool neg;
    SNum() : neg(false) {}
    void clear() { a.clear(); neg = false; }
    bool isZero() const { return a.empty(); }
};

inline void setFromBig(SNum &s, const BigInt &b) {
    s.a.assign(b.d.begin(), b.d.end());
    trimV(s.a);
    s.neg = b.neg && !s.a.empty();
}

inline BigInt toBig(const SNum &s) {
    BigInt r;
    r.d = s.a;
    r.neg = s.neg && !s.a.empty();
    return r;
}

// out = in * c（c 无符号）
inline void magMul(GjVec &out, const GjVec &in, u64 c) {
    if (c == 0 || in.empty()) { out.clear(); return; }
    out.resize(in.size() + 1);
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    u64 carry = gjbin_mul_1(out.data(), in.data(), in.size(), c);
#else
    u64 carry = 0;
    for (size_t i = 0; i < in.size(); i++) {
        u128 p = (u128)in[i] * c + carry;
        out[i] = (u64)p;
        carry = (u64)(p >> 64);
    }
#endif
    out[in.size()] = carry;
    trimV(out);
}

inline void magAdd(GjVec &out, const GjVec &in) {
    if (out.size() < in.size()) out.resize(in.size(), 0);
    size_t n = in.size();
    u64 carry = 0;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (n) carry = gjbin_add_n(out.data(), out.data(), in.data(), n);
#else
    for (size_t i = 0; i < n; i++) {
        u64 s = out[i] + in[i];
        u64 c1 = (s < in[i]) ? 1u : 0u;
        u64 s2 = s + carry;
        u64 c2 = (s2 < carry) ? 1u : 0u;
        out[i] = s2;
        carry = c1 | c2;
    }
#endif
    size_t i = n;
    for (; carry && i < out.size(); i++) { u64 s = out[i] + carry; carry = (s < carry) ? 1u : 0u; out[i] = s; }
    if (carry) out.push_back(carry);
}

// out -= in；返回是否借位（out < in）
inline bool magSub(GjVec &out, const GjVec &in) {
    size_t n = in.size();
    if (n > out.size()) { trimV(out); return true; }
    u64 borrow = 0;
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32)
    if (n) borrow = gjbin_sub_n(out.data(), out.data(), in.data(), n);
#else
    for (size_t i = 0; i < n; i++) {
        u64 t = out[i];
        u64 lo = in[i];
        u64 d = t - lo;
        u64 b1 = (t < lo) ? 1u : 0u;
        u64 d2 = d - borrow;
        u64 b2 = (d < borrow) ? 1u : 0u;
        out[i] = d2;
        borrow = b1 | b2;
    }
#endif
    size_t i = n;
    for (; borrow && i < out.size(); i++) { u64 t = out[i]; out[i] = t - borrow; borrow = (t < borrow) ? 1u : 0u; }
    trimV(out);
    return borrow != 0;
}

inline int magCmp(const GjVec &x, const GjVec &y) {
    if (x.size() != y.size()) return x.size() < y.size() ? -1 : 1;
    for (size_t i = x.size(); i-- > 0;) if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
    return 0;
}

// x ← c1*x + c2*y（带符号；t1/t2/t3 为暂存，避免每次分配）
inline void combine(SNum &x, i64 c1, const SNum &y, i64 c2,
                    GjVec &t1, GjVec &t2, GjVec &t3) {
    bool s1 = (c1 < 0) ^ x.neg;
    bool s2 = (c2 < 0) ^ y.neg;
    u64 a1 = (u64)(c1 < 0 ? -c1 : c1);
    u64 a2 = (u64)(c2 < 0 ? -c2 : c2);
    magMul(t1, x.a, a1);
    magMul(t2, y.a, a2);
    bool neg;
    if (s1 == s2) {
        magAdd(t1, t2);
        neg = s1;
    } else {
        int c = magCmp(t1, t2);
        if (c >= 0) {
            magSub(t1, t2);
            neg = s1;
        } else {
            t3.swap(t1);
            t1.swap(t2);
            magSub(t1, t3);
            neg = s2;
        }
    }
    if (t1.empty()) neg = false;
    x.a.swap(t1);
    x.neg = neg;
    if (x.a.empty()) x.neg = false;
}
inline void combineTo(SNum &out, const SNum &x, i64 c1, const SNum &y, i64 c2,
                      GjVec &t1, GjVec &t2, GjVec &t3) {
    bool s1 = (c1 < 0) ^ x.neg;
    bool s2 = (c2 < 0) ^ y.neg;
    u64 a1 = (u64)(c1 < 0 ? -c1 : c1);
    u64 a2 = (u64)(c2 < 0 ? -c2 : c2);
    magMul(t1, x.a, a1);
    magMul(t2, y.a, a2);
    bool neg;
    if (s1 == s2) {
        magAdd(t1, t2);
        neg = s1;
    } else {
        int c = magCmp(t1, t2);
        if (c >= 0) { magSub(t1, t2); neg = s1; }
        else { t3.swap(t1); t1.swap(t2); magSub(t1, t3); neg = s2; }
    }
    if (t1.empty()) neg = false;
    out.a.swap(t1);
    out.neg = neg;
    if (out.a.empty()) out.neg = false;
}

// 取 floor(v / 2^s) 的低 128 位
inline u128 extract128(const GjVec &v, size_t s) {
    size_t wi = s >> 6, sh = s & 63;
    u64 lo = (wi < v.size()) ? v[wi] : 0;
    u64 mid = (wi + 1 < v.size()) ? v[wi + 1] : 0;
    u64 hi = (wi + 2 < v.size()) ? v[wi + 2] : 0;
    u64 lo2, hi2;
    if (sh == 0) { lo2 = lo; hi2 = mid; }
    else {
        lo2 = (lo >> sh) | (mid << (64 - sh));
        hi2 = (mid >> sh) | (hi << (64 - sh));
    }
    return ((u128)hi2 << 64) | lo2;
}

} // namespace leh

// a、b 均为正数；返回 g = gcd(a,b)，并给出 a*x + b*y = g
template<bool WANTY>
inline BigInt egcdLehmerT(const BigInt &a, const BigInt &b, BigInt &xOut, BigInt &yOut) {
    using namespace leh;
    SNum X, Y, r0a, r0b, r1a, r1b;
    setFromBig(X, a);
    setFromBig(Y, b);
    r0a.a.assign(1, 1);            // x = 1*a + 0*b
    r1b.a.assign(1, 1);            // y = 0*a + 1*b
    if (magCmp(X.a, Y.a) < 0) {                  // 保证 X >= Y，商恒 >= 1
        X.a.swap(Y.a); { bool t = X.neg; X.neg = Y.neg; Y.neg = t; }
        r0a.a.swap(r1a.a); { bool t = r0a.neg; r0a.neg = r1a.neg; r1a.neg = t; }
        if (WANTY) { r0b.a.swap(r1b.a); { bool t = r0b.neg; r0b.neg = r1b.neg; r1b.neg = t; } }
    }

    // 一次真正的大数除法步：(X,Y) → (Y, X mod Y)，系数同步
    auto plainStep = [&]() {
        BigInt BX = toBig(X), BY = toBig(Y);
        BigInt Q, R;
        divmod(BX, BY, Q, R);
        BigInt n0a = toBig(r1a);
        BigInt n1a = sub(toBig(r0a), mul(Q, toBig(r1a)));
        setFromBig(r0a, n0a);
        setFromBig(r1a, n1a);
        if (WANTY) {
            BigInt n0b = toBig(r1b);
            BigInt n1b = sub(toBig(r0b), mul(Q, toBig(r1b)));
            setFromBig(r0b, n0b);
            setFromBig(r1b, n1b);
        }
        X.a.swap(Y.a); X.neg = Y.neg;
        Y.a.assign(R.d.begin(), R.d.end());
        Y.neg = false;
    };
    GjVec t1, t2, t3;
    t1.reserve(80); t2.reserve(80); t3.reserve(80);
    SNum nX, nY, o0, o1, o2, o3;                   // 双缓冲，批次内零分配零整块拷贝
    nX.a.reserve(80); nY.a.reserve(80);
    o0.a.reserve(80); o1.a.reserve(80); o2.a.reserve(80); o3.a.reserve(80);

    size_t guard = 0;
    for (;;) {
        if (Y.isZero()) break;
#ifdef GJBIN_LEH_CHECK
        {
            BigInt chk = add(mul(a, toBig(r0a)), mul(b, toBig(r0b)));
            if (cmp(chk, toBig(X)) != 0) {
                BigInt d = sub(chk, toBig(X)); BigInt e = sub(toBig(X), chk);
                BigInt dd = d.isNeg() ? e : d;
                printf("LEH INVARIANT BREAK guard=%d bx=%d by=%d deltaBits=%d\n", (int)guard,
                       (int)bitCount(X.a), (int)bitCount(Y.a), (int)dd.bitLength());
                printf("   X=%s\n   chk=%s\n", toBig(X).toHex().substr(0, 24).c_str(),
                       chk.toHex().substr(0, 24).c_str());
                BigInt cy = add(mul(a, toBig(r1a)), mul(b, toBig(r1b)));
                printf("   Yrow ok=%d\n", cmp(cy, toBig(Y)) == 0);
            }
            if (Y.neg || X.neg) printf("LEH NEGATIVE guard=%d\n", (int)guard);
        }
#endif
        if (++guard > 200000) break;                    // 死循环保险

        size_t by = bitCount(Y.a), bx = bitCount(X.a);
        size_t s = (bx > 128) ? (bx - 128) : 0;      // 窗口对齐 X 的高 128 位

        // 近似窗口盖不住 Y、或尺寸差太大：走一次真的大数除法步
        bool needPlain = (by <= s) || (bx < by);
        if (needPlain) {
            plainStep();
            continue;
        }

        u128 Xh = extract128(X.a, s), Yh = extract128(Y.a, s);
#ifdef GJBIN_LEH_NOBATCH
        Xh = 0; Yh = 0;
#endif
        i64 m00 = 1, m01 = 0, m10 = 0, m11 = 1;
        int steps = 0;
        while (Yh != 0) {
            if (Yh > Xh) break;
            u64 q;
            u128 R;
            if (Xh < (Yh << 1)) {
                q = 1;
                R = Xh - Yh;
            } else {
                if ((Xh >> 64) >= Yh) break;            // 商超出 64 位
                q = div128Fast(Xh, Yh);
                R = Xh - (u128)q * Yh;
                if (q == 0) break;
                if (s != 0 && R < (u128)q * 16) break; // 余数太小，近似不可信
            }
            __int128 t10 = (__int128)m00 - (__int128)q * (__int128)m10;
            __int128 t11 = (__int128)m01 - (__int128)q * (__int128)m11;
            const __int128 lim = (__int128)4000000000000000000LL;
            if (t10 > lim || t10 < -lim || t11 > lim || t11 < -lim) break;
            m00 = m10; m01 = m11;
            m10 = (i64)t10; m11 = (i64)t11;
            Xh = Yh; Yh = R;
            if (++steps >= 96) break;
        }

        if (steps == 0) {
            plainStep();
            continue;
        }


        combineTo(nX, X, m00, Y, m01, t1, t2, t3);
        combineTo(nY, X, m10, Y, m11, t1, t2, t3);
        if (nX.neg || nY.neg) {                       // 近似失效兜底
            plainStep();
            continue;
        }

        combineTo(o0, r0a, m00, r1a, m01, t1, t2, t3);
        combineTo(o2, r1a, m11, r0a, m10, t1, t2, t3);
        r0a.a.swap(o0.a); r0a.neg = o0.neg;
        r1a.a.swap(o2.a); r1a.neg = o2.neg;
        if (WANTY) {
            combineTo(o1, r0b, m00, r1b, m01, t1, t2, t3);
            combineTo(o3, r1b, m11, r0b, m10, t1, t2, t3);
            r0b.a.swap(o1.a); r0b.neg = o1.neg;
            r1b.a.swap(o3.a); r1b.neg = o3.neg;
        }
        X.a.swap(nX.a); X.neg = nX.neg;
        Y.a.swap(nY.a); Y.neg = nY.neg;
    }
    xOut = toBig(r0a);
    if (WANTY) yOut = toBig(r0b); else yOut = BigInt();
    return toBig(X);
}
inline BigInt egcdLehmer(const BigInt &a, const BigInt &b, BigInt &xOut, BigInt &yOut) {
    return egcdLehmerT<true>(a, b, xOut, yOut);
}
// 仅求 x 系数 (模逆用), 跳过 b 侧两行系数, 系数运算量约减半
inline BigInt egcdLehmerX(const BigInt &a, const BigInt &b, BigInt &xOut) {
    BigInt dummy;
    return egcdLehmerT<false>(a, b, xOut, dummy);
}
// 只求 gcd 的 Lehmer 批量版: 不维护系数行, 每批只对大数做 2 次 combine
inline BigInt gcdLehmer(const BigInt &a, const BigInt &b) {
    using namespace leh;
    SNum X, Y;
    setFromBig(X, a); setFromBig(Y, b);
    if (X.isZero()) { BigInt r = toBig(Y); r.neg = false; return r; }
    if (Y.isZero()) { BigInt r = toBig(X); r.neg = false; return r; }
    if (magCmp(X.a, Y.a) < 0) X.a.swap(Y.a);
    GjVec t1, t2, t3;
    t1.reserve(80); t2.reserve(80); t3.reserve(80);
    SNum nX, nY;
    nX.a.reserve(80); nY.a.reserve(80);
    for (;;) {
        if (Y.isZero()) break;
        size_t by = bitCount(Y.a), bx = bitCount(X.a);
        size_t s = (bx > 128) ? (bx - 128) : 0;
        if (by <= s || bx < by) {                        // 真除法步
            BigInt BX = toBig(X), BY = toBig(Y), Q, R;
            divmod(BX, BY, Q, R);
            X.a.swap(Y.a);
            Y.a.assign(R.d.begin(), R.d.end());
            continue;
        }
        u128 Xh = extract128(X.a, s), Yh = extract128(Y.a, s);
        i64 m00 = 1, m01 = 0, m10 = 0, m11 = 1;
        int steps = 0;
        while (Yh != 0) {
            if (Yh > Xh) break;
            u64 q;
            u128 R;
            if (Xh < (Yh << 1)) {
                q = 1;
                R = Xh - Yh;
            } else {
                if ((Xh >> 64) >= Yh) break;
                q = div128Fast(Xh, Yh);
                R = Xh - (u128)q * Yh;
                if (q == 0) break;
                if (s != 0 && R < (u128)q * 16) break;
            }
            __int128 t10 = (__int128)m00 - (__int128)q * (__int128)m10;
            __int128 t11 = (__int128)m01 - (__int128)q * (__int128)m11;
            const __int128 lim = (__int128)4000000000000000000LL;
            if (t10 > lim || t10 < -lim || t11 > lim || t11 < -lim) break;
            m00 = m10; m01 = m11;
            m10 = (i64)t10; m11 = (i64)t11;
            Xh = Yh; Yh = R;
            if (++steps >= 96) break;
        }
        if (steps == 0) {                                // 退化: 真除法一步
            BigInt BX = toBig(X), BY = toBig(Y), Q, R;
            divmod(BX, BY, Q, R);
            X.a.swap(Y.a);
            Y.a.assign(R.d.begin(), R.d.end());
            continue;
        }
        nX.neg = false; nY.neg = false;
        combineTo(nX, X, m00, Y, m01, t1, t2, t3);
        combineTo(nY, X, m10, Y, m11, t1, t2, t3);
        if (nX.neg || nY.neg) {                          // 近似失效: 真除法一步
            BigInt BX = toBig(X), BY = toBig(Y), Q, R;
            divmod(BX, BY, Q, R);
            X.a.swap(Y.a);
            Y.a.assign(R.d.begin(), R.d.end());
            continue;
        }
        X.a.swap(nX.a);
        Y.a.swap(nY.a);
    }
    BigInt r = toBig(X);
    r.neg = false;
    return r;
}

// 逆元: 奇数模数走二进制算法; 要求 gcd(a,m)=1
inline bool invOdd(const BigInt &aIn, const BigInt &m, BigInt &inv) {
    BigInt u = modPos(aIn, m);
    BigInt v = m;
    if (u.isZero()) return false;
    size_t cap = m.d.size() + 2;
    u.d.reserve(cap); v.d.reserve(cap);
    BigInt x1(1ULL), x2(0ULL);
    x1.d.reserve(cap); x2.d.reserve(cap);
    while (!u.isOne() && !v.isOne()) {
        if (cmpAbs(u, v) == 0) return false; // gcd > 1
        while (u.isEven()) {
            u.shrOne();
            if (x1.isOdd()) x1.addAbsInPlace(m);
            x1.shrOne();
        }
        while (v.isEven()) {
            v.shrOne();
            if (x2.isOdd()) x2.addAbsInPlace(m);
            x2.shrOne();
        }
        if (cmpAbs(u, v) == 0) {
            if (u.isOne()) break;
            return false;
        }
        if (u.isOne()) break;
        if (v.isOne()) break;
        if (cmpAbs(u, v) >= 0) {
            u.subAbsInPlace(v);
            if (cmpAbs(x1, x2) >= 0) x1.subAbsInPlace(x2);
            else { x1.addAbsInPlace(m); x1.subAbsInPlace(x2); }
        } else {
            v.subAbsInPlace(u);
            if (cmpAbs(x2, x1) >= 0) x2.subAbsInPlace(x1);
            else { x2.addAbsInPlace(m); x2.subAbsInPlace(x1); }
        }
    }
    inv = u.isOne() ? x1 : x2;
    inv.neg = false;
    if (cmpAbs(inv, m) >= 0) {
        BigInt q, r; divmodAbs(inv, m, q, r); inv = r;
    }
    return true;
}

inline BigInt egcd(const BigInt &a, const BigInt &b, BigInt &x, BigInt &y);

inline bool modInverse(const BigInt &a, const BigInt &m, BigInt &inv) {
    if (m.isZero() || m.neg || m.isOne()) return false;
    BigInt am = modPos(a, m);
    if (am.isZero()) return false;
    if (m.d.size() >= 3) {              // 大模数：Lehmer 批量欧几里得 (模逆只要 x 行)
        BigInt x;
        BigInt g = egcdLehmerX(am, m, x);
        if (!g.isOne()) return false;
        inv = modPos(x, m);
        return true;
    }
    if (m.isOdd()) return invOdd(am, m, inv);
    // even modulus: general egcd fallback
    BigInt x, y;
    BigInt g = egcd(a, m, x, y);
    if (!g.isOne()) return false;
    inv = modPos(x, m);
    return true;
}

// Extended gcd: g = a*x + b*y (g >= 0)
inline BigInt egcd(const BigInt &aIn, const BigInt &bIn, BigInt &x, BigInt &y) {
    bool na = aIn.isNeg(), nb = bIn.isNeg();
    BigInt A = absVal(aIn), B = absVal(bIn);
    if (A.isZero()) {
        x = BigInt(); y = nb ? BigInt(-1LL) : BigInt(1LL);
        return B;
    }
    if (B.isZero()) {
        x = na ? BigInt(-1LL) : BigInt(1LL); y = BigInt();
        return A;
    }
    if (A.d.size() >= 3 && B.d.size() >= 2) {       // 大数走 Lehmer 批量
        BigInt g = egcdLehmer(A, B, x, y);
        if (na) x = negate(x);
        if (nb) y = negate(y);
        return g;
    }
    // 常见且互素时直接走一次奇模逆，省掉 gcd 与两次约分除法
    if (A.isOdd()) {
        BigInt inv;
        if (invOdd(B, A, inv)) {
            BigInt prod = mul(B, inv);
            BigInt num = subAbs(prod, BigInt(1ULL));
            BigInt kq, kr;
            divmodAbs(num, A, kq, kr);
            if (kr.isZero()) {
                BigInt xp = kq.isZero() ? BigInt() : negate(kq);
                x = na ? negate(xp) : xp;
                y = nb ? negate(inv) : inv;
                return BigInt(1ULL);
            }
        }
    } else if (B.isOdd()) {
        BigInt inv;
        if (invOdd(A, B, inv)) {
            BigInt prod = mul(A, inv);
            BigInt num = subAbs(prod, BigInt(1ULL));
            BigInt kq, kr;
            divmodAbs(num, B, kq, kr);
            if (kr.isZero()) {
                BigInt yp = kq.isZero() ? BigInt() : negate(kq);
                x = na ? negate(inv) : inv;
                y = nb ? negate(yp) : yp;
                return BigInt(1ULL);
            }
        }
    }
    BigInt g = gcdBinary(A, B);
    // 约去 gcd 后选出奇数的一边作为模数求逆
    BigInt Ag, Bg, remTmp;
    divmodAbs(A, g, Ag, remTmp);
    divmodAbs(B, g, Bg, remTmp);
    BigInt xp, yp;
    if (Bg.isOne()) {
        if (Bg.isOne() && Ag.isOne()) { xp = BigInt(1ULL); yp = BigInt(); }
        else { xp = BigInt(); yp = BigInt(1ULL); }
        // A*xp + B*yp = g  => 若 Bg==1 则 B=g, yp=1
        xp = BigInt(); yp = BigInt(1ULL);
    } else if (Bg.isOdd()) {
        BigInt inv;
        if (!invOdd(Ag, Bg, inv)) {
            // 理论上 gcd(Ag,Bg)=1; 兜底用二进制除法逐次欧几里得
            BigInt r0 = A, r1 = B, s0(1ULL), s1(0ULL), t0(0ULL), t1(1ULL);
            while (!r1.isZero()) {
                BigInt q, rr; divmodAbs(r0, r1, q, rr);
                BigInt ns = sub(s0, mul(q, s1));
                BigInt nt = sub(t0, mul(q, t1));
                r0 = r1; r1 = rr; s0 = s1; s1 = ns; t0 = t1; t1 = nt;
            }
            x = na ? negate(s0) : s0;
            y = nb ? negate(t0) : t0;
            return r0;
        }
        xp = inv;
        // A*xp - g = k*B  (k 整除)
        BigInt num = subAbs(mul(A, xp), g);
        BigInt kq, kr;
        divmodAbs(num, B, kq, kr);
        if (!kr.isZero()) { // 不应发生
            BigInt r0 = A, r1 = B, s0(1ULL), s1(0ULL), t0(0ULL), t1(1ULL);
            while (!r1.isZero()) {
                BigInt q, rr; divmodAbs(r0, r1, q, rr);
                BigInt ns = sub(s0, mul(q, s1));
                BigInt nt = sub(t0, mul(q, t1));
                r0 = r1; r1 = rr; s0 = s1; s1 = ns; t0 = t1; t1 = nt;
            }
            x = na ? negate(s0) : s0;
            y = nb ? negate(t0) : t0;
            return r0;
        }
        yp = negate(kq);
    } else if (Ag.isOne()) {
        xp = BigInt(1ULL); yp = BigInt();
    } else { // Ag odd, Bg even => 对 Bg 关于 Ag 求逆得到 y
        BigInt inv;
        if (!invOdd(Bg, Ag, inv)) {
            BigInt r0 = A, r1 = B, s0(1ULL), s1(0ULL), t0(0ULL), t1(1ULL);
            while (!r1.isZero()) {
                BigInt q, rr; divmodAbs(r0, r1, q, rr);
                BigInt ns = sub(s0, mul(q, s1));
                BigInt nt = sub(t0, mul(q, t1));
                r0 = r1; r1 = rr; s0 = s1; s1 = ns; t0 = t1; t1 = nt;
            }
            x = na ? negate(s0) : s0;
            y = nb ? negate(t0) : t0;
            return r0;
        }
        yp = inv;
        BigInt num = subAbs(mul(B, yp), g);
        BigInt kq, kr;
        divmodAbs(num, A, kq, kr);
        if (!kr.isZero()) {
            BigInt r0 = A, r1 = B, s0(1ULL), s1(0ULL), t0(0ULL), t1(1ULL);
            while (!r1.isZero()) {
                BigInt q, rr; divmodAbs(r0, r1, q, rr);
                BigInt ns = sub(s0, mul(q, s1));
                BigInt nt = sub(t0, mul(q, t1));
                r0 = r1; r1 = rr; s0 = s1; s1 = ns; t0 = t1; t1 = nt;
            }
            x = na ? negate(s0) : s0;
            y = nb ? negate(t0) : t0;
            return r0;
        }
        xp = negate(kq);
    }
    x = na ? negate(xp) : xp;
    y = nb ? negate(yp) : yp;
    return g;
}

// ------------------------------------------------------------
//  Montgomery 上下文 (奇数模数)
// ------------------------------------------------------------
struct MontCtx {
    int n;
    GjVec mod;
    u64 n0inv; // -mod[0]^{-1} mod 2^64
    GjVec R2;   // 2^(128n) mod mod
    GjVec oneM; // R mod mod = 2^(64n) mod mod

    MontCtx() : n(0), n0inv(0) {}

    void init(const BigInt &m) {
        if (m.isZero() || m.neg || !m.isOdd())
            throw std::invalid_argument("GJBIN: MontCtx requires positive odd modulus");
        n = (int)m.d.size();
        mod.assign((size_t)n, 0);
        for (int i = 0; i < n; i++) mod[(size_t)i] = m.d[(size_t)i];
        // Newton inverse mod 2^64
        u64 x = 1;
        for (int i = 0; i < 6; i++) x *= 2ULL - mod[0] * x;
        n0inv = 0ULL - x;
        // R^2 = 2^(128n) mod m
        BigInt p2(1ULL);
        p2.shlBitsInPlace((size_t)128 * (size_t)n);
        BigInt q, rr;
        divmodAbs(p2, m, q, rr);
        rr.neg = false;
        R2.assign((size_t)n, 0);
        for (size_t i = 0; i < rr.d.size() && i < (size_t)n; i++) R2[i] = rr.d[i];
        // R = 2^(64n) mod m
        BigInt p1(1ULL);
        p1.shlBitsInPlace((size_t)64 * (size_t)n);
        BigInt q1, r1;
        divmodAbs(p1, m, q1, r1);
        r1.neg = false;
        oneM.assign((size_t)n, 0);
        for (size_t i = 0; i < r1.d.size() && i < (size_t)n; i++) oneM[i] = r1.d[i];
    }
};

#if defined(__x86_64__) && defined(__GNUC__)
__asm__(
".text\n"
".intel_syntax noprefix\n"
".weak gjbin_montmul16u\n"
"gjbin_montmul16u:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push rsi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"sub rsp, 144\n"
"mov rbp, qword ptr [rsp+248]\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r14, r8\n"
"mov r15, r9\n"
"xor eax, eax\n"
"mov rdi, rsp\n"
"mov ecx, 18\n"
"rep stosq\n"
"xor r8d, r8d\n"
".Lgjbin_m16_outer:\n"
"mov rdx, qword ptr [r14+r8*8]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r15+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+0]\n"
"mov qword ptr [rsp+0], rax\n"
"mulx r9, rax, qword ptr [r15+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+8]\n"
"mov qword ptr [rsp+8], rax\n"
"mulx r11, rax, qword ptr [r15+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+16]\n"
"mov qword ptr [rsp+16], rax\n"
"mulx r9, rax, qword ptr [r15+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+24]\n"
"mov qword ptr [rsp+24], rax\n"
"mulx r11, rax, qword ptr [r15+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+32]\n"
"mov qword ptr [rsp+32], rax\n"
"mulx r9, rax, qword ptr [r15+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+40]\n"
"mov qword ptr [rsp+40], rax\n"
"mulx r11, rax, qword ptr [r15+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+48]\n"
"mov qword ptr [rsp+48], rax\n"
"mulx r9, rax, qword ptr [r15+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+56]\n"
"mov qword ptr [rsp+56], rax\n"
"mulx r11, rax, qword ptr [r15+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+64]\n"
"mov qword ptr [rsp+64], rax\n"
"mulx r9, rax, qword ptr [r15+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+72]\n"
"mov qword ptr [rsp+72], rax\n"
"mulx r11, rax, qword ptr [r15+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+80]\n"
"mov qword ptr [rsp+80], rax\n"
"mulx r9, rax, qword ptr [r15+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+88]\n"
"mov qword ptr [rsp+88], rax\n"
"mulx r11, rax, qword ptr [r15+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+96]\n"
"mov qword ptr [rsp+96], rax\n"
"mulx r9, rax, qword ptr [r15+104]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+104]\n"
"mov qword ptr [rsp+104], rax\n"
"mulx r11, rax, qword ptr [r15+112]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+112]\n"
"mov qword ptr [rsp+112], rax\n"
"mulx r9, rax, qword ptr [r15+120]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+120]\n"
"mov qword ptr [rsp+120], rax\n"
"mov rax, r9\n"
"setc r11b\n"
"seto r10b\n"
"movzx r11d, r11b\n"
"movzx r10d, r10b\n"
"add rax, r11\n"
"add rax, r10\n"
"add qword ptr [rsp+128], rax\n"
"adc qword ptr [rsp+136], 0\n"
"mov rdx, qword ptr [rsp]\n"
"imul rdx, r13\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r12+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+0]\n"
"mulx r9, rax, qword ptr [r12+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+8]\n"
"mov qword ptr [rsp+0], rax\n"
"mulx r11, rax, qword ptr [r12+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+16]\n"
"mov qword ptr [rsp+8], rax\n"
"mulx r9, rax, qword ptr [r12+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+24]\n"
"mov qword ptr [rsp+16], rax\n"
"mulx r11, rax, qword ptr [r12+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+32]\n"
"mov qword ptr [rsp+24], rax\n"
"mulx r9, rax, qword ptr [r12+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+40]\n"
"mov qword ptr [rsp+32], rax\n"
"mulx r11, rax, qword ptr [r12+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+48]\n"
"mov qword ptr [rsp+40], rax\n"
"mulx r9, rax, qword ptr [r12+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+56]\n"
"mov qword ptr [rsp+48], rax\n"
"mulx r11, rax, qword ptr [r12+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+64]\n"
"mov qword ptr [rsp+56], rax\n"
"mulx r9, rax, qword ptr [r12+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+72]\n"
"mov qword ptr [rsp+64], rax\n"
"mulx r11, rax, qword ptr [r12+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+80]\n"
"mov qword ptr [rsp+72], rax\n"
"mulx r9, rax, qword ptr [r12+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+88]\n"
"mov qword ptr [rsp+80], rax\n"
"mulx r11, rax, qword ptr [r12+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+96]\n"
"mov qword ptr [rsp+88], rax\n"
"mulx r9, rax, qword ptr [r12+104]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+104]\n"
"mov qword ptr [rsp+96], rax\n"
"mulx r11, rax, qword ptr [r12+112]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rsp+112]\n"
"mov qword ptr [rsp+104], rax\n"
"mulx r9, rax, qword ptr [r12+120]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rsp+120]\n"
"mov qword ptr [rsp+112], rax\n"
"mov rax, r9\n"
"setc r11b\n"
"seto r10b\n"
"movzx r11d, r11b\n"
"movzx r10d, r10b\n"
"add rax, r11\n"
"add rax, r10\n"
"mov rdx, qword ptr [rsp+128]\n"
"add rdx, rax\n"
"mov qword ptr [rsp+120], rdx\n"
"mov rdx, qword ptr [rsp+136]\n"
"adc rdx, 0\n"
"mov qword ptr [rsp+128], rdx\n"
"mov qword ptr [rsp+136], 0\n"
"inc r8\n"
"cmp r8, 16\n"
"jb .Lgjbin_m16_outer\n"
"mov rax, qword ptr [rsp+128]\n"
"test rax, rax\n"
"jne .Lgjbin_m16_sub\n"
"mov ecx, 15\n"
".Lgjbin_m16_cmp:\n"
"mov rax, qword ptr [rsp+rcx*8]\n"
"mov rdx, qword ptr [r12+rcx*8]\n"
"cmp rax, rdx\n"
"ja .Lgjbin_m16_sub\n"
"jb .Lgjbin_m16_done\n"
"dec ecx\n"
"jns .Lgjbin_m16_cmp\n"
".Lgjbin_m16_sub:\n"
"clc\n"
"mov ecx, 16\n"
"mov rdi, rsp\n"
"mov rsi, r12\n"
".Lgjbin_m16_subloop:\n"
"mov rax, qword ptr [rdi]\n"
"sbb rax, qword ptr [rsi]\n"
"mov qword ptr [rdi], rax\n"
"lea rdi, [rdi+8]\n"
"lea rsi, [rsi+8]\n"
"dec ecx\n"
"jnz .Lgjbin_m16_subloop\n"
".Lgjbin_m16_done:\n"
"xor ecx, ecx\n"
".Lgjbin_m16_copy:\n"
"mov rax, qword ptr [rsp+rcx*8]\n"
"mov qword ptr [rbp+rcx*8], rax\n"
"inc rcx\n"
"cmp rcx, 16\n"
"jb .Lgjbin_m16_copy\n"
"add rsp, 144\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rsi\n"
"pop rdi\n"
"pop rbp\n"
"pop rbx\n"
"ret\n"
".att_syntax prefix\n");
extern "C" void gjbin_montmul16u(const u64 *mod, u64 n0, const u64 *a, const u64 *b, u64 *out);
#endif

// 16 limb (1024-bit) 专用 CIOS，编译期展开
template<int N>
inline void montMulCIOS(const MontCtx &ctx, const u64 *a, const u64 *b, u64 *out) {
    u64 t[N + 2];
    const u64 *mod = ctx.mod.data();
    const u64 n0 = ctx.n0inv;
    for (int i = 0; i < N + 2; i++) t[i] = 0;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int i = 0; i < N; i++) {
        u64 ai = a[i];
        u64 carry = 0;
        for (int j = 0; j < N; j++) {
            u128 cur = (u128)ai * b[j] + t[j] + carry;
            t[j] = (u64)cur;
            carry = (u64)(cur >> 64);
        }
        u128 s = (u128)t[N] + carry;
        t[N] = (u64)s;
        t[N + 1] = (u64)(s >> 64);
        u64 q = t[0] * n0;
        u128 c = (u128)q * mod[0] + t[0];
        u64 carry2 = (u64)(c >> 64);
        for (int j = 1; j < N; j++) {
            c = (u128)q * mod[j] + t[j] + carry2;
            t[j - 1] = (u64)c;
            carry2 = (u64)(c >> 64);
        }
        c = (u128)t[N] + carry2;
        t[N - 1] = (u64)c;
        t[N] = (u64)(c >> 64) + t[N + 1];
        t[N + 1] = 0;
    }
    u64 extra = t[N];
    bool ge = (extra != 0);
    if (!ge) {
        for (int i = N - 1; i >= 0; i--) {
            if (t[i] != mod[i]) { ge = t[i] > mod[i]; break; }
        }
    }
    if (ge) {
        u64 borrow = 0;
        for (int i = 0; i < N; i++) {
            u64 av = t[i], bv = mod[i];
            u64 d0 = av - bv;
            u64 b1 = (av < bv);
            u64 d1 = d0 - borrow;
            u64 b2 = (d0 < borrow);
            t[i] = d1;
            borrow = b1 | b2;
        }
        extra -= borrow;
    }
    for (int i = 0; i < N; i++) out[i] = t[i];
}

// 16-limb 对称平方 + SOS Montgomery 约简 (a == b 时使用)
inline void montSqr16(const MontCtx &ctx, const u64 *a, u64 *out) {
    const int N = 16;
    u64 prod[2 * 16 + 2];
    for (int i = 0; i < 2 * 16 + 2; i++) prod[i] = 0;
    u128 carry = 0;
    for (int k = 0; k <= 2 * N - 2; k++) {
        u128 acc = carry;
        u64 ov = 0;
        int i0 = k - (N - 1);
        if (i0 < 0) i0 = 0;
        int i1 = k < N - 1 ? k : N - 1;
        if ((k & 1) == 0) {
            int i = k >> 1;
            if (i >= i0 && i <= i1) {
                u64 ai = a[i];
                u128 p = (u128)ai * ai;
                u128 t = acc + p;
                ov += (t < acc);
                acc = t;
            }
        }
        int half = (k - 1) >> 1;
        if (half > i1) half = i1;
        for (int i = i0; i <= half; i++) {
            int j = k - i;
            if (i >= j) continue;
            u128 p = (u128)a[i] * a[j];
            u128 t = acc + p;
            ov += (t < acc);
            acc = t;
            t = acc + p;
            ov += (t < acc);
            acc = t;
        }
        prod[k] = (u64)acc;
        carry = (acc >> 64) + ((u128)ov << 64);
    }
    prod[2 * N - 1] = (u64)carry;
    const u64 *mod = ctx.mod.data();
    const u64 n0 = ctx.n0inv;
    for (int i = 0; i < N; i++) {
        u64 q = prod[i] * n0;
        u64 c = 0;
        for (int j = 0; j < N; j++) {
            u128 cur = (u128)q * mod[j] + prod[i + j] + c;
            prod[i + j] = (u64)cur;
            c = (u64)(cur >> 64);
        }
        int k = i + N;
        while (c) {
            u128 cur = (u128)prod[k] + c;
            prod[k] = (u64)cur;
            c = (u64)(cur >> 64);
            k++;
        }
    }
    u64 extra = prod[2 * N];
    bool ge = (extra != 0);
    if (!ge) {
        for (int i = N - 1; i >= 0; i--) {
            if (prod[N + i] != mod[i]) { ge = prod[N + i] > mod[i]; break; }
        }
    }
    if (ge) {
        u64 borrow = 0;
        for (int i = 0; i < N; i++) {
            u64 av = prod[N + i], bv = mod[i];
            u64 d0 = av - bv;
            u64 b1 = (av < bv);
            u64 d1 = d0 - borrow;
            u64 b2 = (d0 < borrow);
            prod[N + i] = d1;
            borrow = b1 | b2;
        }
        extra -= borrow;
    }
    for (int i = 0; i < N; i++) out[i] = prod[N + i];
}

// 16-limb 对称平方 + SOS Montgomery 约简（行式上三角 + 整体翻倍 + 对角线平方）
inline void montSqr16b(const MontCtx &ctx, const u64 *a, u64 *out) {
    const int N = 16;
    u64 p[2 * N + 2];
    for (int i = 0; i < 2 * N + 2; i++) p[i] = 0;
    for (int i = 0; i < N; i++) {
        u64 ai = a[i];
        u64 carry = 0;
        for (int j = i + 1; j < N; j++) {
            u128 cur = (u128)ai * a[j] + p[i + j] + carry;
            p[i + j] = (u64)cur;
            carry = (u64)(cur >> 64);
        }
        p[i + N] = carry;
    }
    u64 cy = 0;
    for (int k = 0; k < 2 * N; k++) {
        u64 nc = p[k] >> 63;
        p[k] = (p[k] << 1) | cy;
        cy = nc;
    }
    p[2 * N] = cy;
    for (int i = 0; i < N; i++) {
        u128 sq = (u128)a[i] * a[i];
        u128 t = (u128)p[2 * i] + (u64)sq;
        p[2 * i] = (u64)t;
        u64 c = (u64)(t >> 64);
        t = (u128)p[2 * i + 1] + (u64)(sq >> 64) + c;
        p[2 * i + 1] = (u64)t;
        c = (u64)(t >> 64);
        int k = 2 * i + 2;
        while (c) {
            u128 u = (u128)p[k] + c;
            p[k] = (u64)u;
            c = (u64)(u >> 64);
            k++;
        }
    }
    const u64 *mod = ctx.mod.data();
    const u64 n0 = ctx.n0inv;
    for (int i = 0; i < N; i++) {
        u64 q = p[i] * n0;
        u64 c = 0;
        for (int j = 0; j < N; j++) {
            u128 cur = (u128)q * mod[j] + p[i + j] + c;
            p[i + j] = (u64)cur;
            c = (u64)(cur >> 64);
        }
        int k = i + N;
        while (c) {
            u128 cur = (u128)p[k] + c;
            p[k] = (u64)cur;
            c = (u64)(cur >> 64);
            k++;
        }
    }
    u64 extra = p[2 * N];
    bool ge = (extra != 0);
    if (!ge) {
        for (int i = N - 1; i >= 0; i--) {
            if (p[N + i] != mod[i]) { ge = p[N + i] > mod[i]; break; }
        }
    }
    if (ge) {
        u64 borrow = 0;
        for (int i = 0; i < N; i++) {
            u64 av = p[N + i], bv = mod[i];
            u64 d0 = av - bv;
            u64 b1 = (av < bv);
            u64 d1 = d0 - borrow;
            u64 b2 = (d0 < borrow);
            p[N + i] = d1;
            borrow = b1 | b2;
        }
        extra -= borrow;
    }
    for (int i = 0; i < N; i++) out[i] = p[N + i];
}

// out = a * b * R^{-1} mod m; a,b,out length n; scratch length >= 2n+4
inline void montMulRaw(const MontCtx &ctx, const u64 *a, const u64 *b, u64 *out, u64 *tmp) {
    const int n = ctx.n;
    if (n == 16) {
#if defined(__x86_64__) && defined(__GNUC__)
        gjbin_montmul16u(ctx.mod.data(), ctx.n0inv, a, b, out);
#else
        montMulCIOS<16>(ctx, a, b, out);
#endif
        return;
    }
    const u64 *mod = ctx.mod.data();
    const int total = 2 * n + 2;
    for (int i = 0; i < total; i++) tmp[i] = 0;
    // multiply a*b
    for (int i = 0; i < n; i++) {
        u64 ai = a[i];
        u64 carry = 0;
        int j = 0;
        for (; j < n; j++) {
            u128 cur = (u128)ai * b[j] + tmp[i + j] + carry;
            tmp[i + j] = (u64)cur;
            carry = (u64)(cur >> 64);
        }
        int k = i + j;
        while (carry) {
            u128 cur = (u128)tmp[k] + carry;
            tmp[k] = (u64)cur;
            carry = (u64)(cur >> 64);
            k++;
        }
    }
    // Montgomery reduce (SOS)
    for (int i = 0; i < n; i++) {
        u64 q = tmp[i] * ctx.n0inv; // mod 2^64
        u64 carry = 0;
        for (int j = 0; j < n; j++) {
            u128 cur = (u128)q * mod[j] + tmp[i + j] + carry;
            tmp[i + j] = (u64)cur;
            carry = (u64)(cur >> 64);
        }
        int k = i + n;
        while (carry) {
            u128 cur = (u128)tmp[k] + carry;
            tmp[k] = (u64)cur;
            carry = (u64)(cur >> 64);
            k++;
        }
    }
    // result in tmp[n..2n] (n+1 limbs possible)
    u64 extra = tmp[2 * n];
    bool ge = (extra != 0);
    if (!ge) {
        for (int i = n - 1; i >= 0; i--) {
            if (tmp[n + i] != mod[i]) { ge = tmp[n + i] > mod[i]; break; }
        }
    }
    if (ge) {
        u64 borrow = 0;
        for (int i = 0; i < n; i++) {
            u64 av = tmp[n + i];
            u64 bv = mod[i];
            u64 t = av - bv;
            u64 b1 = (av < bv);
            u64 t2 = t - borrow;
            u64 b2 = (t < borrow);
            tmp[n + i] = t2;
            borrow = b1 | b2;
        }
        // subtract borrow from tmp[2n] (should not go negative because ge)
        tmp[2 * n] = extra - borrow;
    }
    for (int i = 0; i < n; i++) out[i] = tmp[n + i];
}

// 从 BigInt 取 mod n 的 limb 到固定数组
inline void toLimbsN(const BigInt &x, u64 *out, int n) {
    for (int i = 0; i < n; i++) out[i] = (size_t)i < x.d.size() ? x.d[(size_t)i] : 0;
}

// 16 limb 专用真平方：对称乘法（120+16 mulq）+ 独立 REDC（256 mulq）= 392 mulq
inline void montSqr16sos(const MontCtx &ctx, const u64 *a, u64 *out) {
    const int N = 16;
    u64 t[36];
    for (int i = 0; i < 36; i++) t[i] = 0;
    for (int i = 0; i < N; i++) {                       // 上三角（不含对角）
        u64 ai = a[i];
        u64 carry = 0;
        for (int j = i + 1; j < N; j++) {
            u128 p = (u128)ai * a[j] + t[i + j] + carry;
            t[i + j] = (u64)p;
            carry = (u64)(p >> 64);
        }
        int k = i + N;
        while (carry) {
            u128 u = (u128)t[k] + carry;
            t[k] = (u64)u;
            carry = (u64)(u >> 64);
            k++;
        }
    }
    u64 sh = 0;                                         // 整体乘 2
    for (int i = 0; i < 2 * N; i++) {
        u64 v = t[i];
        t[i] = (v << 1) | sh;
        sh = v >> 63;
    }
    for (int i = 0; i < N; i++) {                       // 加对角项 a[i]^2
        u128 p = (u128)a[i] * a[i];
        u128 u = (u128)t[2 * i] + (u64)p;
        t[2 * i] = (u64)u;
        u64 cy = (u64)(u >> 64);
        u = (u128)t[2 * i + 1] + (u64)(p >> 64) + cy;
        t[2 * i + 1] = (u64)u;
        cy = (u64)(u >> 64);
        int k = 2 * i + 2;
        while (cy) {
            u128 w = (u128)t[k] + cy;
            t[k] = (u64)w;
            cy = (u64)(w >> 64);
            k++;
        }
    }
    const u64 *mod = ctx.mod.data();                    // REDC
    const u64 n0 = ctx.n0inv;
    for (int i = 0; i < N; i++) {
        u64 q = t[i] * n0;
        u64 carry = 0;
        for (int j = 0; j < N; j++) {
            u128 c = (u128)q * mod[j] + t[i + j] + carry;
            t[i + j] = (u64)c;
            carry = (u64)(c >> 64);
        }
        int k = i + N;
        while (carry) {
            u128 u = (u128)t[k] + carry;
            t[k] = (u64)u;
            carry = (u64)(u >> 64);
            k++;
        }
    }
    u64 r[17];
    for (int i = 0; i < N; i++) r[i] = t[N + i];
    u64 extra = t[2 * N];
    bool ge = (extra != 0);
    if (!ge) {
        for (int i = N - 1; i >= 0; i--) {
            if (r[i] != mod[i]) { ge = r[i] > mod[i]; break; }
        }
    }
    if (ge) {
        u64 borrow = 0;
        for (int i = 0; i < N; i++) {
            u64 av = r[i], bv = mod[i];
            u64 d0 = av - bv;
            u64 b1 = (av < bv);
            u64 d1 = d0 - borrow;
            u64 b2 = (d0 < borrow);
            r[i] = d1;
            borrow = b1 | b2;
        }
        extra -= borrow;
    }
    for (int i = 0; i < N; i++) out[i] = r[i];
}

inline void montSqrRaw(const MontCtx &ctx, const u64 *a, u64 *out, u64 *tmp) {
    if (ctx.n == 16) {
#if defined(__x86_64__) && defined(__GNUC__)
        gjbin_montmul16u(ctx.mod.data(), ctx.n0inv, a, a, out);   // 实测比 C++ 真平方快
#else
        montSqr16sos(ctx, a, out);
#endif
        return;
    }
    montMulRaw(ctx, a, a, out, tmp);
}

// 奇数模数模幂, 返回 Montgomery 域结果 (长度 n)
inline GjVec powModMontVec(const BigInt &base, const BigInt &exp,
                                      const MontCtx &ctx, const BigInt &m) {
    const int n = ctx.n;
    if (exp.isZero()) return ctx.oneM;
    BigInt br = modPos(base, m);
    GjVec scratch((size_t)(2 * n + 8), 0);
    GjVec aM((size_t)n, 0), cur((size_t)n, 0), buf((size_t)n, 0);
    toLimbsN(br, aM.data(), n);
    montMulRaw(ctx, aM.data(), ctx.R2.data(), aM.data(), scratch.data());
    const int W = 5;
    const int TS = 1 << (W - 1);
    GjVec tab((size_t)TS * (size_t)n, 0);
    for (int i = 0; i < n; i++) tab[(size_t)i] = aM[(size_t)i];
    GjVec a2((size_t)n, 0);
    montSqrRaw(ctx, aM.data(), a2.data(), scratch.data());
    for (int k = 1; k < TS; k++) {
        montMulRaw(ctx, &tab[(size_t)(k - 1) * n], a2.data(), &tab[(size_t)k * n], scratch.data());
    }
    for (int i = 0; i < n; i++) cur[(size_t)i] = ctx.oneM[(size_t)i];
    bool started = false;
    int ebits = (int)exp.bitLength();
    int i = ebits - 1;
    while (i >= 0) {
        if (!exp.getBit((size_t)i)) {
            montSqrRaw(ctx, cur.data(), buf.data(), scratch.data());
            cur.swap(buf);
            i--;
            continue;
        }
        int l = i - (W - 1);
        if (l < 0) l = 0;
        while (!exp.getBit((size_t)l)) l++;
        unsigned val = 0;
        for (int k = i; k >= l; k--) val = (val << 1) | (unsigned)exp.getBit((size_t)k);
        int len = i - l + 1;
        if (!started) {
            const u64 *tp = &tab[(size_t)((val - 1) / 2) * n];
            for (int k = 0; k < n; k++) cur[(size_t)k] = tp[k];
            started = true;
            i = l - 1;
            continue;
        }
        for (int k = 0; k < len; k++) {
            montSqrRaw(ctx, cur.data(), buf.data(), scratch.data());
            cur.swap(buf);
        }
        montMulRaw(ctx, cur.data(), &tab[(size_t)((val - 1) / 2) * n], buf.data(), scratch.data());
        cur.swap(buf);
        i = l - 1;
    }
    return cur;
}

inline BigInt powModWithCtx(const BigInt &base, const BigInt &exp, const MontCtx &ctx,
                            const BigInt &m) {
    const int n = ctx.n;
    if (exp.isZero()) return BigInt(1ULL);
    GjVec cur = powModMontVec(base, exp, ctx, m);
    GjVec scratch((size_t)(2 * n + 8), 0);
    GjVec oneN((size_t)n, 0), buf((size_t)n, 0);
    oneN[0] = 1;
    montMulRaw(ctx, cur.data(), oneN.data(), buf.data(), scratch.data());
    BigInt out;
    out.d.assign((size_t)n, 0);
    for (int k = 0; k < n; k++) out.d[(size_t)k] = buf[(size_t)k];
    out.norm();
    return out;
}

inline BigInt powMod(const BigInt &base, const BigInt &exp, const BigInt &m) {
    if (m.isZero()) throw std::runtime_error("GJBIN: modulus is zero");
    if (m.neg) throw std::invalid_argument("GJBIN: negative modulus");
    if (m.isOne()) return BigInt();
    if (exp.isNeg()) throw std::invalid_argument("GJBIN: negative exponent");
    if (exp.isZero()) return BigInt(1ULL);
    if (m.isOdd()) {
        MontCtx ctx;
        ctx.init(m);
        return powModWithCtx(base, exp, ctx, m);
    }
    // 偶数模数: 拆成 2^k * odd，分别算后 CRT
    u64 k = m.ctz();
    BigInt odd = m;
    odd.shrBitsInPlace((size_t)k);
    BigInt rOdd;
    if (odd.isOne()) rOdd = BigInt();
    else {
        MontCtx ctx;
        ctx.init(odd);
        rOdd = powModWithCtx(base, exp, ctx, odd);
    }
    // mod 2^k: base/exp; 用低位截断乘
    if (k == 0) return rOdd;
    if (k >= 64) {
        // 通用二进制平方乘, 模 2^k (只保留低 k 位)
        BigInt bm = modPos(base, m);
        BigInt res(1ULL);
        size_t ebits = exp.bitLength();
        for (size_t i = ebits; i-- > 0;) {
            BigInt sq = mulAbs(res, res);
            sq.d.resize((size_t)((k + 63) / 64), 0);
            sq.norm();
            res = sq;
            if (exp.getBit(i)) {
                BigInt p = mulAbs(res, bm);
                p.d.resize((size_t)((k + 63) / 64), 0);
                p.norm();
                res = p;
            }
        }
        BigInt mod2k(1ULL); mod2k.shlBitsInPlace((size_t)k);
        BigInt r2k = modPos(res, mod2k);
        // CRT: x ≡ rOdd (mod odd), x ≡ r2k (mod 2^k)
        BigInt inv, tmp;
        // inv = odd^{-1} mod 2^k
        if (k == 64) {
            u64 od = odd.d.empty() ? 0 : odd.d[0];
            u64 x = 1;
            for (int it = 0; it < 6; it++) x *= 2ULL - od * x;
            inv = BigInt(x);
        } else {
            // 用牛顿迭代或二进制逆; odd 为奇数
            BigInt modpow2(1ULL); modpow2.shlBitsInPlace((size_t)k);
            // 简单: modInverse 对偶模会递归; 这里用逐步牛顿在 BigInt 上
            BigInt x(1ULL);
            int iter = 1;
            while (iter < (int)k) {
                iter <<= 1;
                BigInt xx = mulAbs(x, x);
                BigInt ax = mulAbs(odd, xx);
                BigInt t = sub(BigInt(2ULL), ax);
                BigInt nx = mulAbs(x, t);
                nx = modPos(nx, modpow2);
                x = nx;
            }
            inv = modPos(x, modpow2);
        }
        BigInt diff = sub(r2k, rOdd);
        BigInt diffMod = modPos(diff, mod2k);
        BigInt t = mulAbs(diffMod, inv); // here inv mod2^k
        t = modPos(t, mod2k);
        BigInt addv = mulAbs(odd, t);
        return add(rOdd, addv);
    }
    // k < 64: u64 arithmetic
    u64 mod2 = 1ULL << k;
    u64 b = mod2 ? 0 : 0;
    BigInt bm = modPos(base, m);
    u64 bb = bm.d.empty() ? 0 : (bm.d[0] & (mod2 - 1));
    u64 acc = 1ULL & (mod2 - 1);
    BigInt ee = exp;
    while (!ee.isZero()) {
        u64 rem = 0; BigInt q; divmodSmall(ee, 2ULL, q, rem);
        if (rem) acc = (u64)((u128)acc * bb & (mod2 - 1));
        bb = (u64)((u128)bb * bb & (mod2 - 1));
        ee = q;
    }
    (void)b;
    BigInt r2k(acc);
    // CRT
    u64 od = odd.d.empty() ? 1 : odd.d[0];
    u64 xinv = 1;
    for (int it = 0; it < 6; it++) xinv *= 2ULL - od * xinv;
    xinv &= (mod2 - 1);
    u64 ro = rOdd.d.empty() ? 0 : rOdd.d[0];
    u64 diff = (acc + mod2 - (ro & (mod2 - 1))) & (mod2 - 1);
    u64 t = (u64)((u128)diff * xinv & (mod2 - 1));
    BigInt addv = mulSmall(odd, t);
    return add(rOdd, addv);
}

inline BigInt powMod(const BigInt &base, const BigInt &exp, const BigInt &m, const MontCtx &ctx) {
    return powModWithCtx(base, exp, ctx, m);
}

// ------------------------------------------------------------
//  轻量持久线程池 (并行 for: fn(tid, nt))
// ------------------------------------------------------------
inline bool &inPoolFlag() { static thread_local bool v = false; return v; }

class WorkerPool {
public:
    std::vector<std::thread> ws;
    std::mutex mu;
    std::condition_variable cvStart, cvDone;
    const std::function<void(int, int)> *job;
    int nt;
    int pending;
    uint64_t gen;
    bool stop;

    WorkerPool() : job(nullptr), nt(1), pending(0), gen(0), stop(false) {
        unsigned hc = std::thread::hardware_concurrency();
        int n = (int)hc;
        if (n < 1) n = 1;
        if (n > 16) n = 16;
        // 一个由主线程承担, 不额外创建全部
        for (int t = 1; t < n; t++) ws.emplace_back([this, t]() { workerLoop(t); });
    }
    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            gen++;
        }
        cvStart.notify_all();
        for (size_t i = 0; i < ws.size(); i++) ws[i].join();
    }
    void workerLoop(int tid) {
        inPoolFlag() = true;
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(int, int)> *jb = nullptr;
            int n = 1;
            {
                std::unique_lock<std::mutex> lk(mu);
                cvStart.wait(lk, [&]() { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
                jb = job;
                n = nt;
            }
            bool active = (jb && tid < n);
            if (active) (*jb)(tid, n);
            if (active) {
                std::lock_guard<std::mutex> lk(mu);
                if (--pending == 0) cvDone.notify_all();
            }
        }
    }
    void run(int total, const std::function<void(int, int)> &f) {
        if (total <= 1 || inPoolFlag() || ws.empty()) { f(0, 1); return; }
        int maxw = (int)ws.size() + 1;
        int waves = (total + maxw - 1) / maxw;
        int n = (total + waves - 1) / waves; // 均匀分摊，避免超线程过度争用
        if (n > maxw) n = maxw;
        if (n < 1) n = 1;
        {
            std::lock_guard<std::mutex> lk(mu);
            job = &f;
            nt = n;
            pending = n - 1;
            gen++;
        }
        cvStart.notify_all();
        f(0, n);
        {
            std::unique_lock<std::mutex> lk(mu);
            cvDone.wait(lk, [&]() { return pending == 0; });
            job = nullptr;
        }
    }
};

inline WorkerPool &pool() {
    static WorkerPool p;
    return p;
}
inline void parallelFor(int total, const std::function<void(int, int)> &f) {
    pool().run(total, f);
}

// ------------------------------------------------------------
//  素性判定 / 素数生成
// ------------------------------------------------------------
inline const std::vector<unsigned> &smallTrialPrimes() {
    static std::vector<unsigned> sp;
    if (sp.empty()) {
        const int LIM = 2000;
        std::vector<unsigned char> comp((size_t)LIM + 1, 0);
        for (int i = 2; i <= LIM; i++) if (!comp[(size_t)i]) {
            sp.push_back((unsigned)i);
            if ((long long)i * i <= LIM)
                for (int j = i * i; j <= LIM; j += i) comp[(size_t)j] = 1;
        }
    }
    return sp;
}

inline bool vecEq(const GjVec &a, const GjVec &b) {
    return a == b;
}
inline bool mrPassOne(const MontCtx &ctx, const BigInt &n, const BigInt &d, int s,
                      const BigInt &base, const GjVec &negOneM) {
    const int nn = ctx.n;
    GjVec x = powModMontVec(base, d, ctx, n);
    if (x == ctx.oneM || x == negOneM) return true;
    GjVec scratch((size_t)(2 * nn + 8), 0);
    GjVec buf((size_t)nn, 0);
    for (int j = 1; j < s; j++) {
        montSqrRaw(ctx, x.data(), buf.data(), scratch.data());
        x.swap(buf);
        if (x == negOneM) return true;
        if (x == ctx.oneM) return false;
    }
    return false;
}

// ---------- BPSW 强 Lucas 辅助（n 为奇数且 > 小素数表范围） ----------
inline int jacobiU64(u64 a, u64 n) {
    int res = 1;
    a %= n;
    while (a) {
        while ((a & 1ULL) == 0) {
            a >>= 1;
            u64 r = n & 7ULL;
            if (r == 3 || r == 5) res = -res;
        }
        std::swap(a, n);
        if ((a & 3ULL) == 3 && (n & 3ULL) == 3) res = -res;
        a %= n;
    }
    return n == 1 ? res : 0;
}
inline u64 bigModSmallU64(const BigInt &n, u64 d) {
    u128 r = 0;
    for (size_t i = n.d.size(); i-- > 0;) {
        r = ((r << 64) + n.d[i]) % d;
    }
    return (u64)r;
}
inline int jacobiSmallD(int64_t D, const BigInt &n) {
    u64 a = (u64)(D < 0 ? -D : D);
    int res = 1;
    u64 nmod4 = n.d.empty() ? 0 : (n.d[0] & 3ULL);
    if (D < 0 && nmod4 == 3) res = -res;
    u64 r = bigModSmallU64(n, a);
    int j = jacobiU64(r, a);
    if (j == 0) return 0;
    res *= j;
    if ((a & 3ULL) == 3 && nmod4 == 3) res = -res;
    return res;
}
inline int cmpVecN(const GjVec &a, const GjVec &b, int n) {
    for (int i = n - 1; i >= 0; i--) {
        if (a[(size_t)i] != b[(size_t)i]) return a[(size_t)i] > b[(size_t)i] ? 1 : -1;
    }
    return 0;
}
inline void subVecMod(const GjVec &a, const GjVec &b,
                      const GjVec &mod, int n, GjVec &out) {
    u64 borrow = 0;
    for (int i = 0; i < n; i++) {
        u64 av = a[(size_t)i], bv = b[(size_t)i];
        u64 d0 = av - bv;
        u64 b1 = (av < bv);
        u64 d1 = d0 - borrow;
        u64 b2 = (d0 < borrow);
        out[(size_t)i] = d1;
        borrow = b1 | b2;
    }
    if (borrow) {
        u64 carry = 0;
        for (int i = 0; i < n; i++) {
            u128 s = (u128)out[(size_t)i] + mod[(size_t)i] + carry;
            out[(size_t)i] = (u64)s;
            carry = (u64)(s >> 64);
        }
    }
}
inline void addVecMod(const GjVec &a, const GjVec &b,
                      const GjVec &mod, int n, GjVec &out) {
    u64 carry = 0;
    for (int i = 0; i < n; i++) {
        u128 s = (u128)a[(size_t)i] + b[(size_t)i] + carry;
        out[(size_t)i] = (u64)s;
        carry = (u64)(s >> 64);
    }
    if (carry || cmpVecN(out, mod, n) >= 0) {
        u64 borrow = 0;
        for (int i = 0; i < n; i++) {
            u64 av = out[(size_t)i], bv = mod[(size_t)i];
            u64 d0 = av - bv;
            u64 b1 = (av < bv);
            u64 d1 = d0 - borrow;
            u64 b2 = (d0 < borrow);
            out[(size_t)i] = d1;
            borrow = b1 | b2;
        }
    }
}
inline void halveVecMod(const GjVec &a, const GjVec &mod, int n,
                        GjVec &out, GjVec &tmp) {
    const u64 *src = a.data();
    if (a[0] & 1ULL) {
        u64 carry = 0;
        for (int i = 0; i < n; i++) {
            u128 s = (u128)a[(size_t)i] + mod[(size_t)i] + carry;
            tmp[(size_t)i] = (u64)s;
            carry = (u64)(s >> 64);
        }
        u64 cy = carry;
        for (int i = n - 1; i >= 0; i--) {
            u64 t = tmp[(size_t)i];
            out[(size_t)i] = (t >> 1) | (cy << 63);
            cy = t & 1ULL;
        }
    } else {
        u64 cy = 0;
        for (int i = n - 1; i >= 0; i--) {
            u64 t = src[i];
            out[(size_t)i] = (t >> 1) | (cy << 63);
            cy = t & 1ULL;
        }
    }
}
inline void montSmallSigned(int64_t v, const MontCtx &ctx, int n, GjVec &out,
                            GjVec &tmp, GjVec &scratch) {
    (void)scratch;
    out.assign((size_t)n, 0);
    u64 mv = (u64)(v < 0 ? -v : v);
    for (u64 k = 0; k < mv; k++) addVecMod(out, ctx.oneM, ctx.mod, n, tmp), out.swap(tmp);
    if (v < 0 && mv) {
        GjVec zero((size_t)n, 0);
        subVecMod(zero, out, ctx.mod, n, tmp);
        out.swap(tmp);
    }
}
inline bool vecZero(const GjVec &a) {
    for (size_t i = 0; i < a.size(); i++) if (a[i]) return false;
    return true;
}
inline void mulSmallMont(const MontCtx &ctx, const GjVec &a, int64_t v,
                         int n, GjVec &out, GjVec &tmp) {
    if (v == 0) { out.assign((size_t)n, 0); return; }
    if (v == 1) { for (int i = 0; i < n; i++) out[(size_t)i] = a[(size_t)i]; return; }
    if (v == -1) {
        u64 borrow = 0;
        for (int i = 0; i < n; i++) {
            u64 av = ctx.mod[(size_t)i], bv = a[(size_t)i];
            u64 d0 = av - bv; u64 b1 = (av < bv);
            u64 d1 = d0 - borrow; u64 b2 = (d0 < borrow);
            out[(size_t)i] = d1; borrow = b1 | b2;
        }
        return;
    }
    u64 m = (u64)(v < 0 ? -v : v);
    for (int i = 0; i < n; i++) { out[(size_t)i] = 0; tmp[(size_t)i] = a[(size_t)i]; }
    while (m) {
        if (m & 1ULL) addVecMod(out, tmp, ctx.mod, n, out);
        m >>= 1;
        if (m) addVecMod(tmp, tmp, ctx.mod, n, tmp);
    }
    if (v < 0) {
        u64 borrow = 0;
        for (int i = 0; i < n; i++) {
            u64 av = ctx.mod[(size_t)i], bv = out[(size_t)i];
            u64 d0 = av - bv; u64 b1 = (av < bv);
            u64 d1 = d0 - borrow; u64 b2 = (d0 < borrow);
            out[(size_t)i] = d1; borrow = b1 | b2;
        }
    }
}
inline bool strongLucasPass(const MontCtx &ctx, const BigInt &n) {
    const int nn = ctx.n;
    long long mag = 3; int sgn = -1; int64_t D = 0; bool found = false;
    for (int it = 0; it < 2000 && mag < 100000; it++, mag += 2, sgn = -sgn) {
        D = (int64_t)(sgn * mag);
        int j = jacobiSmallD(D, n);
        if (j == 0) return false;
        if (j == -1) { found = true; break; }
    }
    if (!found) return false;
    int64_t Q = (1 - D) / 4;
    BigInt np1 = addSmall(n, 1);
    int s = (int)np1.ctz();
    BigInt dd = np1;
    dd.shrBitsInPlace((size_t)s);
    GjVec scratch((size_t)(2 * nn + 8), 0), tmp((size_t)nn, 0);
    GjVec t1((size_t)nn, 0), t2((size_t)nn, 0);
    GjVec twoM((size_t)nn, 0);
    addVecMod(ctx.oneM, ctx.oneM, ctx.mod, nn, twoM);
    const bool qOne = (Q == 1);
    const bool qNegOne = (Q == -1);
    const bool qTrivial = qOne || qNegOne;
    int qSign = 1; // Q==-1 时当前 Q^k 的符号
    GjVec U((size_t)nn, 0), V = ctx.oneM, Qk = ctx.oneM;
    V = twoM;
    GjVec U2((size_t)nn, 0), V2((size_t)nn, 0), Qk2((size_t)nn, 0);
    GjVec nU((size_t)nn, 0), nV((size_t)nn, 0), nQ((size_t)nn, 0);
    int ebits = (int)dd.bitLength();
    for (int bi = ebits - 1; bi >= 0; bi--) {
        montMulRaw(ctx, U.data(), V.data(), U2.data(), scratch.data());
        montSqrRaw(ctx, V.data(), V2.data(), scratch.data());
        if (!qTrivial) {
            montSqrRaw(ctx, Qk.data(), Qk2.data(), scratch.data());
            addVecMod(Qk, Qk, ctx.mod, nn, t1);
            subVecMod(V2, t1, ctx.mod, nn, V2);
        } else if (qOne || qSign > 0) {
            subVecMod(V2, twoM, ctx.mod, nn, V2);
        } else {
            addVecMod(V2, twoM, ctx.mod, nn, V2);
        }
        bool bit = dd.getBit((size_t)bi);
        if (bit) {
            addVecMod(U2, V2, ctx.mod, nn, t1);
            halveVecMod(t1, ctx.mod, nn, nU, tmp);
            mulSmallMont(ctx, U2, D, nn, t2, t1);
            addVecMod(t2, V2, ctx.mod, nn, t1);
            halveVecMod(t1, ctx.mod, nn, nV, tmp);
            if (!qTrivial) mulSmallMont(ctx, Qk2, Q, nn, nQ, t1);
            U.swap(nU); V.swap(nV);
            if (!qTrivial) Qk.swap(nQ);
        } else {
            U.swap(U2); V.swap(V2);
            if (!qTrivial) Qk.swap(Qk2);
        }
        if (qNegOne) qSign = bit ? -1 : 1;
    }
    if (vecZero(U) || vecZero(V)) return true;
    int strongSign = qNegOne ? -1 : 1;
    for (int r = 1; r < s; r++) {
        montSqrRaw(ctx, V.data(), V2.data(), scratch.data());
        if (!qTrivial) {
            montSqrRaw(ctx, Qk.data(), Qk2.data(), scratch.data());
            addVecMod(Qk, Qk, ctx.mod, nn, t1);
            subVecMod(V2, t1, ctx.mod, nn, V2);
        } else if (qOne || strongSign > 0) {
            subVecMod(V2, twoM, ctx.mod, nn, V2);
        } else {
            addVecMod(V2, twoM, ctx.mod, nn, V2);
        }
        V.swap(V2);
        if (!qTrivial) Qk.swap(Qk2);
        else if (qNegOne) strongSign = 1;
        if (vecZero(V)) return true;
    }
    return false;
}

inline bool isProbablePrime(const BigInt &nIn, int rounds = 25) {
    BigInt n = absVal(nIn);
    if (n.d.empty()) return false;
    if (n.d.size() == 1) {
        u64 v = n.d[0];
        if (v < 2) return false;
        if (v == 2 || v == 3) return true;
        if ((v & 1ULL) == 0) return false;
        // deterministic MR for 64-bit
        u64 d = v - 1; int s = 0;
        while ((d & 1ULL) == 0) { d >>= 1; s++; }
        auto mulmod = [&](u64 a, u64 b) -> u64 {
            return (u64)(((u128)a * b) % v);
        };
        u64 bases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
        for (int bi = 0; bi < 12; bi++) {
            u64 a = bases[bi] % v;
            if (a == 0) continue;
            u64 x = 1, b = a, e = d;
            while (e) {
                if (e & 1) x = mulmod(x, b);
                b = mulmod(b, b);
                e >>= 1;
            }
            if (x == 1 || x == v - 1) continue;
            bool comp = true;
            for (int j = 1; j < s; j++) {
                x = mulmod(x, x);
                if (x == v - 1) { comp = false; break; }
            }
            if (comp) return false;
        }
        return true;
    }
    if (n.isEven()) return false;
    const std::vector<unsigned> &sp = smallTrialPrimes();
    for (size_t i = 1; i < sp.size(); i++) {
        u64 p = sp[i];
        if (modSmall(n, p) == 0) {
            return n.d.size() == 1 && n.d[0] == p;
        }
    }
    BigInt nm1 = subAbs(n, BigInt(1ULL));
    u64 tz = nm1.ctz();
    int s = (int)tz;
    BigInt d = nm1; d.shrBitsInPlace((size_t)s);

    // BPSW（base-2 MR + 强 Lucas）打底；rounds>24 时再补 rounds-24 轮 MR，与 GMP 语义一致
    int extra = rounds > 24 ? rounds - 24 : 0;
    const unsigned extra_b[] = {3,5,7,11,13,17,19,23,29,31,37};
    std::vector<BigInt> bases;
    bases.reserve((size_t)(1 + extra));
    bases.push_back(BigInt(2ULL));
    u64 seed = 88172645463325252ULL;
    for (int i = 0; i < extra; i++) {
        if (i < 11) bases.push_back(BigInt((u64)extra_b[i]));
        else {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            u64 v = (seed >> 17) | 1ULL;
            BigInt tmp((long long)(v % 1000000007ULL));
            tmp = addSmall(tmp, 1);
            bases.push_back(tmp);
        }
    }
    MontCtx ctx;
    ctx.init(n);
    const int nn = ctx.n;
    GjVec negOneM((size_t)nn, 0);
    {
        u64 borrow = 0;
        for (int i = 0; i < nn; i++) {
            u64 av = ctx.mod[(size_t)i];
            u64 bv = ctx.oneM[(size_t)i];
            u64 t = av - bv;
            u64 b1 = (av < bv);
            u64 t2 = t - borrow;
            u64 b2 = (t < borrow);
            negOneM[(size_t)i] = t2;
            borrow = b1 | b2;
        }
        if (borrow) {
            // oneM==0 不可能; 兜底用 Montgomery 转换 nm1
            GjVec tmp((size_t)(2 * nn + 8), 0), nm((size_t)nn, 0);
            toLimbsN(nm1, nm.data(), nn);
            montMulRaw(ctx, nm.data(), ctx.R2.data(), negOneM.data(), tmp.data());
        }
    }
    int nMR = (int)bases.size();
    int totalTasks = nMR + 1;
    std::vector<unsigned char> weak((size_t)totalTasks, 0);
    volatile bool bad = false;
    parallelFor(totalTasks, [&](int tid, int nt) {
        for (int idx = tid; idx < totalTasks && !bad; idx += nt) {
            bool ok;
            if (idx < nMR) ok = mrPassOne(ctx, n, d, s, bases[(size_t)idx], negOneM);
            else ok = strongLucasPass(ctx, n);
            if (!ok) { weak[(size_t)idx] = 1; bad = true; }
        }
    });
    for (int i = 0; i < totalTasks; i++) if (weak[(size_t)i]) return false;
    return true;
}

inline BigInt nextPrime(const BigInt &nIn) {
    BigInt n = absVal(nIn);
    if (n.d.empty()) return BigInt(2ULL);
    BigInt c = addSmall(n, 1);
    if (c.isEven()) c = addSmall(c, 1);
    if (c.d.size() <= 1 && c.d[0] < 2001) {
        while (!isProbablePrime(c, 20)) c = addSmall(c, 2);
        return c;
    }
    const std::vector<unsigned> &sp = smallTrialPrimes();
    const int B = 1024;
    const int CHUNK = 16;
    for (;;) {
        std::vector<unsigned char> bad((size_t)B, 0);
        for (size_t pi = 1; pi < sp.size(); pi++) {
            u64 p = sp[pi];
            u64 r = modSmall(c, p);
            u64 inv2 = (p + 1) >> 1;
            u64 k0 = ((p - r) % p) * inv2 % p;
            for (u64 k = k0; k < (u64)B; k += p) bad[(size_t)k] = 1;
        }
        std::vector<BigInt> cand;
        cand.reserve((size_t)B / 4);
        BigInt cur = c;
        for (int k = 0; k < B; k++) {
            if (!bad[(size_t)k]) cand.push_back(cur);
            cur = addSmall(cur, 2);
        }
        int curChunk = 4;
        for (size_t base = 0; base < cand.size(); ) {
            int cnt = (int)(cand.size() - base);
            if (cnt > curChunk) cnt = curChunk;
            if (curChunk < CHUNK) curChunk = curChunk * 2 > CHUNK ? CHUNK : curChunk * 2;
            std::vector<unsigned char> pass((size_t)cnt, 0);
            parallelFor(cnt, [&](int tid, int nt) {
                for (int idx = tid; idx < cnt; idx += nt) {
                    const BigInt &cc = cand[base + (size_t)idx];
                    BigInt nm1 = subAbs(cc, BigInt(1ULL));
                    u64 tz = nm1.ctz();
                    int s = (int)tz;
                    BigInt d = nm1; d.shrBitsInPlace((size_t)s);
                    MontCtx ctx;
                    ctx.init(cc);
                    const int nn = ctx.n;
                    GjVec negOneM((size_t)nn, 0);
                    u64 borrow = 0;
                    for (int ii = 0; ii < nn; ii++) {
                        u64 av = ctx.mod[(size_t)ii], bv = ctx.oneM[(size_t)ii];
                        u64 t = av - bv;
                        u64 b1 = (av < bv);
                        u64 t2 = t - borrow;
                        u64 b2 = (t < borrow);
                        negOneM[(size_t)ii] = t2; borrow = b1 | b2;
                    }
                    if (mrPassOne(ctx, cc, d, s, BigInt(2ULL), negOneM))
                        pass[(size_t)idx] = 1;
                }
            });
            for (int j = 0; j < cnt; j++) {
                if (!pass[(size_t)j]) continue;
                if (isProbablePrime(cand[base + (size_t)j], 20))
                    return cand[base + (size_t)j];
            }
            base += (size_t)cnt;
        }
        c = cur;
    }
}

// 兼容别名
inline BigInt PowMod(const BigInt &a, const BigInt &e, const BigInt &m) {
    return powMod(a, e, m);
}
inline bool ModInverse(const BigInt &a, const BigInt &m, BigInt &inv) {
    return modInverse(a, m, inv);
}
inline BigInt Gcd(const BigInt &a, const BigInt &b) { return gcd(a, b); }
inline BigInt Egcd(const BigInt &a, const BigInt &b, BigInt &x, BigInt &y) {
    return egcd(a, b, x, y);
}
inline bool IsProbablePrime(const BigInt &n, int rounds = 25) {
    return isProbablePrime(n, rounds);
}
inline BigInt NextPrime(const BigInt &n) { return nextPrime(n); }


// ============================================================
//  表达式求值  Eval / EvalStr / EvalFrac
// ------------------------------------------------------------
//  Eval("2^100 * 3! - gcd(12,18)")   -> BigInt  (结果必须是整数, 否则抛异常)
//  EvalStr("(2^100 + 1) / 3")        -> string  (小数, 默认 50 位, 出错返回 "ERR: ...")
//  EvalFrac("1/3 + 1/6")             -> "1/2"   (分数原样, 不丢精度)
//
//  语法 (由低到高):
//    expr    := add
//    add     := mul (('+'|'-') mul)*
//    mul     := unary (('*'|'/'|'%') unary)*
//    unary   := ('+'|'-') unary | power
//    power   := postfix (('^'|'**') unary)?     右结合: 2^3^2 = 2^9
//    postfix := primary ('!' | '!!')*
//    primary := 整数 | 函数(...) | '(' expr ')'
//  整数: 十进制不限位; 0x 十六进制 / 0b 二进制 / 0o 八进制; 中间可插 '_'
//  函数: gcd lcm pow fac comb isqrt sqrt abs min max mod div powmod isprime digits
//  语义: div 向零截断, % 余数符号随被除数; 全角符号自动归一为 ASCII
// ============================================================
namespace expr {

struct Rat {
    BigInt n;
    BigInt d;
};

inline Rat ratInt(const BigInt &v) {
    Rat r; r.n = v; r.d = BigInt(1ULL); return r;
}

inline Rat ratMake(BigInt n, BigInt d) {
    if (d.isZero()) throw std::runtime_error("GJBIN Eval: division by zero");
    if (d.neg) { n = negate(n); d = negate(d); }
    if (n.isZero()) return ratInt(BigInt());
    BigInt g = gcd(n, d);
    if (!g.isOne()) {
        BigInt q, rr;
        divmodAbs(n, g, q, rr); n = q;
        divmodAbs(d, g, q, rr); d = q;
    }
    Rat r; r.n = n; r.d = d; return r;
}

inline Rat ratAdd(const Rat &a, const Rat &b) {
    return ratMake(add(mul(a.n, b.d), mul(b.n, a.d)), mul(a.d, b.d));
}
inline Rat ratSub(const Rat &a, const Rat &b) {
    return ratMake(sub(mul(a.n, b.d), mul(b.n, a.d)), mul(a.d, b.d));
}
inline Rat ratMul(const Rat &a, const Rat &b) {
    return ratMake(mul(a.n, b.n), mul(a.d, b.d));
}
inline Rat ratDivv(const Rat &a, const Rat &b) {
    if (b.n.isZero()) throw std::runtime_error("GJBIN Eval: division by zero");
    return ratMake(mul(a.n, b.d), mul(a.d, b.n));
}
inline Rat ratNeg(const Rat &a) { Rat r; r.n = negate(a.n); r.d = a.d; return r; }
inline Rat ratAbs(const Rat &a) { Rat r; r.n = absVal(a.n); r.d = a.d; return r; }
inline bool ratIsInt(const Rat &a) { return a.d.isOne(); }
inline int ratCmp(const Rat &a, const Rat &b) { return cmp(mul(a.n, b.d), mul(b.n, a.d)); }

inline Rat ratMod(const Rat &a, const Rat &b) {
    if (!ratIsInt(a) || !ratIsInt(b)) throw std::runtime_error("GJBIN Eval: % 只对整数有效");
    if (b.n.isZero()) throw std::runtime_error("GJBIN Eval: division by zero");
    BigInt q, rr; divmod(a.n, b.n, q, rr);
    return ratInt(rr);
}

inline BigInt powU(const BigInt &b, u64 e);

inline std::string ratFormat(const Rat &v, int maxDec) {
    if (v.d.isOne()) return v.n.toDec();
    if (maxDec < 0) maxDec = 0;
    bool ng = v.n.isNeg();
    BigInt num = absVal(v.n), den = v.d;
    BigInt scaled = powU(BigInt(10ULL), (u64)maxDec);
    BigInt t = mul(num, scaled);
    BigInt q, rem;
    divmodAbs(t, den, q, rem);
    rem.mulSmallInPlace(2);
    if (cmp(rem, den) >= 0) q = addSmall(q, 1ULL);
    std::string digits = q.toDec();
    if ((int)digits.size() <= maxDec)
        digits = std::string((size_t)(maxDec - (int)digits.size() + 1), '0') + digits;
    std::string ip = digits.substr(0, digits.size() - (size_t)maxDec);
    std::string fp = digits.substr(digits.size() - (size_t)maxDec);
    while (!fp.empty() && fp.back() == '0') fp.pop_back();
    std::string out;
    if (ng) out.push_back('-');
    out += ip;
    if (!fp.empty()) { out.push_back('.'); out += fp; }
    return out;
}
inline std::string ratFrac(const Rat &v) {
    if (v.d.isOne()) return v.n.toDec();
    return v.n.toDec() + "/" + v.d.toDec();
}

inline BigInt powU(const BigInt &b, u64 e) {
    if (e == 0) return BigInt(1ULL);
    if (!b.isZero() && b.bitLength() > 1) {
        double est = (double)b.bitLength() * (double)e;
        if (est > 6.0e7) throw std::runtime_error("GJBIN Eval: 结果太大");
    }
    BigInt r(1ULL), base = b;
    while (e) {
        if (e & 1ULL) r = mul(r, base);
        e >>= 1;
        if (e) base = mul(base, base);
    }
    return r;
}

inline void sqrtDivRaw(const u64 *A, size_t na, const u64 *B, size_t nb,
                       GjVec &Q, GjVec &R) {
    GjVec Av(na), Bv(nb);
    if (na) std::memcpy(Av.data(), A, na * sizeof(u64));
    if (nb) std::memcpy(Bv.data(), B, nb * sizeof(u64));
    while (!Av.empty() && Av.back() == 0) Av.pop_back();
    while (!Bv.empty() && Bv.back() == 0) Bv.pop_back();
    gjdiv::divmodVecG(Av, Bv, Q, R);
}
// GMP dc_sqrtrem 思路：np 指向 2n 个 limb（最高 limb >= B/4），
// 将 floor(sqrt) 写入 sp[0..n)，余数低 n limb 写回 np[0..n)，返回余数最高 limb。
inline u64 dcSqrtrem(u64 *sp, u64 *np, size_t n) {
    if (n == 1) {
        u128 V = ((u128)np[1] << 64) | (u128)np[0];
        long double vd = (long double)np[1] * 18446744073709551616.0L + (long double)np[0];
        long double rd = sqrtl(vd);
        u64 x = (rd >= 18446744073709551615.0L) ? ~0ULL : (u64)rd;
        while ((u128)x * x > V) x--;
        while (x != ~0ULL && (u128)(x + 1) * (x + 1) <= V) x++;
        sp[0] = x;
        u128 rem = V - (u128)x * x;
        np[0] = (u64)rem;
        return (u64)(rem >> 64);
    }
    size_t l = n / 2, h = n - l;
    u64 q = dcSqrtrem(sp + l, np + 2 * l, h);
    if (q) gjbin_sub_n(np + 2 * l, np + 2 * l, sp + l, h);
    GjVec Qv, Rv;
    gjdiv::BzV Qb{nullptr, 0}, Rb{nullptr, 0};
    bool rawQ = (h <= GJBIN_BZ_BASE);
    if (rawQ) gjdiv::divmodRawBzG(np + l, n, sp + l, h, Qb, Rb);
    else sqrtDivRaw(np + l, n, sp + l, h, Qv, Rv);
    const u64 *qp = rawQ ? Qb.p : Qv.data();
    size_t qn = rawQ ? Qb.n : Qv.size();
    const u64 *rp = rawQ ? Rb.p : Rv.data();
    size_t rn = rawQ ? Rb.n : Rv.size();
    for (size_t i = 0; i < h; i++) np[l + i] = (i < rn) ? rp[i] : 0;
    u64 ql = (qn > l) ? qp[l] : 0;
    u64 qtop = q + ql;
    int c = qn ? (int)(qp[0] & 1ULL) : 0;
    for (size_t i = 0; i < l; i++) {
        u64 cur = (i < qn) ? qp[i] : 0;
        u64 nxt = (i + 1 < l && i + 1 < qn) ? qp[i + 1] : 0;
        sp[i] = (cur >> 1) | (nxt << 63);
    }
    sp[l - 1] |= (qtop & 1ULL) << 63;
    q = qtop >> 1;
    if (c) c = (int)gjbin_add_n(np + l, np + l, sp + l, h);
    gjmul::sqrKara(sp, l, np + n);
    u64 br = gjbin_sub_n(np, np, np + n, 2 * l);
    u64 b = q + br;
    if (l == h) {
        c -= (int)b;
    } else {
        u64 v = np[2 * l];
        u64 nb = (v < b) ? 1 : 0;
        np[2 * l] = v - b;
        c -= (int)nb;
    }
    if (c < 0) {
        u64 carry = 0;
        if (q) {
            u64 add = q;
            for (size_t i = l; i < l + h && add; i++) {
                u64 old = sp[i];
                u64 v = old + add;
                add = (v < old) ? 1 : 0;
                sp[i] = v;
            }
            carry = add;
        }
        q = carry;
        u64 cy = 0;
        for (size_t i = 0; i < n; i++) {
            u128 s = (u128)np[i] + ((u128)sp[i] << 1) + cy;
            np[i] = (u64)s;
            cy = (u64)(s >> 64);
        }
        c += (int)cy + (int)(2 * q);
        u64 borrow = 1;
        for (size_t i = 0; i < n && borrow; i++) {
            u64 old = np[i];
            np[i] = old - borrow;
            borrow = (old < borrow) ? 1 : 0;
        }
        c -= (int)borrow;
        u64 b2 = 1;
        for (size_t i = 0; i < n && b2; i++) {
            u64 old = sp[i];
            sp[i] = old - b2;
            b2 = (old < b2) ? 1 : 0;
        }
    }
    return (u64)c;
}
// 顶层无余数版本：仅需平方根时省掉最后一次 l^2 平方与修正。
// 仅用于奇数 n（此时 l = n/2 < h，截断商直接给出精确 floor(sqrt)）。
inline void dcSqrtTopFast(u64 *sp, u64 *np, size_t n) {
    size_t l = n / 2, h = n - l;
    u64 q = dcSqrtrem(sp + l, np + 2 * l, h);
    if (q) gjbin_sub_n(np + 2 * l, np + 2 * l, sp + l, h);
    GjVec Qv;
    gjdiv::BzV Qb{nullptr, 0}, Rb{nullptr, 0};
    const u64 *qp = nullptr;
    size_t qn = 0;
    size_t naA = n, nbB = h;
    while (naA && np[l + naA - 1] == 0) naA--;
    while (nbB && sp[l + nbB - 1] == 0) nbB--;
    bool approxOk = false;
    if (nbB > 48) approxOk = (nbB >= 3) && gjdiv::divVecApproxRaw(np + l, naA, sp + l, nbB, Qv);
    if (approxOk) {
        qp = Qv.data(); qn = Qv.size();
    } else if (nbB <= GJBIN_BZ_BASE) {
        gjdiv::divmodRawBzG(np + l, n, sp + l, h, Qb, Rb);
        qp = Qb.p; qn = Qb.n;
    } else {
        GjVec Q2, R2;
        sqrtDivRaw(np + l, n, sp + l, h, Q2, R2);
        Qv.swap(Q2);
        qp = Qv.data(); qn = Qv.size();
    }
    u64 ql = (qn > l) ? qp[l] : 0;
    u64 qtop = q + ql;
    for (size_t i = 0; i < l; i++) {
        u64 cur = (i < qn) ? qp[i] : 0;
        u64 nxt = (i + 1 < l && i + 1 < qn) ? qp[i + 1] : 0;
        sp[i] = (cur >> 1) | (nxt << 63);
    }
    sp[l - 1] |= (qtop & 1ULL) << 63;
}
inline BigInt isqrtBig(const BigInt &n) {
    if (n.isNeg()) throw std::runtime_error("GJBIN Eval: 负数不能开平方");
    if (n.isZero()) return BigInt();
    size_t nn = n.d.size();
    size_t tn = (nn + 1) / 2;
    if ((tn & 1) == 0) tn++;
    size_t L = 2 * tn;
    size_t off = L - nn;
    unsigned clz = (unsigned)clz64(n.d.back());
    unsigned c = clz / 2;
    unsigned sh = 2 * c;
    GjVec npL(L, 0), sp(tn, 0);
    for (size_t i = 0; i < nn; i++) npL[off + i] = n.d[i];
    if (sh) {
        u64 carry = 0;
        for (size_t i = 0; i < L; i++) {
            u64 v = npL[i];
            npL[i] = (v << sh) | carry;
            carry = v >> (64 - sh);
        }
    }
    dcSqrtTopFast(sp.data(), npL.data(), tn);
    size_t k = off * 32 + c;
    if (k) {
        size_t ls = k / 64, bs = k % 64;
        // 原地右移：从左到右写，源下标 >= 目标下标，尚未被覆盖
        for (size_t i = 0; i < tn; i++) {
            size_t src = i + ls;
            u64 lo = (src < tn) ? sp[src] : 0;
            u64 hi = (bs && src + 1 < tn) ? sp[src + 1] : 0;
            sp[i] = bs ? ((lo >> bs) | (hi << (64 - bs))) : lo;
        }
    }
    while (!sp.empty() && sp.back() == 0) sp.pop_back();
    BigInt r;
    r.d.swap(sp);
    r.neg = false;
    r.norm();
    return r;
}

inline Rat ratPow(const Rat &base, const Rat &e) {
    if (!ratIsInt(e)) throw std::runtime_error("GJBIN Eval: 指数必须是整数");
    bool negE = e.n.isNeg();
    BigInt ea = absVal(e.n);
    if (ea.bitLength() > 24) throw std::runtime_error("GJBIN Eval: 指数太大");
    u64 k = ea.d.empty() ? 0 : ea.d[0];
    if (k > 10000000ULL) throw std::runtime_error("GJBIN Eval: 指数太大");
    BigInt num = powU(base.n, k);
    BigInt den = powU(base.d, k);
    if (negE) {
        if (num.isZero()) throw std::runtime_error("GJBIN Eval: 0 不能取负指数");
        return ratMake(den, num);
    }
    return ratMake(num, den);
}

inline BigInt facU(u64 n) {
    BigInt r(1ULL);
    for (u64 k = 2; k <= n; k++) r.mulSmallInPlace(k);
    return r;
}
inline BigInt doubleFacU(u64 n) {
    BigInt r(1ULL);
    for (u64 k = n; k > 1; k -= 2) r.mulSmallInPlace(k);
    return r;
}
inline BigInt combU(u64 n, u64 k) {
    if (k > n) return BigInt();
    if (k > n - k) k = n - k;
    BigInt r(1ULL);
    for (u64 i = 1; i <= k; i++) {
        r.mulSmallInPlace(n - k + i);
        BigInt q, rr2;
        divmodAbs(r, BigInt(i), q, rr2);
        r = q;
    }
    return r;
}

inline std::string exprNormalize(const std::string &in) {
    std::string out;
    out.reserve(in.size());
    size_t i = 0;
    while (i < in.size()) {
        unsigned char c = (unsigned char)in[i];
        unsigned cp = 0; size_t len = 1;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c >> 5) == 0x6) { cp = c & 0x1Fu; len = 2; }
        else if ((c >> 4) == 0xE) { cp = c & 0x0Fu; len = 3; }
        else if ((c >> 3) == 0x1E) { cp = c & 0x07u; len = 4; }
        else { out.push_back((char)c); i++; continue; }
        if (i + len > in.size()) { out.push_back((char)c); i++; continue; }
        for (size_t k = 1; k < len; k++) cp = (cp << 6) | ((unsigned char)in[i + k] & 0x3Fu);
        if (len == 1) out.push_back((char)cp);
        else if (cp >= 0xFF01 && cp <= 0xFF5E) out.push_back((char)(cp - 0xFEE0));
        else if (cp == 0x3000 || cp == 0x00A0) out.push_back(' ');
        else if (cp == 0x00D7) out.push_back('*');
        else if (cp == 0x00F7) out.push_back('/');
        else if (cp == 0x2212 || cp == 0x2013 || cp == 0x2014) out.push_back('-');
        else { for (size_t k = 0; k < len; k++) out.push_back(in[i + k]); }
        i += len;
    }
    return out;
}

class Parser {
public:
    Parser(const std::string &s, int maxDec) : s_(s), i_(0), maxDec_(maxDec) {}
    Rat run() {
        Rat v = parseAdd();
        skipWs();
        if (i_ < s_.size()) fail("式子里有多余的字符");
        return v;
    }
private:
    const std::string &s_;
    size_t i_;
    int maxDec_;

    void skipWs() {
        while (i_ < s_.size()) {
            char c = s_[i_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') i_++;
            else break;
        }
    }
    void fail(const std::string &msg) {
        throw std::runtime_error("GJBIN Eval: " + msg + " (第 " + std::to_string((long long)i_ + 1) + " 个字符处)");
    }
    static int digitVal(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    Rat parseAdd() {
        Rat v = parseMul();
        for (;;) {
            skipWs();
            if (i_ >= s_.size()) break;
            if (s_[i_] == '+') { i_++; v = ratAdd(v, parseMul()); }
            else if (s_[i_] == '-') { i_++; v = ratSub(v, parseMul()); }
            else break;
        }
        return v;
    }
    Rat parseMul() {
        Rat v = parseUnary();
        for (;;) {
            skipWs();
            if (i_ >= s_.size()) break;
            char c = s_[i_];
            if (c == '*' && i_ + 1 < s_.size() && s_[i_ + 1] == '*') break;
            if (c == '*') { i_++; v = ratMul(v, parseUnary()); }
            else if (c == '/') { i_++; v = ratDivv(v, parseUnary()); }
            else if (c == '%') { i_++; v = ratMod(v, parseUnary()); }
            else break;
        }
        return v;
    }
    Rat parseUnary() {
        skipWs();
        if (i_ < s_.size() && s_[i_] == '+') { i_++; return parseUnary(); }
        if (i_ < s_.size() && s_[i_] == '-') { i_++; return ratNeg(parseUnary()); }
        return parsePower();
    }
    Rat parsePower() {
        Rat base = parsePostfix();
        skipWs();
        if (i_ < s_.size() && s_[i_] == '^') { i_++; return ratPow(base, parseUnary()); }
        if (i_ + 1 < s_.size() && s_[i_] == '*' && s_[i_ + 1] == '*') { i_ += 2; return ratPow(base, parseUnary()); }
        return base;
    }
    Rat parsePostfix() {
        Rat v = parsePrimary();
        for (;;) {
            skipWs();
            if (i_ + 1 < s_.size() && s_[i_] == '!' && s_[i_ + 1] == '!') {
                i_ += 2;
                if (!ratIsInt(v) || v.n.isNeg()) fail("!! 只对非负整数有效");
                if (v.n.bitLength() > 24) fail("!! 的参数太大");
                u64 n = v.n.d.empty() ? 0 : v.n.d[0];
                if (n > 20000ULL) fail("!! 的参数太大");
                v = ratInt(doubleFacU(n));
            } else if (i_ < s_.size() && s_[i_] == '!') {
                i_++;
                if (!ratIsInt(v) || v.n.isNeg()) fail("! 只对非负整数有效");
                if (v.n.bitLength() > 24) fail("阶乘参数太大");
                u64 n = v.n.d.empty() ? 0 : v.n.d[0];
                if (n > 20000ULL) fail("阶乘参数太大");
                v = ratInt(facU(n));
            } else break;
        }
        return v;
    }
    Rat parseNumber() {
        size_t st = i_;
        int base = 10;
        if (s_[i_] == '0' && i_ + 1 < s_.size()) {
            char c1 = s_[i_ + 1];
            if (c1 == 'x' || c1 == 'X') { base = 16; i_ += 2; }
            else if (c1 == 'b' || c1 == 'B') { base = 2; i_ += 2; }
            else if (c1 == 'o' || c1 == 'O') { base = 8; i_ += 2; }
        }
        BigInt v(0);
        bool any = false;
        for (;;) {
            if (i_ >= s_.size()) break;
            char ch = s_[i_];
            if (ch == '_') { i_++; continue; }
            int dv = digitVal(ch);
            if (dv < 0 || dv >= base) break;
            v.mulSmallInPlace((u64)base);
            v.addSmallInPlace((u64)dv);
            any = true;
            i_++;
        }
        if (!any) { i_ = st; fail("数字写法不对"); }
        if (base == 10 && i_ < s_.size() && s_[i_] == '.') {
            i_++;
            BigInt fr(0), pw(1ULL);
            bool any2 = false;
            for (;;) {
                if (i_ >= s_.size()) break;
                char ch = s_[i_];
                if (ch == '_') { i_++; continue; }
                int dv = digitVal(ch);
                if (dv < 0 || dv > 9) break;
                fr.mulSmallInPlace(10);
                fr.addSmallInPlace((u64)dv);
                pw.mulSmallInPlace(10);
                any2 = true;
                i_++;
            }
            if (!any2) fail("小数点后面要跟数字");
            return ratMake(add(mul(v, pw), fr), pw);
        }
        return ratInt(v);
    }
    Rat parsePrimary() {
        skipWs();
        if (i_ >= s_.size()) fail("式子不完整");
        char c = s_[i_];
        if (c == '(' || c == '[' || c == '{') {
            char close = (c == '(') ? ')' : ((c == '[') ? ']' : '}');
            i_++;
            Rat v = parseAdd();
            skipWs();
            if (i_ >= s_.size() || s_[i_] != close) fail("括号不匹配");
            i_++;
            return v;
        }
        if ((c >= '0' && c <= '9') || c == '.') return parseNumber();
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') return parseCall();
        fail("这里只能写数字、函数或括号");
        return Rat();
    }
    Rat parseCall() {
        std::string name;
        while (i_ < s_.size()) {
            char c = s_[i_];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') {
                name.push_back((char)std::tolower((unsigned char)c));
                i_++;
            } else break;
        }
        skipWs();
        if (i_ >= s_.size() || s_[i_] != '(') fail("函数 " + name + " 后面要跟左括号");
        i_++;
        std::vector<Rat> args;
        skipWs();
        if (i_ < s_.size() && s_[i_] == ')') i_++;
        else {
            for (;;) {
                args.push_back(parseAdd());
                skipWs();
                if (i_ < s_.size() && s_[i_] == ',') { i_++; continue; }
                if (i_ < s_.size() && s_[i_] == ')') { i_++; break; }
                fail("函数参数列表没写完");
            }
        }
        return callFunc(name, args);
    }
    BigInt wantInt(const Rat &v, const std::string &fn) {
        if (!ratIsInt(v)) fail(fn + " 的参数必须是整数");
        return v.n;
    }
    u64 wantSmall(const Rat &v, const std::string &fn) {
        BigInt x = wantInt(v, fn);
        if (x.isNeg() || x.bitLength() > 24) fail(fn + " 的参数太大");
        return x.d.empty() ? 0 : x.d[0];
    }
    Rat callFunc(const std::string &name, const std::vector<Rat> &a) {
        if (name == "gcd" || name == "lcm" || name == "pow" || name == "powmod") {
            if (a.size() != 2 && a.size() != 3) fail(name + " 需要 2 个或 3 个参数");
        } else if (name == "min" || name == "max" || name == "mod" || name == "div" || name == "comb") {
            if (a.size() != 2) fail(name + " 需要 2 个参数");
        } else if (name == "fac" || name == "isqrt" || name == "sqrt" || name == "abs" ||
                   name == "isprime" || name == "digits") {
            if (a.size() != 1) fail(name + " 需要 1 个参数");
        } else {
            fail("不认识函数 " + name);
        }
        if (name == "gcd") {
            BigInt g = gcd(wantInt(a[0], name), wantInt(a[1], name));
            return ratInt(g);
        }
        if (name == "lcm") {
            BigInt x = wantInt(a[0], name), y = wantInt(a[1], name);
            if (x.isZero() || y.isZero()) return ratInt(BigInt());
            BigInt g = gcd(x, y);
            BigInt q, rr; divmodAbs(mul(x, y), g, q, rr);
            return ratInt(absVal(q));
        }
        if (name == "pow") return ratPow(a[0], a[1]);
        if (name == "powmod") {
            if (a.size() != 3) fail("powmod 需要 3 个参数");
            BigInt b = wantInt(a[0], name), e = wantInt(a[1], name), m = wantInt(a[2], name);
            if (e.isNeg()) fail("powmod 的指数不能为负");
            if (m.isZero() || m.isNeg()) fail("powmod 的模必须为正");
            return ratInt(powMod(b, e, m));
        }
        if (name == "fac") {
            u64 n = wantSmall(a[0], name);
            if (n > 20000ULL) fail("阶乘参数太大");
            return ratInt(facU(n));
        }
        if (name == "comb") {
            u64 n = wantSmall(a[0], name), k = wantSmall(a[1], name);
            if (n > 1000000ULL) fail("comb 的参数太大");
            return ratInt(combU(n, k));
        }
        if (name == "isqrt") return ratInt(isqrtBig(wantInt(a[0], name)));
        if (name == "sqrt") {
            BigInt x = wantInt(a[0], name);
            if (x.isNeg()) fail("sqrt 的参数不能为负");
            BigInt r = isqrtBig(x);
            if (mul(r, r) == x) return ratInt(r);
            const int prec = maxDec_ > 0 ? maxDec_ : 25;
            BigInt scale = powU(BigInt(10ULL), (u64)prec);
            BigInt X = mul(x, powU(BigInt(10ULL), (u64)(2 * prec)));
            return ratMake(isqrtBig(X), scale);
        }
        if (name == "abs") return ratAbs(a[0]);
        if (name == "min") return ratCmp(a[0], a[1]) <= 0 ? a[0] : a[1];
        if (name == "max") return ratCmp(a[0], a[1]) >= 0 ? a[0] : a[1];
        if (name == "mod") return ratMod(a[0], a[1]);
        if (name == "div") {
            BigInt x = wantInt(a[0], name), y = wantInt(a[1], name);
            if (y.isZero()) fail("div 的除数为 0");
            BigInt q, rr; divmod(x, y, q, rr);
            return ratInt(q);
        }
        if (name == "isprime") {
            BigInt x = wantInt(a[0], name);
            return ratInt(BigInt(isProbablePrime(x, 25) ? 1ULL : 0ULL));
        }
        if (name == "digits") {
            BigInt x = absVal(wantInt(a[0], name));
            return ratInt(BigInt((u64)x.toDec().size()));
        }
        fail("不认识函数 " + name);
        return Rat();
    }
};

} // namespace expr

// 结果必须是整数, 否则抛 std::runtime_error
inline BigInt Eval(const std::string &expression) {
    std::string s = expr::exprNormalize(expression);
    if (s.empty()) return BigInt();
    expr::Parser p(s, 50);
    expr::Rat v = p.run();
    if (!expr::ratIsInt(v))
        throw std::runtime_error("GJBIN Eval: 结果不是整数, 用 EvalStr 取小数或 EvalFrac 取分数");
    return v.n;
}
inline BigInt Eval(const char *expression) { return Eval(std::string(expression ? expression : "")); }

// 小数形式 (默认 50 位), 出错返回 "ERR: ..."
inline std::string EvalStr(const std::string &expression, int maxDec) {
    try {
        std::string s = expr::exprNormalize(expression);
        if (s.empty()) return std::string("0");
        expr::Parser p(s, maxDec);
        expr::Rat v = p.run();
        return expr::ratFormat(v, maxDec);
    } catch (const std::exception &ex) {
        return std::string("ERR: ") + ex.what();
    }
}
inline std::string EvalStr(const std::string &expression) { return EvalStr(expression, 50); }
inline std::string EvalStr(const char *expression) { return EvalStr(std::string(expression ? expression : ""), 50); }

// 分数形式: "3" 或 "-1/2", 永不丢精度
inline std::string EvalFrac(const std::string &expression) {
    try {
        std::string s = expr::exprNormalize(expression);
        if (s.empty()) return std::string("0");
        expr::Parser p(s, 50);
        expr::Rat v = p.run();
        return expr::ratFrac(v);
    } catch (const std::exception &ex) {
        return std::string("ERR: ") + ex.what();
    }
}
inline std::string EvalFrac(const char *expression) { return EvalFrac(std::string(expression ? expression : "")); }

// ============================================================
//  GPU 并行接口（受 GJBIN_ENABLE_CUDA 控制，默认不启用）
//    编译期：-DGJBIN_ENABLE_CUDA=1 并把 dashu_cuda.cu 一起编译/链接。
//    运行期：默认关闭；Enabled() 为 false 时所有普通运算都走 CPU。
//            Enable() 后，规模达到 GJBIN_CUDA_MIN_LIMBS 的乘/平方才会
//            自动改走 GPU；Disable() 随时关回 CPU。
//    显式入口 Gpu::Mul / Gpu::MulBatch 不受自动开关影响（只要卡可用）。
// ============================================================
#if GJBIN_ENABLE_CUDA
namespace Gpu {

// 有没有可用的 NVIDIA 设备（会真的初始化一次 CUDA）
inline bool Available() { return gjbin_cuda_probe() == 0; }
// 自动分流当前是否开启（默认 false：调用函数时不启用 GPU）
inline bool Enabled() { return gjbin_cuda_enabled() != 0; }
// 手动开关
inline void SetEnabled(bool on) { gjbin_cuda_set_enabled(on ? 1 : 0); }
inline void Enable() { gjbin_cuda_set_enabled(1); }
inline void Disable() { gjbin_cuda_set_enabled(0); }
// 释放本线程占的显存（缓冲 + 旋转因子表），下次用到会自动重申请
inline void Release() { gjbin_cuda_release(); }

// 一行人类可读的显卡信息；没有可用 GPU 时返回 "GPU: none"
inline std::string Info() {
    char name[160] = {0};
    int sm = 0, ccM = 0, ccM2 = 0, thr = 0;
    long long memMB = 0;
    if (gjbin_cuda_info(name, 160, &sm, &memMB, &ccM, &ccM2, &thr) != 0)
        return std::string("GPU: none");
    char buf[768];
    std::snprintf(buf, sizeof(buf), "%s | SM %d | %lld MB | sm_%d%d | %d threads/SM",
                  name, sm, memMB, ccM, ccM2, thr);
    return std::string(buf);
}

// 显式 GPU 乘法：成功返回 true 并写 out（带符号），失败返回 false（由调用方回退 CPU）
inline bool Mul(const BigInt &a, const BigInt &b, BigInt &out) {
    if (!gpu_detail::deviceOk()) return false;
    bool square = (&a == &b);
    BigInt r;
    if (!gpu_detail::callMul(a, b, square, true, r)) return false;
    r.neg = (a.neg != b.neg) && !r.isZero();
    out = r;
    return true;
}
// 显式 GPU 乘法的值返回版：失败自动回退 CPU（结果保证正确）
inline BigInt Mul(const BigInt &a, const BigInt &b) {
    BigInt r;
    if (Mul(a, b, r)) return r;
    return mul(a, b);
}

// 一批乘法：out[i] = A[i] * B[i], i < min(A.size(), B.size())
//   按变换长度分类后分批交给 gjbin_cuda_batch_mul；GPU 失败的任务回退 CPU。
//   返回成功算出的个数；-1 表示入参为空。
inline int MulBatch(const std::vector<BigInt> &A, const std::vector<BigInt> &B,
                    std::vector<BigInt> &out, int maxJobs = 0) {
    int m = (int)(A.size() < B.size() ? A.size() : B.size());
    if (m <= 0) return -1;
    out.resize((size_t)m);
    int chunk = (maxJobs > 0) ? maxJobs : GJBIN_CUDA_BATCH_MAX;
    if (chunk < 1) chunk = 1;
    if (chunk > 64) chunk = 64;
    const bool gpu = gpu_detail::deviceOk();

    // 按变换长度 n 归类
    std::vector<int> ns(m, 0), ids;
    std::vector<int> uniq;
    std::vector<char> got((size_t)m, 0);
    for (int i = 0; i < m; i++) {
        if (A[(size_t)i].isZero() || B[(size_t)i].isZero()) { out[(size_t)i] = BigInt(); got[(size_t)i] = 1; continue; }
        int la = (int)A[(size_t)i].d.size(), lb = (int)B[(size_t)i].d.size();
        int n = gpu_detail::transformLen((size_t)la, (size_t)lb);
        if (n > (1 << 21)) continue;
        ns[(size_t)i] = n;
        bool seen = false;
        for (size_t j = 0; j < uniq.size(); j++) if (uniq[j] == n) { seen = true; break; }
        if (!seen) uniq.push_back(n);
    }
    for (size_t g = 0; g < uniq.size(); g++) {
        std::vector<int> pick;
        for (int i = 0; i < m; i++) if (ns[(size_t)i] == uniq[g]) pick.push_back(i);
        for (size_t base = 0; base < pick.size(); base += (size_t)chunk) {
            size_t end = base + (size_t)chunk; if (end > pick.size()) end = pick.size();
            int jobs = (int)(end - base);
            int lda = 1, ldb = 1, n = uniq[g];
            for (size_t t = base; t < end; t++) {
                int i2 = pick[t];
                int la = (int)A[(size_t)i2].d.size(), lb = (int)B[(size_t)i2].d.size();
                if (la > lda) lda = la;
                if (lb > ldb) ldb = lb;
            }
            GjVec pa((size_t)lda * jobs, 0), pb((size_t)ldb * jobs, 0);
            std::vector<int> las((size_t)jobs, 0), lbs((size_t)jobs, 0);
            for (int j = 0; j < jobs; j++) {
                int i2 = pick[(size_t)(base + (size_t)j)];
                int la = (int)A[(size_t)i2].d.size(), lb = (int)B[(size_t)i2].d.size();
                las[(size_t)j] = la; lbs[(size_t)j] = lb;
                std::memcpy(&pa[(size_t)j * lda], A[(size_t)i2].d.data(), (size_t)la * sizeof(u64));
                std::memcpy(&pb[(size_t)j * ldb], B[(size_t)i2].d.data(), (size_t)lb * sizeof(u64));
            }
            int ldo = n + 4;
            GjVec po((size_t)ldo * jobs, 0);
            std::vector<int> olens((size_t)jobs, 0);
            int rc = -1;
            if (gpu)
                rc = gjbin_cuda_batch_mul(pa.data(), las.data(), pb.data(), lbs.data(),
                                          jobs, lda, ldb, n, 0, po.data(), ldo, olens.data());
            if (rc == 0) {
                for (int j = 0; j < jobs; j++) {
                    int i2 = pick[(size_t)(base + (size_t)j)];
                    if (olens[(size_t)j] < 0) continue;
                    BigInt r;
                    r.d.assign(po.begin() + (size_t)j * ldo, po.begin() + (size_t)j * ldo + olens[(size_t)j]);
                    r.norm();
                    r.neg = (A[(size_t)i2].neg != B[(size_t)i2].neg) && !r.isZero();
                    out[(size_t)i2] = r;
                    got[(size_t)i2] = 1;
                }
            }
        }
    }
    // 兜底：零、规模超限、GPU 失败的任务一律 CPU 算
    for (int i = 0; i < m; i++) {
        if (got[(size_t)i]) continue;
        out[(size_t)i] = mul(A[(size_t)i], B[(size_t)i]);
    }
    return m;
}

} // namespace Gpu
#endif

// ============================================================
//  兼容旧十进制版（dashu.h）的常用大写 / 便利名
//    全部是薄包装，直接转调本头已有实现，不含新逻辑。
// ============================================================
inline bool IsZero(const BigInt &x) { return x.isZero(); }
inline bool IsOne(const BigInt &x) { return x.isOne(); }
inline bool IsOdd(const BigInt &x) { return x.isOdd(); }
inline bool IsEven(const BigInt &x) { return x.isEven(); }
inline bool IsPositive(const BigInt &x) { return !x.neg && !x.isZero(); }
inline bool IsNegative(const BigInt &x) { return x.neg && !x.isZero(); }
inline int  Sign(const BigInt &x) { return x.isZero() ? 0 : (x.neg ? -1 : 1); }
inline BigInt Abs(const BigInt &x) { return absVal(x); }
inline BigInt Min(const BigInt &a, const BigInt &b) { return cmp(a, b) <= 0 ? a : b; }
inline BigInt Max(const BigInt &a, const BigInt &b) { return cmp(a, b) >= 0 ? a : b; }
inline void Swap(BigInt &a, BigInt &b) { std::swap(a, b); }
inline std::string ToString(const BigInt &x) { return x.toDec(); }
inline BigInt ToBigInt(const std::string &s) { return BigInt(s); }
inline bool TryParse(const std::string &s, BigInt &out) {
    try { out = BigInt(s); return true; } catch (...) { return false; }
}
inline int DigitCount(const BigInt &x) {
    std::string s = x.toDec();
    int n = (int)s.size();
    if (!s.empty() && s[0] == '-') n--;
    return n > 0 ? n : 1;
}
inline int DigitSum(const BigInt &x) {
    std::string s = x.toDec();
    int sum = 0;
    for (size_t i = 0; i < s.size(); i++) if (s[i] >= '0' && s[i] <= '9') sum += s[i] - '0';
    return sum;
}
inline BigInt Isqrt(const BigInt &n) { return expr::isqrtBig(absVal(n)); }

} // namespace gjbin

#endif // GJDJF_BIN_H
