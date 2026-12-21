// ============================================================
//  dashu_bin.h �� ˫�ں˴�������
//  �������л���
//    - Ĭ�ϣ�GJ_DECIMAL_KERNEL=0����base 2^64 �������ں�
//    - -DGJ_DECIMAL_KERNEL=1��base 10^9 ʮ�����ں�
//  �����ں˹��� gjbin �����ռ�� BigInt ���� API��
// ============================================================
#ifndef GJDJF_BIN_H
#define GJDJF_BIN_H

#ifndef GJ_DECIMAL_KERNEL
#define GJ_DECIMAL_KERNEL 0
#endif

#if GJ_DECIMAL_KERNEL

// ============================================================
// ʮ���ƴ������ںˣ�base 10^9��
// ˵����
//   - ÿ�� limb �� 9 λʮ���ƣ���λ��ǰ��d[0] �������á�
//   - ��������ں˹��� gjbin �����ռ�͹��� BigInt API��
//   - ģ�飺�������㡢��λ��λ��ȡ�����ۡ����ݷ�װ��
// ============================================================
 


#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <deque>
#include <functional>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3,unroll-loops")
#if (defined(__x86_64__) || defined(__amd64__)) && !defined(GJ_NO_CPU_NATIVE)
#if __GNUC__ >= 12
#pragma GCC target("avx2,bmi,bmi2,tune=alderlake")
#else
#pragma GCC target("avx2,bmi,bmi2")
#endif
#endif
#endif

#ifndef GJ_CAP_DIGITS
#define GJ_CAP_DIGITS 19327352823LL
#endif
#ifndef GJ_INPUT_CAP
#define GJ_INPUT_CAP 19327352823LL
#endif
#ifndef GJ_RESULT_CAP
#define GJ_RESULT_CAP 19327352823LL
#endif
#ifndef GJ_CAP
#define GJ_CAP (((GJ_CAP_DIGITS) + 8) / 9)    
#endif

static_assert(GJ_CAP_DIGITS > 0 && GJ_INPUT_CAP > 0 && GJ_RESULT_CAP > 0,
              "GJDJF: caps must be positive");
 
static_assert((long long)GJ_CAP * 9 >= (long long)GJ_CAP_DIGITS,
              "GJDJF: GJ_CAP (limbs) is too small for GJ_CAP_DIGITS");
 
static_assert((long long)GJ_CAP * 9 <= (long long)GJ_CAP_DIGITS + 9,
              "GJDJF: GJ_CAP (limbs) is inconsistent with GJ_CAP_DIGITS");

#ifndef GJ_ENABLE_EXTENDED
#define GJ_ENABLE_EXTENDED 1
#endif
#ifndef GJ_UNLIMITED_PRECISION
#define GJ_UNLIMITED_PRECISION 1
#endif

#ifndef GJ_NTT_THRESHOLD
#define GJ_NTT_THRESHOLD 176
#endif
 
 
#ifndef GJ_NTT_CACHE_LIMIT
#define GJ_NTT_CACHE_LIMIT 16777216
#endif

#ifndef GJ_ENABLE_CUDA
#define GJ_ENABLE_CUDA 0
#endif
#ifndef GJ_CUDA_MIN_LIMBS
#define GJ_CUDA_MIN_LIMBS 4096
#endif
#ifndef GJ_CUDA_BATCH_MAX
#define GJ_CUDA_BATCH_MAX 32
#endif

#if GJ_ENABLE_CUDA
 
extern "C" {
int  gjcuda_probe(void);
int  gjcuda_info(char *name, int nameLen, int *smCount, long long *memMB,
                 int *ccMajor, int *ccMinor, int *maxThreadsPerSM);
int  gjcuda_mul(const unsigned *a, int la, const unsigned *b, int lb,
                unsigned *out, int *outLen, int square);
int  gjcuda_mul_high(const unsigned *a, int la, const unsigned *b, int lb,
                     unsigned *out, int *outLen, int drop, int square);
int  gjcuda_batch_mul(const unsigned *A, const int *la, const unsigned *B, const int *lb,
                      int jobs, int lda, int ldb, int n, int square,
                      unsigned *out, int ldo, int *outLens);
int  gjcuda_last_error(void);
void gjcuda_release(void);
extern int gjcuda_g_enabled;       
int  gjcuda_set_enabled(int on);
int  gjcuda_enabled(void);
}
#endif

namespace gjbin {

#ifndef GJ_OPEN_MEMBERS
#define GJ_OPEN_MEMBERS 0
#endif

 
struct GJPoolCache {
    struct Block { void *p; size_t bytes; };
    std::vector<Block> c;
    ~GJPoolCache() { for (size_t i = 0; i < c.size(); i++) ::operator delete(c[i].p); }
};
struct GJPool {
    static GJPoolCache &cache() { static thread_local GJPoolCache cc; return cc; }
    static void *alloc(size_t bytes) {
        GJPoolCache &cc = cache();
        for (size_t i = 0; i < cc.c.size(); i++) if (cc.c[i].bytes == bytes) {
            void *p = cc.c[i].p; cc.c[i] = cc.c.back(); cc.c.pop_back(); return p;
        }
        return ::operator new(bytes);
    }
    static void dealloc(void *p, size_t bytes) {
        GJPoolCache &cc = cache();
        size_t total = 0;
        for (size_t i = 0; i < cc.c.size(); i++) total += cc.c[i].bytes;
        if (cc.c.size() < 48 && total + bytes <= (size_t)1024 * 1024 * 1024) {
            GJPoolCache::Block b; b.p = p; b.bytes = bytes; cc.c.push_back(b);
        } else ::operator delete(p);
    }
};
template<class T> struct GJPoolAlloc {
    typedef T value_type;
    GJPoolAlloc() noexcept {}
    template<class U> GJPoolAlloc(const GJPoolAlloc<U>&) noexcept {}
    template<class U> struct rebind { typedef GJPoolAlloc<U> other; };
    T *allocate(size_t n) { return (T*)GJPool::alloc(n * sizeof(T)); }
    void deallocate(T *p, size_t n) noexcept { GJPool::dealloc((void*)p, n * sizeof(T)); }
    void construct(T *p) { ::new((void*)p) T; }
    template<class U, class... A> void construct(U *p, A&&...a) { ::new((void*)p) U(std::forward<A>(a)...); }
    template<class U> void destroy(U *p) { p->~U(); }
    bool operator==(const GJPoolAlloc&) const noexcept { return true; }
    bool operator!=(const GJPoolAlloc&) const noexcept { return false; }
};
typedef unsigned int GJu32;
typedef std::vector<GJu32, GJPoolAlloc<GJu32> > u32vec;

 
// ʮ���ƴ��������壺���� + base 10^9 limb ���顣
struct BigInt {
    static const int CAP = GJ_CAP;
#if GJ_OPEN_MEMBERS
public:
#else
private:
#endif
    u32vec d;    
    int  len;                       
    bool neg;

public:
     
     
    struct Priv {
        static u32vec       &D(BigInt &x)       { return x.d; }
        static const u32vec &D(const BigInt &x) { return x.d; }
        static int  &L(BigInt &x)                                  { return x.len; }
        static int   L(const BigInt &x)                            { return x.len; }
        static bool &N(BigInt &x)                                  { return x.neg; }
        static bool  N(const BigInt &x)                            { return x.neg; }
    };

    BigInt() : len(1), neg(false) { d.assign(2, 0); }
    BigInt(int v) : BigInt((long long)v) {}
    BigInt(long long v);
    BigInt(const std::string &s);
    explicit BigInt(const char *s) : BigInt(std::string(s ? s : "0")) {}
    BigInt(unsigned long long v);
    BigInt(unsigned int v) : BigInt((unsigned long long)v) {}
    std::string toDec() const;
    bool isNeg() const;
    bool isEven() const;
    size_t bitLength() const;
    unsigned long long ctz() const;
    bool getBit(size_t) const;
    void shlBitsInPlace(size_t);
    void shrBitsInPlace(size_t);

    bool isZero() const { return len == 1 && d[1] == 0; }
    int  isOdd() const  { return (int)(d[1] & 1u); }    
    int  isOne() const  { return len == 1 && d[1] == 1; }
    int  digits() const;                                
    std::string str() const;
    void dump() const { std::cout << str() << std::endl; }

     
    bool valid() const {
        if (len < 1) return false;
        if ((int)d.size() <= len) return false;
        for (int i = 1; i <= len; i++)
            if (d[(std::size_t)i] >= 1000000000u) return false;    
        if (len > 1 && d[(std::size_t)len] == 0) return false;     
        if (neg && isZero()) return false;                         
        return true;
    }
};

 
inline int    cmpAbs(const BigInt &a, const BigInt &b);
inline int    cmp   (const BigInt &a, const BigInt &b);
inline BigInt add   (const BigInt &a, const BigInt &b);
inline BigInt sub   (const BigInt &a, const BigInt &b);
inline BigInt mul   (const BigInt &a, const BigInt &b);
inline BigInt mulSqr(const BigInt &a);
inline BigInt div   (const BigInt &a, const BigInt &b);
inline BigInt mod   (const BigInt &a, const BigInt &b);
inline BigInt pow   (const BigInt &a, const BigInt &b);

 
inline BigInt operator+(const BigInt &a, const BigInt &b) { return add(a, b); }
inline BigInt operator-(const BigInt &a, const BigInt &b) { return sub(a, b); }
inline BigInt operator*(const BigInt &a, const BigInt &b) { return mul(a, b); }
inline BigInt operator/(const BigInt &a, const BigInt &b) { return div(a, b); }
inline BigInt operator%(const BigInt &a, const BigInt &b) { return mod(a, b); }
inline BigInt operator^(const BigInt &a, const BigInt &b) { return pow(a, b); }
inline BigInt operator-(const BigInt &a) {
    BigInt r = a; if (!r.isZero()) BigInt::Priv::N(r) = !BigInt::Priv::N(r); return r;
}
inline BigInt abs(const BigInt &a) { BigInt r = a; BigInt::Priv::N(r) = false; return r; }
inline bool operator==(const BigInt &a, const BigInt &b) { return cmp(a, b) == 0; }
inline bool operator!=(const BigInt &a, const BigInt &b) { return cmp(a, b) != 0; }
inline bool operator< (const BigInt &a, const BigInt &b) { return cmp(a, b) <  0; }
inline bool operator> (const BigInt &a, const BigInt &b) { return cmp(a, b) >  0; }
inline bool operator<=(const BigInt &a, const BigInt &b) { return cmp(a, b) <= 0; }
inline bool operator>=(const BigInt &a, const BigInt &b) { return cmp(a, b) >= 0; }

 
inline BigInt &operator+=(BigInt &a, const BigInt &b) { a = add(a, b); return a; }
inline BigInt &operator-=(BigInt &a, const BigInt &b) { a = sub(a, b); return a; }
inline BigInt &operator*=(BigInt &a, const BigInt &b) { a = mul(a, b); return a; }
inline BigInt &operator/=(BigInt &a, const BigInt &b) { a = div(a, b); return a; }
inline BigInt &operator%=(BigInt &a, const BigInt &b) { a = mod(a, b); return a; }
inline BigInt &operator^=(BigInt &a, const BigInt &b) { a = pow(a, b); return a; }

inline BigInt &operator++(BigInt &a)                { a = add(a, BigInt(1)); return a; }
inline BigInt  operator++(BigInt &a, int)           { BigInt t = a; a = add(a, BigInt(1)); return t; }
inline BigInt &operator--(BigInt &a)                { a = sub(a, BigInt(1)); return a; }
inline BigInt  operator--(BigInt &a, int)           { BigInt t = a; a = sub(a, BigInt(1)); return t; }
inline BigInt  operator+(const BigInt &a)           { return a; }    

 
inline bool IsZero(const BigInt &x)     { return x.isZero(); }
inline bool IsOne(const BigInt &x)      { return x.isOne(); }
inline bool IsEven(const BigInt &x)     { return !x.isOdd(); }
inline bool IsOdd(const BigInt &x)      { return x.isOdd() != 0; }
inline bool IsPositive(const BigInt &x) { return !BigInt::Priv::N(x) && !x.isZero(); }
inline bool IsNegative(const BigInt &x) { return BigInt::Priv::N(x)  && !x.isZero(); }
inline int  Sign(const BigInt &x)       { return x.isZero() ? 0 : (BigInt::Priv::N(x) ? -1 : 1); }
inline int  DigitCount(const BigInt &x) { return x.digits(); }    
inline int  DigitSum(const BigInt &x);                            
inline BigInt Abs(const BigInt &x) { return abs(x); }
inline BigInt Min(const BigInt &a, const BigInt &b) { return cmp(a, b) <= 0 ? a : b; }
inline BigInt Max(const BigInt &a, const BigInt &b) { return cmp(a, b) >= 0 ? a : b; }
inline void   Swap(BigInt &a, BigInt &b) { std::swap(a, b); }
inline std::string ToString(const BigInt &x) { return x.str(); }
inline BigInt ToBigInt(const std::string &s) { return BigInt(s); }

 
inline bool TryParse(const std::string &s, BigInt &out) {
    try { out = BigInt(s); return true; } catch (...) { return false; }
}
 
inline BigInt ParseOr(const std::string &s, const BigInt &def) {
    BigInt v;
    return TryParse(s, v) ? v : def;
}

 
inline BigInt operator""_bi(const char *s, std::size_t) { return BigInt(std::string(s)); }

inline std::ostream &operator<<(std::ostream &os, const BigInt &x);
inline std::istream &operator>>(std::istream &is, BigInt &x);

 
inline std::string Plu(const std::string &a, const std::string &b);
inline std::string Sub(const std::string &a, const std::string &b);
inline std::string Mul(const std::string &a, const std::string &b);
inline std::string Div(const std::string &a, const std::string &b);
inline std::string Mod(const std::string &a, const std::string &b);
inline std::string Pow(const std::string &a, const std::string &b);

 
inline std::string jia      (const std::string &a, const std::string &b);
inline std::string jian     (const std::string &a, const std::string &b);
inline std::string cheng    (const std::string &a, const std::string &b);
inline std::string chu      (const std::string &a, const std::string &b);
inline std::string quyu     (const std::string &a, const std::string &b);
inline std::string chengfang(const std::string &a, const std::string &b);
inline std::string chengfang1(const std::string &a, const std::string &b);
inline BigInt      jia      (const BigInt &a, const BigInt &b);
inline BigInt      jian     (const BigInt &a, const BigInt &b);
inline BigInt      cheng    (const BigInt &a, const BigInt &b);
inline BigInt      chu      (const BigInt &a, const BigInt &b);
inline BigInt      quyu     (const BigInt &a, const BigInt &b);
inline BigInt      chengfang(const BigInt &a, const BigInt &b);
inline BigInt      chengfang1(const BigInt &a, const BigInt &b);

 
#if GJ_ENABLE_EXTENDED
inline bool        IsPrime(const BigInt &n);
inline bool        IsPrime(const std::string &s);
inline bool        IsPrime(long long v);
inline BigInt      Gcd(BigInt a, BigInt b);
inline std::string Gcd(const std::string &a, const std::string &b);
inline long long   Gcd(long long a, long long b);
inline BigInt      Lcm(const BigInt &a, const BigInt &b);
inline std::string Lcm(const std::string &a, const std::string &b);
inline long long   Lcm(long long a, long long b);
inline BigInt      Fac(long long n);
inline BigInt      Fac(const BigInt &n);
inline std::string Fac(const std::string &s);
inline BigInt      Isqrt(const BigInt &n);
inline long long   Isqrt(long long v);
inline std::string Sqrt(const std::string &s);
inline std::string ModPow(const std::string &a, const std::string &e, const std::string &m);
inline long long   ModPow(long long a, long long e, long long m);
inline BigInt      PowMod(const BigInt &a, const BigInt &e, const BigInt &m);
inline std::string Comb(const std::string &ns, const std::string &ms);
inline std::string ToBase(BigInt n, int base);
inline BigInt      FromBase(const std::string &s, int base);
inline std::string dec_to_base(const std::string &dec, int base);
inline std::string base_to_dec(const std::string &s, int base);
inline std::vector<std::string> SortNum(std::vector<std::string> v);
inline int         FindNum(const std::vector<std::string> &sortedV, const std::string &key);
inline std::string KthNum(std::vector<std::string> v, int k);
#endif    
 
inline std::pair<BigInt, BigInt> DivMod(const BigInt &a, const BigInt &b);
inline bool DivMod(const std::string &a, const std::string &b,
                   std::string &q, std::string &r);

namespace GJ_ {

typedef long long          i64;
typedef unsigned long long u64;
typedef unsigned int       u32;

const u32 BASE     = 1000000000u;    
const int BASEDIG  = 9;

 
inline void ensure(u32vec &d, int need) {
    if ((int)d.size() < need) d.resize((std::size_t)need, 0);
}
inline void ensureRaw(u32vec &d, int need) {
    if ((int)d.size() < need) d.resize((std::size_t)need);
}

 
inline void trim(BigInt &x) {
    while (BigInt::Priv::L(x) > 1 && BigInt::Priv::D(x)[BigInt::Priv::L(x)] == 0) BigInt::Priv::L(x)--;
    if (x.isZero()) BigInt::Priv::N(x) = false;
}

inline BigInt absVal(const BigInt &a) { BigInt r = a; BigInt::Priv::N(r) = false; return r; }

inline BigInt zero() { return BigInt(); }
inline BigInt one()  { return BigInt(1); }
inline BigInt two()  { return BigInt(2); }

 
inline void checkCap(int need, const char *what) {
#if GJ_UNLIMITED_PRECISION
    if (need < 0)
        throw std::overflow_error(std::string("GJDJF: size overflow (") + what + ")");
#else
    if (need + 2 >= BigInt::CAP)
        throw std::overflow_error(std::string("GJDJF: overflow (") + what + ")");
#endif
}

 
inline void checkResult(long long needDigits, const char *what) {
#if GJ_UNLIMITED_PRECISION
    (void)needDigits; (void)what;
#else
    if (needDigits > (long long)GJ_RESULT_CAP)
        throw std::overflow_error(std::string("GJDJF: result exceeds ")
                                  + std::to_string((long long)GJ_RESULT_CAP)
                                  + " digits (" + what + ")");
#endif
}

 
inline int limbDigits(u32 v) {
    int k = 1;
    while (v >= 10u) { v /= 10u; k++; }
    return k;
}

 
inline u32 pow10u(int k) {
    static const u32 t[10] = {1u,10u,100u,1000u,10000u,100000u,
                              1000000u,10000000u,100000000u,1000000000u};
    return t[k];
}

 
inline BigInt powBaseLimb(int k) {
    BigInt r;
    GJ_::ensure(BigInt::Priv::D(r), k + 2);
    BigInt::Priv::L(r) = k + 1;
    BigInt::Priv::D(r)[k + 1] = 1;
    return r;
}

 
inline BigInt shiftL10(const BigInt &x, int k);
 
inline BigInt shiftR10(const BigInt &x, int k);
 
inline BigInt lowDigits(const BigInt &x, int k);
 
inline BigInt mulSmall(const BigInt &a, unsigned long long m);
 
inline u64 topDigits(const BigInt &x, int t, int &sh);
 
inline bool fitsU64(const BigInt &x, u64 &out);
 
inline void divmodSmall(const BigInt &a, u32 m, BigInt &q, u32 &rem);

}  

inline int BigInt::digits() const {
    if (len == 1 && d[1] == 0) return 1;
    return (len - 1) * GJ_::BASEDIG + GJ_::limbDigits(d[len]);
}

inline BigInt::BigInt(long long v) : len(1), neg(false) {
     
     
    if (v == 0) { d.assign(2, 0); return; }
    unsigned long long u;
    if (v < 0) { neg = true; u = (unsigned long long)(-(v + 1)) + 1ULL; }
    else       { u = (unsigned long long)v; }
    int i = 0;
    unsigned long long t = u;
    while (t) { t /= GJ_::BASE; i++; }
    d.assign((std::size_t)i + 2, 0);
    for (int k = 1; k <= i; k++) { d[(std::size_t)k] = (unsigned int)(u % GJ_::BASE); u /= GJ_::BASE; }
    len = i;
}

inline BigInt::BigInt(const std::string &s) : len(1), neg(false) {
    d.assign(2, 0);
    int p = 0;
    if (!s.empty() && (s[0] == '-' || s[0] == '+')) { neg = (s[0] == '-'); p = 1; }
    for (int i = p; i < (int)s.size(); i++)
        if (s[i] < '0' || s[i] > '9')
            throw std::invalid_argument(std::string("GJDJF: illegal char '") + s[i] + "'");
    if (p >= (int)s.size()) throw std::invalid_argument("GJDJF: empty number");
    while (p < (int)s.size() && s[p] == '0') p++;
    int n = (int)s.size() - p;
    if (n <= 0) { len = 1; d[1] = 0; neg = false; return; }
    int m = (n + GJ_::BASEDIG - 1) / GJ_::BASEDIG;
    d.assign((std::size_t)m + 2, 0);       
    len = m;
    int idx = (int)s.size();
    for (int i = 1; i <= m; i++) {
        int lo = idx - GJ_::BASEDIG;
        if (lo < p) lo = p;
        unsigned int v = 0;
        for (int k = lo; k < idx; k++) v = v * 10u + (unsigned int)(s[k] - '0');
        d[i] = v;
        idx = lo;
    }
    if (isZero()) neg = false;
}

 
inline std::string BigInt::str() const {
    std::string r;
    r.reserve((std::size_t)digits() + 2);
    if (neg && !isZero()) r += '-';
    char buf[16];
    {    
        unsigned int v = d[len];
        int q = 0;
        if (v == 0) buf[q++] = '0';
        while (v) { buf[q++] = (char)('0' + (int)(v % 10u)); v /= 10u; }
        while (q) r += buf[--q];
    }
    for (int i = len - 1; i >= 1; i--) {
        unsigned int v = d[i];
        for (int k = 8; k >= 0; k--) { buf[k] = (char)('0' + (int)(v % 10u)); v /= 10u; }
        r.append(buf, GJ_::BASEDIG);
    }
    return r;
}

inline int DigitSum(const BigInt &x) {
    int s = 0;
    for (int i = 1; i <= BigInt::Priv::L(x); i++) {
        unsigned int v = BigInt::Priv::D(x)[i];
        while (v) { s += (int)(v % 10u); v /= 10u; }
    }
    return s;
}

inline int cmpAbs(const BigInt &a, const BigInt &b) {
    if (BigInt::Priv::L(a) != BigInt::Priv::L(b)) return BigInt::Priv::L(a) > BigInt::Priv::L(b) ? 1 : -1;
    for (int i = BigInt::Priv::L(a); i >= 1; i--)
        if (BigInt::Priv::D(a)[i] != BigInt::Priv::D(b)[i]) return BigInt::Priv::D(a)[i] > BigInt::Priv::D(b)[i] ? 1 : -1;
    return 0;
}
inline int cmp(const BigInt &a, const BigInt &b) {
    bool an = BigInt::Priv::N(a) && !a.isZero();
    bool bn = BigInt::Priv::N(b) && !b.isZero();
    if (an != bn) return an ? -1 : 1;
    int c = cmpAbs(a, b);
    return an ? -c : c;
}

 
// NTT ��˷�����ʵ�֡�
namespace GJ_NTT { void parRunCb(int total, const std::function<void(int,int)> &f); }

inline BigInt addAbs(const BigInt &a, const BigInt &b) {
    using namespace GJ_;
    const int la = BigInt::Priv::L(a), lb = BigInt::Priv::L(b);
    const int n = la > lb ? la : lb;
    checkCap(n + 1, "add");
    BigInt r;
    ensureRaw(BigInt::Priv::D(r), n + 3);
    u32 *rp = BigInt::Priv::D(r).data();
    const u32 *ap = BigInt::Priv::D(a).data(), *bp = BigInt::Priv::D(b).data();
    const int mn = la < lb ? la : lb;
    const u32 BS = (u32)BASE;
    if (n < 200000) {
        u32 carry = 0;
        int i = 1;
        for (; i <= mn; i++) { u32 x = ap[i] + bp[i] + carry; u32 c = x >= BS; rp[i] = x - c * BS; carry = c; }
        const u32 *L = la >= lb ? ap : bp;
        for (; i <= n; i++) { u32 x = L[i] + carry; u32 c = x >= BS; rp[i] = x - c * BS; carry = c; }
        BigInt::Priv::L(r) = n;
        if (carry) { ensureRaw(BigInt::Priv::D(r), n + 3); rp[++BigInt::Priv::L(r)] = 1; }
        return r;
    }
    const int BLK = (n + 15) / 16;
    int nb = (n + BLK - 1) / BLK;
    std::vector<unsigned char> c0((size_t)nb), cmax((size_t)nb), inc((size_t)nb), allmax((size_t)nb);
    auto runPass = [&](int b) {
        int lo = 1 + b * BLK, hi = lo + BLK - 1; if (hi > n) hi = n;
        u32 carry = 0; bool am = true;
        int i = lo;
        int e1 = hi < mn ? hi : mn;
        for (; i <= e1; i++) { u32 x = ap[i] + bp[i] + carry; u32 c = x >= BS; u32 v = x - c * BS; rp[i] = v; carry = c; if (v != BS - 1) am = false; }
        const u32 *L = la >= lb ? ap : bp;
        for (; i <= hi; i++) { u32 x = L[i] + carry; u32 c = x >= BS; u32 v = x - c * BS; rp[i] = v; carry = c; if (v != BS - 1) am = false; }
        c0[b] = (unsigned char)carry; allmax[b] = (unsigned char)am;
    };
    GJ_NTT::parRunCb(nb, [&](int tid, int nt) {
        int b0 = (int)((long long)nb * tid / nt), b1 = (int)((long long)nb * (tid + 1) / nt);
        for (int b = b0; b < b1; b++) runPass(b);
    });
    unsigned char cin = 0; bool anyInc = false;
    for (int b = 0; b < nb; b++) { inc[b] = cin; if (cin) anyInc = true; cmax[b] = (unsigned char)(c0[b] || (cin && allmax[b])); cin = cmax[b]; }
    if (anyInc) GJ_NTT::parRunCb(nb, [&](int tid, int nt) {
        int b0 = (int)((long long)nb * tid / nt), b1 = (int)((long long)nb * (tid + 1) / nt);
        for (int b = b0; b < b1; b++) if (inc[b]) {
            int lo = 1 + b * BLK, hi = lo + BLK - 1; if (hi > n) hi = n;
            for (int i = lo; i <= hi; i++) { if (rp[i] < BS - 1) { rp[i]++; break; } rp[i] = 0; }
        }
    });
    BigInt::Priv::L(r) = n;
    if (cin) { ensureRaw(BigInt::Priv::D(r), n + 3); rp[++BigInt::Priv::L(r)] = 1; }
    return r;
}

inline BigInt subAbs(const BigInt &a, const BigInt &b) {
    using namespace GJ_;
    const int la = BigInt::Priv::L(a), lb = BigInt::Priv::L(b);
    checkCap(la + 1, "sub");
    BigInt r;
    ensureRaw(BigInt::Priv::D(r), la + 2);
    u32 *rp = BigInt::Priv::D(r).data();
    const u32 *ap = BigInt::Priv::D(a).data(), *bp = BigInt::Priv::D(b).data();
    const u32 BS = (u32)BASE;
    if (la < 200000) {
        u32 borrow = 0; int i = 1;
        for (; i <= lb; i++) { u32 bi = bp[i] + borrow; u32 nbw = (u32)(ap[i] < bi); rp[i] = ap[i] - bi + nbw * BS; borrow = nbw; }
        for (; i <= la; i++) { u32 nbw = (u32)(ap[i] < borrow); rp[i] = ap[i] - borrow + nbw * BS; borrow = nbw; }
        BigInt::Priv::L(r) = la; trim(r); return r;
    }
    const int BLK = (la + 15) / 16;
    int nb = (la + BLK - 1) / BLK;
    std::vector<unsigned char> b0v((size_t)nb), allz((size_t)nb), inc((size_t)nb);
    auto runPass = [&](int b) {
        int lo = 1 + b * BLK, hi = lo + BLK - 1; if (hi > la) hi = la;
        u32 borrow = 0; bool az = true; int i = lo;
        int e1 = hi < lb ? hi : lb;
        for (; i <= e1; i++) { u32 bi = bp[i] + borrow; u32 nbw = (u32)(ap[i] < bi); u32 x = ap[i] - bi + nbw * BS; rp[i] = x; borrow = nbw; if (x != 0) az = false; }
        for (; i <= hi; i++) { u32 nbw = (u32)(ap[i] < borrow); u32 x = ap[i] - borrow + nbw * BS; rp[i] = x; borrow = nbw; if (x != 0) az = false; }
        b0v[b] = (unsigned char)borrow; allz[b] = (unsigned char)az;
    };
    GJ_NTT::parRunCb(nb, [&](int tid, int nt) {
        int b0 = (int)((long long)nb * tid / nt), b1 = (int)((long long)nb * (tid + 1) / nt);
        for (int b = b0; b < b1; b++) runPass(b);
    });
    unsigned char bin = 0; bool anyInc = false;
    for (int b = 0; b < nb; b++) { inc[b] = bin; if (bin) anyInc = true; bin = (unsigned char)(b0v[b] || (bin && allz[b])); }
    if (anyInc) GJ_NTT::parRunCb(nb, [&](int tid, int nt) {
        int b0 = (int)((long long)nb * tid / nt), b1 = (int)((long long)nb * (tid + 1) / nt);
        for (int b = b0; b < b1; b++) if (inc[b]) {
            int lo = 1 + b * BLK, hi = lo + BLK - 1; if (hi > la) hi = la;
            for (int i = lo; i <= hi; i++) { if (rp[i] > 0) { rp[i]--; break; } rp[i] = BS - 1; }
        }
    });
    BigInt::Priv::L(r) = la; trim(r); return r;
}

inline BigInt add(const BigInt &a, const BigInt &b) {
    bool an = BigInt::Priv::N(a), bn = BigInt::Priv::N(b);
    if (an == bn) { BigInt r = addAbs(a, b); BigInt::Priv::N(r) = an && !r.isZero(); return r; }
    int c = cmpAbs(a, b);
    if (c == 0) return BigInt();
    if (c > 0) { BigInt r = subAbs(a, b); BigInt::Priv::N(r) = an && !r.isZero(); return r; }
    BigInt r = subAbs(b, a); BigInt::Priv::N(r) = bn && !r.isZero(); return r;
}
inline BigInt sub(const BigInt &a, const BigInt &b) {
    bool an = BigInt::Priv::N(a), bn = BigInt::Priv::N(b);
    if (an != bn) { BigInt r = addAbs(a, b); BigInt::Priv::N(r) = an && !r.isZero(); return r; }
    int c = cmpAbs(a, b);
    if (c == 0) return BigInt();
    if (c > 0) { BigInt r = subAbs(a, b); BigInt::Priv::N(r) = an && !r.isZero(); return r; }
    BigInt r = subAbs(b, a); BigInt::Priv::N(r) = !an && !r.isZero(); return r;
}

namespace GJ_ {

inline BigInt mulSmall(const BigInt &a, unsigned long long um) {
    if (um == 0 || a.isZero()) return BigInt();
    u32 lo = (u32)(um % (u64)BASE);
    u32 hi = (u32)(um / (u64)BASE);           
    checkCap(BigInt::Priv::L(a) + 4, "mulSmall");
    BigInt r;
    ensure(BigInt::Priv::D(r), BigInt::Priv::L(a) + 6);
    int n = BigInt::Priv::L(a) + 4;
    for (int i = 1; i <= n; i++) BigInt::Priv::D(r)[i] = 0;
    u64 carry = 0;
    for (int i = 1; i <= BigInt::Priv::L(a); i++) {
        u64 cur = (u64)BigInt::Priv::D(a)[i] * lo + carry;
        BigInt::Priv::D(r)[i] = (u32)(cur % (u64)BASE);
        carry = cur / (u64)BASE;
    }
    BigInt::Priv::D(r)[BigInt::Priv::L(a) + 1] = (u32)carry;
    if (hi) {
        carry = 0;
        for (int i = 1; i <= BigInt::Priv::L(a); i++) {
            u64 cur = (u64)BigInt::Priv::D(a)[i] * hi + BigInt::Priv::D(r)[i + 1] + carry;
            BigInt::Priv::D(r)[i + 1] = (u32)(cur % (u64)BASE);
            carry = cur / (u64)BASE;
        }
        int k = BigInt::Priv::L(a) + 2;
        while (carry) {
            u64 cur = (u64)BigInt::Priv::D(r)[k] + carry;
            BigInt::Priv::D(r)[k] = (u32)(cur % (u64)BASE);
            carry = cur / (u64)BASE;
            k++;
        }
        BigInt::Priv::L(r) = k - 1;
    } else {
        BigInt::Priv::L(r) = BigInt::Priv::L(a) + 1;
    }
    trim(r);
    BigInt::Priv::N(r) = BigInt::Priv::N(a) && !r.isZero();
    return r;
}

 
inline BigInt shiftL10(const BigInt &x, int k) {
    if (x.isZero() || k <= 0) return x;
    int q = k / BASEDIG, sft = k % BASEDIG;
    BigInt y = (sft ? mulSmall(x, (i64)pow10u(sft)) : x);
    if (!q) return y;
    checkCap(BigInt::Priv::L(y) + q + 1, "shift");
    BigInt r;
    ensure(BigInt::Priv::D(r), BigInt::Priv::L(y) + q + 3);
    BigInt::Priv::L(r) = BigInt::Priv::L(y) + q;
    for (int i = 1; i <= q; i++) BigInt::Priv::D(r)[i] = 0;
    for (int i = 1; i <= BigInt::Priv::L(y); i++) BigInt::Priv::D(r)[i + q] = BigInt::Priv::D(y)[i];
    BigInt::Priv::N(r) = BigInt::Priv::N(y);
    return r;
}

 
inline BigInt shiftR10(const BigInt &x, int k) {
    if (k <= 0) return x;
    int q = k / BASEDIG, sft = k % BASEDIG;
    BigInt y = x;
    if (sft) {
        u32 rem = 0; BigInt t;
        divmodSmall(y, pow10u(sft), t, rem);
        y = t;
    }
    if (!q) return y;
    if (q >= BigInt::Priv::L(y)) return BigInt();
    BigInt r;
    ensure(BigInt::Priv::D(r), BigInt::Priv::L(y) - q + 2);
    BigInt::Priv::L(r) = BigInt::Priv::L(y) - q;
    for (int i = 1; i <= BigInt::Priv::L(r); i++) BigInt::Priv::D(r)[i] = BigInt::Priv::D(y)[i + q];
    trim(r);
    BigInt::Priv::N(r) = BigInt::Priv::N(y) && !r.isZero();
    return r;
}

 
inline BigInt lowDigits(const BigInt &x, int k) {
    if (k <= 0) return BigInt();
    int q = k / BASEDIG, sft = k % BASEDIG;
    if (sft == 0) {
        if (q >= BigInt::Priv::L(x)) return x;
        BigInt r;
        ensure(BigInt::Priv::D(r), q + 3);
        BigInt::Priv::L(r) = q;
        for (int i = 1; i <= q; i++) BigInt::Priv::D(r)[i] = BigInt::Priv::D(x)[i];
        trim(r);
        BigInt::Priv::N(r) = BigInt::Priv::N(x) && !r.isZero();
        return r;
    }
    if (q + 1 > BigInt::Priv::L(x)) return x;           
    BigInt r;
    ensure(BigInt::Priv::D(r), q + 4);
    BigInt::Priv::L(r) = q + 1;
    for (int i = 1; i <= q; i++) BigInt::Priv::D(r)[i] = BigInt::Priv::D(x)[i];
    BigInt::Priv::D(r)[q + 1] = BigInt::Priv::D(x)[q + 1] % pow10u(sft);
    trim(r);
    BigInt::Priv::N(r) = BigInt::Priv::N(x) && !r.isZero();
    return r;
}

 
inline u64 topDigits(const BigInt &x, int t, int &sh) {
    if (t > 18) t = 18;
    int total = x.digits();
    if (t >= total) {
        sh = 0;
        u64 v = 0;
        for (int i = BigInt::Priv::L(x); i >= 1; i--) v = v * (u64)BASE + (u64)BigInt::Priv::D(x)[i];
        return v;
    }
    sh = total - t;
    u64 v = BigInt::Priv::D(x)[BigInt::Priv::L(x)];
    int have = limbDigits(BigInt::Priv::D(x)[BigInt::Priv::L(x)]);
    for (int i = BigInt::Priv::L(x) - 1; i >= 1 && have < t; i--) {
        v = v * (u64)BASE + (u64)BigInt::Priv::D(x)[i];
        have += BASEDIG;
    }
    while (have > t) { v /= 10u; have--; }
    return v;
}

 
inline bool fitsU64(const BigInt &x, u64 &out) {
    if (BigInt::Priv::N(x) || BigInt::Priv::L(x) > 2) return false;
    u64 v = 0;
    for (int i = BigInt::Priv::L(x); i >= 1; i--) v = v * (u64)BASE + (u64)BigInt::Priv::D(x)[i];
    out = v;
    return true;
}

}  

namespace GJ_NTT {

typedef unsigned int       u32;
typedef unsigned long long u64;

const u32 P1 = 2013265921u;      
const u32 P2 = 2281701377u;      
const u32 P3 = 3489660929u;      
const u32 PRIMITIVE_ROOT = 3u;   
const u32 P1_ROOT = 31u;
const u32 P2_ROOT = 3u;
const u32 P3_ROOT = 3u;
#ifndef GJ_MAX_NTT_LOG
#define GJ_MAX_NTT_LOG 27
#endif
const int MAX_NTT_LOG = GJ_MAX_NTT_LOG;

template<u32 P>
inline u32 pwmod(u64 a, u64 e) {
    u64 r = 1 % (u64)P;
    a %= (u64)P;
    while (e) { if (e & 1) r = r * a % P; a = a * a % P; e >>= 1; }
    return (u32)r;
}

#ifndef GJ_CPU_THREADS
#define GJ_CPU_THREADS 0
#endif
inline bool &noParFlag() { static thread_local bool v = false; return v; }
struct CpuTask { int tid; int nt; std::function<void(int,int)> fn; };
struct CpuPool {
    int nt;
    std::vector<std::thread> workers;
    std::mutex m, runMutex;
    std::condition_variable cvTask, cvDone;
    std::deque<CpuTask> q;
    std::atomic<int> remain;
    bool stop;
    CpuPool() : nt(1), remain(0), stop(false) {
        unsigned hc = std::thread::hardware_concurrency();
        int n = (int)hc;
#if GJ_CPU_THREADS > 0
        n = GJ_CPU_THREADS;
#endif
        if (n < 1) n = 1;
        if (n > 16) n = 16;
        nt = n;
        if (nt <= 1) return;
        for (int i = 1; i < nt; i++) {
            workers.emplace_back([this]() {
                for (;;) {
                    CpuTask tk;
                    {
                        std::unique_lock<std::mutex> lk(m);
                        cvTask.wait(lk, [this]() { return stop || !q.empty(); });
                        if (stop && q.empty()) return;
                        tk = std::move(q.front()); q.pop_front();
                    }
                    tk.fn(tk.tid, tk.nt);
                    int r = remain.fetch_sub(1);
                    if (r == 1) { std::lock_guard<std::mutex> lk2(m); cvDone.notify_all(); }
                }
            });
        }
    }
    ~CpuPool() {
        { std::lock_guard<std::mutex> lk(m); stop = true; }
        cvTask.notify_all();
        for (size_t i = 0; i < workers.size(); i++) if (workers[i].joinable()) workers[i].join();
    }
    template<class F>
    void run(int total, const F &f, bool force = false) {
        if (nt <= 1 || noParFlag() || (!force && total < 16384)) { f(0, 1); return; }
        std::lock_guard<std::mutex> runLk(runMutex);
        remain.store(nt - 1);
        std::function<void(int,int)> fn(f);
        {
            std::lock_guard<std::mutex> lk(m);
            for (int t = 1; t < nt; t++) { CpuTask tk; tk.tid = t; tk.nt = nt; tk.fn = fn; q.push_back(tk); }
        }
        cvTask.notify_all();
        f(0, nt);
        std::unique_lock<std::mutex> lk(m);
        cvDone.wait(lk, [this]() { return remain.load() == 0; });
    }
};
inline CpuPool &cpuPool() { static CpuPool p; return p; }
template<class F>
inline void cpuParFor(int total, const F &f) { cpuPool().run(total, f); }
template<class F>
inline void cpuParForForce(int total, const F &f) { cpuPool().run(total, f, true); }
inline void parRunCb(int total, const std::function<void(int,int)> &f) { cpuPool().run(total, [&](int tid, int nt){ f(tid, nt); }, true); }
template<u32 P, u32 G>
struct Engine {
    int n;
    int logn;
    u32 invn;
    bool cached;
    u32vec w, iw;

    Engine() : n(0), logn(0), invn(1), cached(false) {}

    static inline u32 addm(u32 a, u32 b) { u64 s = (u64)a + (u64)b; if (s >= (u64)P) s -= (u64)P; return (u32)s; }
    static inline u32 subm(u32 a, u32 b) { return (a >= b) ? (a - b) : (u32)((u64)a + (u64)P - (u64)b); }
    static inline u32 mulm(u32 a, u32 b) { return (u32)((u64)a * b % P); }

    void build(int n_) {
        if (n == n_) return;
        n = n_;
        logn = 0;
        while ((1 << logn) < n) logn++;
        invn = pwmod<P>((u64)n, (u64)P - 2);
        cached = (n <= GJ_NTT_CACHE_LIMIT);
        if (!cached) {
            u32vec().swap(w);
            u32vec().swap(iw);
            return;
        }
        int half = n >> 1;
        w.assign((std::size_t)half, 1);
        iw.assign((std::size_t)half, 1);
        u32 wn  = pwmod<P>((u64)G, ((u64)P - 1) / (u64)n);
        u32 iwn = pwmod<P>((u64)wn, (u64)P - 2);
        u32 x = 1, y = 1;
        for (int i = 0; i < half; i++) {
            w[(std::size_t)i] = x;
            iw[(std::size_t)i] = y;
            x = (u32)((u64)x * wn  % P);
            y = (u32)((u64)y * iwn % P);
        }
    }

     
    void fwdStage(u32 *a, int s) const {
        const int half = n >> (s + 1);
        if (half <= 0) return;
        const int loghalf = logn - s - 1;
        const int total = n >> 1;
        const u32 *wb = w.data();
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt);
            int t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int i = (t >> loghalf) << (logn - s);
                int k = t & (half - 1);
                u32 u = a[i + k], v = a[i + k + half];
                u32 s2 = addm(u, v), tt = mulm(subm(u, v), wb[(std::size_t)k << s]);
                a[i + k] = s2;
                a[i + k + half] = tt;
            }
        });
    }

     
    void fwd2(u32 *a, int logL) const {
        const int logm = logL - 2;
        const int m = 1 << logm;
        const int total = n >> 2;
        const int fs = logn - logL;
        const u32 *wb = w.data();
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt);
            int t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int base = (t >> logm) << logL;
                int p0 = base + k;
                u32 a0 = a[p0], a1 = a[p0 + m], a2 = a[p0 + 2 * m], a3 = a[p0 + 3 * m];
                u32 s0 = addm(a0, a2);
                u32 t0v = mulm(subm(a0, a2), wb[(std::size_t)k << fs]);
                u32 s1 = addm(a1, a3);
                u32 t1v = mulm(subm(a1, a3), wb[(std::size_t)(k + m) << fs]);
                u32 w2 = wb[(std::size_t)(k << fs) << 1];
                a[p0]           = addm(s0, s1);
                a[p0 + m]       = mulm(subm(s0, s1), w2);
                a[p0 + 2 * m]   = addm(t0v, t1v);
                a[p0 + 3 * m]   = mulm(subm(t0v, t1v), w2);
            }
        });
    }

     
    void invStage(u32 *a, int s) const {
        const int half = 1 << (s - 1);
        const int loghalf = s - 1;
        const int total = n >> 1;
        const int se = logn - s;
        const u32 *wb = iw.data();
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt);
            int t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int i = (t >> loghalf) << s;
                int k = t & (half - 1);
                u32 u = a[i + k];
                u32 v = mulm(a[i + k + half], wb[(std::size_t)k << se]);
                a[i + k]        = addm(u, v);
                a[i + k + half] = subm(u, v);
            }
        });
    }

     
    void inv2(u32 *a, int logL) const {
        const int logm = logL - 1;
        const int m = 1 << logm;
        const int total = n >> 2;
        const int fs1 = logn - logL;
        const int fs2 = fs1 - 1;
        const u32 *wb = iw.data();
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt);
            int t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int base = (t >> logm) << (logL + 1);
                int q0 = base + k, q1 = q0 + m, q2 = q1 + m, q3 = q2 + m;
                u32 a0 = a[q0], a1 = a[q1], b0 = a[q2], b1 = a[q3];
                u32 wA = wb[(std::size_t)k << fs1];
                u32 va = mulm(a1, wA), vb = mulm(b1, wA);
                u32 p0 = addm(a0, va), p1 = subm(a0, va);
                u32 r0 = addm(b0, vb), r1 = subm(b0, vb);
                u32 wB = wb[(std::size_t)k << fs2];
                u32 wC = wb[(std::size_t)(k + m) << fs2];
                u32 qa = mulm(r0, wB), qb = mulm(r1, wC);
                a[q0] = addm(p0, qa);
                a[q2] = subm(p0, qa);
                a[q1] = addm(p1, qb);
                a[q3] = subm(p1, qb);
            }
        });
    }
     
    void fwd16(u32 *a, int logL) const {
        const int logm = logL - 4;
        const int m = 1 << logm;
        const int total = n >> 4;
        const int fs = logn - logL;
        const u32 *wb = w.data();
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt);
            int t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int base = (t >> logm) << logL;
                u32 v[16];
                for (int j = 0; j < 16; j++) v[j] = a[base + j * m + k];
                u32 w1[8];
                for (int j = 0; j < 8; j++) w1[j] = wb[(std::size_t)(j * m + k) << fs];
                for (int j = 0; j < 8; j++) {
                    u32 u = v[j], tt = v[j + 8];
                    v[j]     = addm(u, tt);
                    v[j + 8] = mulm(subm(u, tt), w1[j]);
                }
                u32 w2[4];
                for (int jl = 0; jl < 4; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs + 1)];
                for (int jb = 0; jb < 16; jb += 8) {
                    for (int jl = 0; jl < 4; jl++) {
                        u32 u = v[jb + jl], tt = v[jb + jl + 4];
                        v[jb + jl]     = addm(u, tt);
                        v[jb + jl + 4] = mulm(subm(u, tt), w2[jl]);
                    }
                }
                u32 w3[2];
                for (int jl = 0; jl < 2; jl++) w3[jl] = wb[(std::size_t)(jl * m + k) << (fs + 2)];
                for (int jb = 0; jb < 16; jb += 4) {
                    for (int jl = 0; jl < 2; jl++) {
                        u32 u = v[jb + jl], tt = v[jb + jl + 2];
                        v[jb + jl]     = addm(u, tt);
                        v[jb + jl + 2] = mulm(subm(u, tt), w3[jl]);
                    }
                }
                u32 w4 = wb[(std::size_t)k << (fs + 3)];
                for (int jb = 0; jb < 16; jb += 2) {
                    u32 u = v[jb], tt = v[jb + 1];
                    v[jb]     = addm(u, tt);
                    v[jb + 1] = mulm(subm(u, tt), w4);
                }
                for (int j = 0; j < 16; j++) a[base + j * m + k] = v[j];
            }
        });
    }

     
    void inv16(u32 *a, int s) const {
        const int logm = s - 1;
        const int m = 1 << logm;
        const int total = n >> 4;
        const u32 *wb = iw.data();
        const int fs = logn - s;
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt);
            int t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int base = (t >> logm) << (s + 3);
                u32 v[16];
                for (int j = 0; j < 16; j++) v[j] = a[base + j * m + k];
                u32 w1 = wb[(std::size_t)k << fs];
                for (int jb = 0; jb < 16; jb += 2) {
                    u32 u = v[jb];
                    u32 tt = mulm(v[jb + 1], w1);
                    v[jb]     = addm(u, tt);
                    v[jb + 1] = subm(u, tt);
                }
                u32 w2[2];
                for (int jl = 0; jl < 2; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs - 1)];
                for (int jb = 0; jb < 16; jb += 4) {
                    for (int jl = 0; jl < 2; jl++) {
                        u32 u = v[jb + jl];
                        u32 tt = mulm(v[jb + jl + 2], w2[jl]);
                        v[jb + jl]     = addm(u, tt);
                        v[jb + jl + 2] = subm(u, tt);
                    }
                }
                u32 w3[4];
                for (int jl = 0; jl < 4; jl++) w3[jl] = wb[(std::size_t)(jl * m + k) << (fs - 2)];
                for (int jb = 0; jb < 16; jb += 8) {
                    for (int jl = 0; jl < 4; jl++) {
                        u32 u = v[jb + jl];
                        u32 tt = mulm(v[jb + jl + 4], w3[jl]);
                        v[jb + jl]     = addm(u, tt);
                        v[jb + jl + 4] = subm(u, tt);
                    }
                }
                u32 w4[8];
                for (int jl = 0; jl < 8; jl++) w4[jl] = wb[(std::size_t)(jl * m + k) << (fs - 3)];
                for (int jl = 0; jl < 8; jl++) {
                    u32 u = v[jl];
                    u32 tt = mulm(v[jl + 8], w4[jl]);
                    v[jl]     = addm(u, tt);
                    v[jl + 8] = subm(u, tt);
                }
                for (int j = 0; j < 16; j++) a[base + j * m + k] = v[j];
            }
        });
    }
     
    void forward(u32 *a) const {
        if (!cached) {
            for (int len = n; len >= 2; len >>= 1) {
                int half = len >> 1;
                u32 wn = pwmod<P>((u64)G, ((u64)P - 1) / (u64)len);
                for (int i = 0; i < n; i += len) {
                    u32 wj = 1;
                    for (int k = 0; k < half; k++) {
                        u32 u = a[i + k], v = a[i + k + half];
                        u32 s2 = addm(u, v), t = mulm(subm(u, v), wj);
                        a[i + k]        = s2;
                        a[i + k + half] = t;
                        wj = (u32)((u64)wj * wn % P);
                    }
                }
            }
            return;
        }
        int cur = logn;
        while (cur >= 4) { fwd16(a, cur); cur -= 4; }
        if (cur >= 2) { fwd2(a, cur); cur -= 2; }
        if (cur == 1) fwdStage(a, logn - 1);
    }

     
    void inverse(u32 *a) const {
        if (!cached) {
            for (int len = 2; len <= n; len <<= 1) {
                int half = len >> 1;
                u32 wn  = pwmod<P>((u64)G, ((u64)P - 1) / (u64)len);
                u32 iwn = pwmod<P>((u64)wn, (u64)P - 2);
                for (int i = 0; i < n; i += len) {
                    u32 wj = 1;
                    for (int k = 0; k < half; k++) {
                        u32 u = a[i + k];
                        u32 v = mulm(a[i + k + half], wj);
                        a[i + k]        = addm(u, v);
                        a[i + k + half] = subm(u, v);
                        wj = (u32)((u64)wj * iwn % P);
                    }
                }
            }
            return;
        }
        int cur = 1;
        while (logn - cur + 1 >= 4) { inv16(a, cur); cur += 4; }
        if (logn - cur + 1 >= 2) { inv2(a, cur); cur += 2; }
        if (cur <= logn) invStage(a, cur);
    }
};

template<u32 P, u32 G>
inline Engine<P, G> &engine() { static thread_local Engine<P, G> e; return e; }

struct Pool {
    bool busy;
    u32vec A, B, R1, R2;
    Pool() : busy(false) {}
};
inline Pool &pool() { static thread_local Pool p; return p; }

struct PoolRelease {
    struct Guard {
        bool *flag;
        explicit Guard(bool *f) : flag(f) {}
        ~Guard() { if (flag) *flag = false; }
    };
};

struct Crt {
    u32 p12lo;           
    u64 p12hi;           
    u32 inv1_2;          
    u32 inv12;           
};

inline Crt makeCrt() {
    Crt c;
    u64 p12 = (u64)P1 * (u64)P2;
    c.p12lo = (u32)(p12 % 1000000000ULL);
    c.p12hi = p12 / 1000000000ULL;
    c.inv1_2 = pwmod<P2>((u64)(P1 % P2), (u64)P2 - 2);
    c.inv12  = pwmod<P3>((u64)(p12 % (u64)P3), (u64)P3 - 2);
    return c;
}

inline const Crt &crt() {
    static const Crt c = makeCrt();
    return c;
}

inline void loadRes(u32vec &X, const BigInt &s, int n, u32 P) {
    X.resize((std::size_t)n);
    u32 *xp = X.data();
    cpuParFor(n, [&](int tid, int nt) {
        int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
        for (int i = i0; i < i1; i++) xp[i] = 0u;
    });
    int L = BigInt::Priv::L(s);
    const u32 *dp = BigInt::Priv::D(s).data();
    cpuParFor(L, [&](int tid, int nt) {
        int i0 = (int)((long long)L * tid / nt), i1 = (int)((long long)L * (tid + 1) / nt);
        for (int i = i0; i < i1; i++) {
            u32 v = dp[i + 1];
            if (v >= P) v = (u32)((u64)v % (u64)P);
            xp[i] = v;
        }
    });
}

}  

 
inline BigInt mulSchool(const BigInt &a, const BigInt &b) {
    int la = BigInt::Priv::L(a), lb = BigInt::Priv::L(b);
    int need = la + lb;
    GJ_::checkCap(need + 1, "mul");
    BigInt r;
    GJ_::ensure(BigInt::Priv::D(r), need + 6);
    const unsigned long long BS = 1000000000ULL;
    unsigned long long carry = 0;
    int outn = 0;
    const unsigned int *ap = BigInt::Priv::D(a).data();
    const unsigned int *bp = BigInt::Priv::D(b).data();
    unsigned int *rp = BigInt::Priv::D(r).data();
    for (int k = 0; k <= la + lb - 2; k++) {
        int i0 = k - (lb - 1); if (i0 < 0) i0 = 0;
        int i1 = k; if (i1 > la - 1) i1 = la - 1;
        unsigned long long cnext = 0, remsum = 0;
        int i = i0;
        while (i <= i1) {
            int cnt = i1 - i + 1; if (cnt > 16) cnt = 16;
            unsigned long long t = 0;
            int ie = i + cnt;
            for (; i < ie; i++) t += (unsigned long long)ap[1 + i] * (unsigned long long)bp[1 + (k - i)];
            unsigned long long q = t / BS;
            cnext += q;
            remsum += t - q * BS;
        }
        unsigned long long srem = remsum + carry;
        unsigned long long q2 = srem / BS;
        rp[1 + k] = (unsigned int)(srem - q2 * BS);
        carry = cnext + q2; outn = k + 1;
    }
    while (carry != 0) {
        unsigned long long q = carry / BS;
        rp[++outn] = (unsigned int)(carry - q * BS);
        carry = q;
    }
    if (outn < 1) outn = 1;
    BigInt::Priv::L(r) = outn;
    GJ_::trim(r);
    BigInt::Priv::N(r) = (BigInt::Priv::N(a) != BigInt::Priv::N(b)) && !r.isZero();
    return r;
}

#if GJ_ENABLE_CUDA

namespace GJ_ {

inline bool cudaSwitchOn() { return gjcuda_enabled() != 0; }
inline void cudaSetSwitch(bool on) { gjcuda_set_enabled(on ? 1 : 0); }

 
struct CudaState {
    int probed;      
    int usable;      
    int fails;       
    CudaState() : probed(0), usable(0), fails(0) {}
};
inline CudaState &cudaState() { static thread_local CudaState s; return s; }

inline bool cudaUsable() {
    if (!cudaSwitchOn()) return false;
    CudaState &s = cudaState();
    if (!s.probed) {
        s.probed = 1;
        s.usable = (gjcuda_probe() == 0) ? 1 : 0;
    }
    return s.usable != 0;
}

inline bool cudaMulLimbs(const BigInt &a, const BigInt &b, bool square, BigInt &out) {
    if (!cudaUsable()) return false;
    int la = BigInt::Priv::L(a), lb = BigInt::Priv::L(b);
    int need = la + lb;
    int n = 1;
    while (n < need) n <<= 1;
    ensure(BigInt::Priv::D(out), (std::size_t)need + 8);
    int outLen = 0;
    int rc = gjcuda_mul(&BigInt::Priv::D(a)[1], la, &BigInt::Priv::D(b)[1], lb,
                        &BigInt::Priv::D(out)[1], &outLen, square ? 1 : 0);
    CudaState &st = cudaState();
    if (rc != 0 || outLen <= 0 || outLen > n) {        if (++st.fails >= 3) st.usable = 0;
        return false;
    }
    st.fails = 0;
    BigInt::Priv::L(out) = outLen;
    trim(out);
    BigInt::Priv::N(out) = (BigInt::Priv::N(a) != BigInt::Priv::N(b)) && !out.isZero();
    return true;
}

inline bool cudaMulLimbsHigh(const BigInt &a, const BigInt &b, bool square, int drop, BigInt &out) {
    if (!cudaUsable()) return false;
    int la = BigInt::Priv::L(a), lb = BigInt::Priv::L(b);
    int need = la + lb;
    if (drop < 0 || drop >= need) return false;
    int outp = need - drop + 3;
    ensure(BigInt::Priv::D(out), (std::size_t)(need - drop) + 8);
    int outLen = 0;
    int rc = gjcuda_mul_high(&BigInt::Priv::D(a)[1], la, &BigInt::Priv::D(b)[1], lb,
                             &BigInt::Priv::D(out)[1], &outLen, drop, square ? 1 : 0);
    CudaState &st = cudaState();
    if (rc != 0 || outLen <= 0 || outLen > outp) {
        if (++st.fails >= 3) st.usable = 0;
        return false;
    }
    st.fails = 0;
    BigInt::Priv::L(out) = outLen;
    trim(out);
    BigInt::Priv::N(out) = (BigInt::Priv::N(a) != BigInt::Priv::N(b)) && !out.isZero();
    return true;
}}  
#endif

inline BigInt mulCore(const BigInt &a, const BigInt &b, bool square);
 
inline BigInt mulSplitChunks(const BigInt &a, const BigInt &b, bool square) {
    using namespace GJ_;
    const int la = BigInt::Priv::L(a), lb = BigInt::Priv::L(b);
    int need = la + lb;
    checkCap(need + 4, "mulSplit");
    #ifndef GJ_SPLIT_CHUNK_LIMBS
#define GJ_SPLIT_CHUNK_LIMBS (1 << 22)
#endif
    const int B = GJ_SPLIT_CHUNK_LIMBS;
    const int na = (la + B - 1) / B;
    const int nb = (lb + B - 1) / B;
    BigInt r;
    ensure(BigInt::Priv::D(r), (std::size_t)need + 6);
    u32vec &dr = BigInt::Priv::D(r);
    for (int i = 0; i < need + 6; i++) dr[(std::size_t)i] = 0;
    const u32vec &da = BigInt::Priv::D(a);
    const u32vec &db = BigInt::Priv::D(b);
    for (int ia = 0; ia < na; ia++) {
        int offa = ia * B;
        int lena = la - offa; if (lena > B) lena = B;
        BigInt ba;
        ensure(BigInt::Priv::D(ba), (std::size_t)lena + 2);
        for (int k = 1; k <= lena; k++) BigInt::Priv::D(ba)[k] = da[(std::size_t)(offa + k)];
        BigInt::Priv::L(ba) = lena; BigInt::Priv::N(ba) = false; trim(ba);
        int jb0 = square ? ia : 0;
        for (int ib = jb0; ib < nb; ib++) {
            int offb = ib * B;
            int lenb = lb - offb; if (lenb > B) lenb = B;
            BigInt bb;
            const BigInt *pb = &ba;
            if (!(square && ia == ib)) {
                ensure(BigInt::Priv::D(bb), (std::size_t)lenb + 2);
                for (int k = 1; k <= lenb; k++) BigInt::Priv::D(bb)[k] = db[(std::size_t)(offb + k)];
                BigInt::Priv::L(bb) = lenb; BigInt::Priv::N(bb) = false; trim(bb);
                pb = &bb;
            }
            BigInt pr = mulCore(ba, *pb, square && ia == ib);
            const int lp = BigInt::Priv::L(pr);
            const u32vec &dp = BigInt::Priv::D(pr);
            int times = (square && ia != ib) ? 2 : 1;
            for (int tt = 0; tt < times; tt++) {
                std::size_t off = (std::size_t)(offa + offb);
                u64 carry = 0;
                for (int k = 1; k <= lp; k++) {
                    u64 s = (u64)dr[off + k] + (u64)dp[(std::size_t)k] + carry;
                    dr[off + k] = (u32)(s % (u64)BASE);
                    carry = s / (u64)BASE;
                }
                std::size_t pos = off + lp + 1;
                while (carry) {
                    u64 s = (u64)dr[pos] + carry;
                    dr[pos] = (u32)(s % (u64)BASE);
                    carry = s / (u64)BASE;
                    pos++;
                }
            }
        }
    }
    BigInt::Priv::L(r) = need;
    trim(r);
    BigInt::Priv::N(r) = (BigInt::Priv::N(a) != BigInt::Priv::N(b)) && !r.isZero();
    return r;
}
using namespace GJ_NTT;
using GJ_NTT::u32;
using GJ_NTT::u64;

inline void toBase1e6(const BigInt &x, u32vec &e) {
    static const u32 p10[3] = {1u, 1000u, 1000000u};
    const u32vec &d = BigInt::Priv::D(x);
    const int L = BigInt::Priv::L(x);
    const int n3 = 3 * L;
    const int ne = (n3 + 1) / 2;
    e.resize((std::size_t)ne);
    const u32 *dp = d.data();
    cpuParFor(ne, [&](int tid, int nt) {
        int j0 = (int)((long long)ne * tid / nt), j1 = (int)((long long)ne * (tid + 1) / nt);
        for (int j = j0; j < j1; j++) {
            int t0 = 2 * j, t1 = t0 + 1;
            int l0 = t0 / 3, o0 = t0 - l0 * 3;
            u32 c0 = (dp[l0 + 1] / p10[o0]) % 1000u;
            u32 c1 = 0;
            if (t1 < n3) {
                int l1 = t1 / 3, o1 = t1 - l1 * 3;
                c1 = (dp[l1 + 1] / p10[o1]) % 1000u;
            }
            e[(std::size_t)j] = c0 + 1000u * c1;
        }
    });
    while (e.size() > 1 && e.back() == 0) e.pop_back();
}

inline BigInt fromBase1e6(const u32vec &e, bool neg) {
    const int m = (int)e.size();
    int nch = 2 * m;
    while (nch > 1) {
        int t = nch - 1;
        u32 v = (t & 1) ? (e[(std::size_t)(t >> 1)] / 1000u) : (e[(std::size_t)(t >> 1)] % 1000u);
        if (v != 0) break;
        nch--;
    }
    int nd = (nch + 2) / 3;
    BigInt r;
    GJ_::ensure(BigInt::Priv::D(r), (std::size_t)nd + 4);
    u32 *rp = BigInt::Priv::D(r).data();
    const u32 *ep = e.data();
    auto chunk = [&](int t) -> u32 {
        if (t >= nch) return 0;
        u32 v = ep[(std::size_t)(t >> 1)];
        return (t & 1) ? (v / 1000u) : (v % 1000u);
    };
    cpuParFor(nd, [&](int tid, int nt) {
        int k0 = (int)((long long)nd * tid / nt), k1 = (int)((long long)nd * (tid + 1) / nt);
        for (int k = k0; k < k1; k++) {
            int t = 3 * k;
            u32 c0 = chunk(t), c1 = chunk(t + 1), c2 = chunk(t + 2);
            rp[k + 1] = c0 + 1000u * c1 + 1000000u * c2;
        }
    });
    BigInt::Priv::L(r) = nd;
    GJ_::trim(r);
    BigInt::Priv::N(r) = neg && !r.isZero();
    return r;
}

static const u64 P64 = 9223372034170421249ULL;   
static const u64 W64 = 3311948905571585934ULL;    
static const int LOG64 = 28;

struct Mont64Ctx {
    u64 np, one, r2;
    Mont64Ctx() {
        u64 inv = 1;
        for (int i = 0; i < 6; i++) inv *= 2ULL - P64 * inv;
        np = 0ULL - inv;
        u64 R = (u64)((((__uint128_t)1) << 64) % P64);
        one = R;
        r2 = (u64)(((__uint128_t)R * R) % P64);
    }
};
inline const Mont64Ctx &mont64() { static const Mont64Ctx c; return c; }

static inline u64 mm64(u64 a, u64 b, u64 np) {
    __uint128_t t = (__uint128_t)a * b;
    u64 m = (u64)t * np;
    __uint128_t u = (t + (__uint128_t)m * P64) >> 64;
    u64 r = (u64)u;
    if (r >= P64) r -= P64;
    return r;
}
static inline u64 add64(u64 a, u64 b) { u64 s = a + b; if (s >= P64) s -= P64; return s; }
static inline u64 sub64(u64 a, u64 b) { return (a >= b) ? (a - b) : (a + P64 - b); }

inline u64 powmod64(u64 a, u64 e) {
    u64 r = 1 % P64;
    a %= P64;
    while (e) {
        if (e & 1) r = (u64)(((__uint128_t)r * a) % P64);
        a = (u64)(((__uint128_t)a * a) % P64);
        e >>= 1;
    }
    return r;
}

struct Engine64 {
    int n, logn;
    u64 invn;
    std::vector<u64> w, iw;

    Engine64() : n(0), logn(0), invn(1) {}

    void build(int n_) {
        if (n == n_) return;
        n = n_;
        logn = 0;
        while ((1 << logn) < n) logn++;
        invn = powmod64((u64)n, P64 - 2);
        int half = n >> 1;
        const Mont64Ctx &c = mont64();
        w.resize((std::size_t)half);
        iw.resize((std::size_t)half);
        u64 wn = powmod64(W64, 1ULL << (LOG64 - logn));
        u64 iwn = powmod64(wn, P64 - 2);
        u64 wnM = mm64(wn, c.r2, c.np);
        u64 iwnM = mm64(iwn, c.r2, c.np);
        const int BP = 4096;
        int nb = (half + BP - 1) / BP;
        std::vector<u64> sw((std::size_t)nb), si((std::size_t)nb);
        u64 bw = powmod64(wn, (u64)BP);
        u64 bi = powmod64(iwn, (u64)BP);
        u64 bwM = mm64(bw, c.r2, c.np);
        u64 biM = mm64(bi, c.r2, c.np);
        u64 x = c.one, y = c.one;
        for (int b = 0; b < nb; b++) {
            sw[(std::size_t)b] = x;
            si[(std::size_t)b] = y;
            x = mm64(x, bwM, c.np);
            y = mm64(y, biM, c.np);
        }
        u64 *wp = w.data(), *ip = iw.data();
        const u64 np = c.np;
        cpuParFor(2 * nb, [&](int tid, int nt) {
            int t0 = (int)((long long)(2 * nb) * tid / nt), t1 = (int)((long long)(2 * nb) * (tid + 1) / nt);
            for (int task = t0; task < t1; task++) {
                if (task < nb) {
                    int b = task, s0 = b * BP, s1 = s0 + BP; if (s1 > half) s1 = half;
                    u64 v = sw[(std::size_t)b];
                    for (int i = s0; i < s1; i++) { wp[i] = v; v = mm64(v, wnM, np); }
                } else {
                    int b = task - nb, s0 = b * BP, s1 = s0 + BP; if (s1 > half) s1 = half;
                    u64 v = si[(std::size_t)b];
                    for (int i = s0; i < s1; i++) { ip[i] = v; v = mm64(v, iwnM, np); }
                }
            }
        });
    }
    void fwd16(u64 *__restrict a, int logL) const {
        const int logm = logL - 4;
        const int m = 1 << logm;
        const int total = n >> 4;
        const int fs = logn - logL;
        const u64 *wb = w.data();
        const u64 np = mont64().np;
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt);
            int t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int base = (t >> logm) << logL;
                u64 v[16];
                for (int j = 0; j < 16; j++) v[j] = a[base + j * m + k];
                u64 w1[8];
                for (int j = 0; j < 8; j++) w1[j] = wb[(std::size_t)(j * m + k) << fs];
                for (int j = 0; j < 8; j++) {
                    u64 u = v[j], tt = v[j + 8];
                    v[j]     = add64(u, tt);
                    v[j + 8] = mm64(sub64(u, tt), w1[j], np);
                }
                u64 w2[4];
                for (int jl = 0; jl < 4; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs + 1)];
                for (int jb = 0; jb < 16; jb += 8) {
                    for (int jl = 0; jl < 4; jl++) {
                        u64 u = v[jb + jl], tt = v[jb + jl + 4];
                        v[jb + jl]     = add64(u, tt);
                        v[jb + jl + 4] = mm64(sub64(u, tt), w2[jl], np);
                    }
                }
                u64 w3[2];
                for (int jl = 0; jl < 2; jl++) w3[jl] = wb[(std::size_t)(jl * m + k) << (fs + 2)];
                for (int jb = 0; jb < 16; jb += 4) {
                    for (int jl = 0; jl < 2; jl++) {
                        u64 u = v[jb + jl], tt = v[jb + jl + 2];
                        v[jb + jl]     = add64(u, tt);
                        v[jb + jl + 2] = mm64(sub64(u, tt), w3[jl], np);
                    }
                }
                u64 w4 = wb[(std::size_t)k << (fs + 3)];
                for (int jb = 0; jb < 16; jb += 2) {
                    u64 u = v[jb], tt = v[jb + 1];
                    v[jb]     = add64(u, tt);
                    v[jb + 1] = mm64(sub64(u, tt), w4, np);
                }
                for (int j = 0; j < 16; j++) a[base + j * m + k] = v[j];
            }
        });
    }

    void inv16(u64 *__restrict a, int s) const {
        const int logm = s - 1;
        const int m = 1 << logm;
        const int total = n >> 4;
        const int fs = logn - s;
        const u64 *wb = iw.data();
        const u64 np = mont64().np;
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt);
            int t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int base = (t >> logm) << (s + 3);
                u64 v[16];
                for (int j = 0; j < 16; j++) v[j] = a[base + j * m + k];
                u64 w1 = wb[(std::size_t)k << fs];
                for (int jb = 0; jb < 16; jb += 2) {
                    u64 u = v[jb], tt = mm64(v[jb + 1], w1, np);
                    v[jb]     = add64(u, tt);
                    v[jb + 1] = sub64(u, tt);
                }
                u64 w2[2];
                for (int jl = 0; jl < 2; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs - 1)];
                for (int jb = 0; jb < 16; jb += 4) {
                    for (int jl = 0; jl < 2; jl++) {
                        u64 u = v[jb + jl], tt = mm64(v[jb + jl + 2], w2[jl], np);
                        v[jb + jl]     = add64(u, tt);
                        v[jb + jl + 2] = sub64(u, tt);
                    }
                }
                u64 w3[4];
                for (int jl = 0; jl < 4; jl++) w3[jl] = wb[(std::size_t)(jl * m + k) << (fs - 2)];
                for (int jb = 0; jb < 16; jb += 8) {
                    for (int jl = 0; jl < 4; jl++) {
                        u64 u = v[jb + jl], tt = mm64(v[jb + jl + 4], w3[jl], np);
                        v[jb + jl]     = add64(u, tt);
                        v[jb + jl + 4] = sub64(u, tt);
                    }
                }
                u64 w4[8];
                for (int jl = 0; jl < 8; jl++) w4[jl] = wb[(std::size_t)(jl * m + k) << (fs - 3)];
                for (int jl = 0; jl < 8; jl++) {
                    u64 u = v[jl], tt = mm64(v[jl + 8], w4[jl], np);
                    v[jl]     = add64(u, tt);
                    v[jl + 8] = sub64(u, tt);
                }
                for (int j = 0; j < 16; j++) a[base + j * m + k] = v[j];
            }
        });
    }
     
    void fwd32(u64 *__restrict a, int logL) const {
        const int logm = logL - 5;
        const int m = 1 << logm;
        const int total = n >> 5;
        const int fs = logn - logL;
        const u64 *wb = w.data();
        const u64 np = mont64().np;
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt), t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int base = (t >> logm) << logL;
                for (int j = 0; j < 16; j++) {
                    u64 wj = wb[(std::size_t)(j * m + k) << fs];
                    int p0 = base + j * m + k, p1 = p0 + 16 * m;
                    u64 u = a[p0], v = a[p1];
                    a[p0] = add64(u, v);
                    a[p1] = mm64(sub64(u, v), wj, np);
                }
                for (int h = 0; h < 2; h++) {
                    int rb = base + h * 16 * m;
                    u64 v[16];
                    for (int j = 0; j < 16; j++) v[j] = a[rb + j * m + k];
                    u64 w1[8];
                    for (int j = 0; j < 8; j++) w1[j] = wb[(std::size_t)(j * m + k) << (fs + 1)];
                    for (int j = 0; j < 8; j++) {
                        u64 u = v[j], tt = v[j + 8];
                        v[j] = add64(u, tt);
                        v[j + 8] = mm64(sub64(u, tt), w1[j], np);
                    }
                    u64 w2[4];
                    for (int jl = 0; jl < 4; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs + 2)];
                    for (int jb = 0; jb < 16; jb += 8) {
                        for (int jl = 0; jl < 4; jl++) {
                            u64 u = v[jb + jl], tt = v[jb + jl + 4];
                            v[jb + jl] = add64(u, tt);
                            v[jb + jl + 4] = mm64(sub64(u, tt), w2[jl], np);
                        }
                    }
                    u64 w3[2];
                    for (int jl = 0; jl < 2; jl++) w3[jl] = wb[(std::size_t)(jl * m + k) << (fs + 3)];
                    for (int jb = 0; jb < 16; jb += 4) {
                        for (int jl = 0; jl < 2; jl++) {
                            u64 u = v[jb + jl], tt = v[jb + jl + 2];
                            v[jb + jl] = add64(u, tt);
                            v[jb + jl + 2] = mm64(sub64(u, tt), w3[jl], np);
                        }
                    }
                    u64 w4 = wb[(std::size_t)k << (fs + 4)];
                    for (int jb = 0; jb < 16; jb += 2) {
                        u64 u = v[jb], tt = v[jb + 1];
                        v[jb] = add64(u, tt);
                        v[jb + 1] = mm64(sub64(u, tt), w4, np);
                    }
                    for (int j = 0; j < 16; j++) a[rb + j * m + k] = v[j];
                }
            }
        });
    }

    void inv32(u64 *__restrict a, int s) const {
        const int logm = s - 1;
        const int m = 1 << logm;
        const int total = n >> 5;
        const int fs = logn - s;
        const u64 *wb = iw.data();
        const u64 np = mont64().np;
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt), t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int base = (t >> logm) << (s + 4);
                for (int h = 0; h < 2; h++) {
                    int rb = base + h * 16 * m;
                    u64 v[16];
                    for (int j = 0; j < 16; j++) v[j] = a[rb + j * m + k];
                    u64 w1 = wb[(std::size_t)k << fs];
                    for (int jb = 0; jb < 16; jb += 2) {
                        u64 u = v[jb], tt = mm64(v[jb + 1], w1, np);
                        v[jb] = add64(u, tt);
                        v[jb + 1] = sub64(u, tt);
                    }
                    u64 w2[2];
                    for (int jl = 0; jl < 2; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs - 1)];
                    for (int jb = 0; jb < 16; jb += 4) {
                        for (int jl = 0; jl < 2; jl++) {
                            u64 u = v[jb + jl], tt = mm64(v[jb + jl + 2], w2[jl], np);
                            v[jb + jl] = add64(u, tt);
                            v[jb + jl + 2] = sub64(u, tt);
                        }
                    }
                    u64 w3[4];
                    for (int jl = 0; jl < 4; jl++) w3[jl] = wb[(std::size_t)(jl * m + k) << (fs - 2)];
                    for (int jb = 0; jb < 16; jb += 8) {
                        for (int jl = 0; jl < 4; jl++) {
                            u64 u = v[jb + jl], tt = mm64(v[jb + jl + 4], w3[jl], np);
                            v[jb + jl] = add64(u, tt);
                            v[jb + jl + 4] = sub64(u, tt);
                        }
                    }
                    u64 w4[8];
                    for (int jl = 0; jl < 8; jl++) w4[jl] = wb[(std::size_t)(jl * m + k) << (fs - 3)];
                    for (int jl = 0; jl < 8; jl++) {
                        u64 u = v[jl], tt = mm64(v[jl + 8], w4[jl], np);
                        v[jl] = add64(u, tt);
                        v[jl + 8] = sub64(u, tt);
                    }
                    for (int j = 0; j < 16; j++) a[rb + j * m + k] = v[j];
                }
                u64 w5[16];
                for (int jl = 0; jl < 16; jl++) w5[jl] = wb[(std::size_t)(jl * m + k) << (fs - 4)];
                for (int jl = 0; jl < 16; jl++) {
                    int p0 = base + jl * m + k, p1 = p0 + 16 * m;
                    u64 u = a[p0], tt = mm64(a[p1], w5[jl], np);
                    a[p0] = add64(u, tt);
                    a[p1] = sub64(u, tt);
                }
            }
        });
    }
     
    void fwd8(u64 *__restrict a, int logL) const {
        const int logm = logL - 3;
        const int m = 1 << logm;
        const int total = n >> 3;
        const int fs = logn - logL;
        const u64 *wb = w.data();
        const u64 np = mont64().np;
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt), t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int base = (t >> logm) << logL;
                u64 v[8];
                for (int j = 0; j < 8; j++) v[j] = a[base + j * m + k];
                u64 w1[4];
                for (int j = 0; j < 4; j++) w1[j] = wb[(std::size_t)(j * m + k) << fs];
                for (int j = 0; j < 4; j++) {
                    u64 u = v[j], tt = v[j + 4];
                    v[j] = add64(u, tt);
                    v[j + 4] = mm64(sub64(u, tt), w1[j], np);
                }
                u64 w2[2];
                for (int jl = 0; jl < 2; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs + 1)];
                for (int jb = 0; jb < 8; jb += 4) {
                    for (int jl = 0; jl < 2; jl++) {
                        u64 u = v[jb + jl], tt = v[jb + jl + 2];
                        v[jb + jl] = add64(u, tt);
                        v[jb + jl + 2] = mm64(sub64(u, tt), w2[jl], np);
                    }
                }
                u64 w3 = wb[(std::size_t)k << (fs + 2)];
                for (int jb = 0; jb < 8; jb += 2) {
                    u64 u = v[jb], tt = v[jb + 1];
                    v[jb] = add64(u, tt);
                    v[jb + 1] = mm64(sub64(u, tt), w3, np);
                }
                for (int j = 0; j < 8; j++) a[base + j * m + k] = v[j];
            }
        });
    }

    void inv8(u64 *__restrict a, int s) const {
        const int logm = s - 1;
        const int m = 1 << logm;
        const int total = n >> 3;
        const int fs = logn - s;
        const u64 *wb = iw.data();
        const u64 np = mont64().np;
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt), t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int base = (t >> logm) << (s + 2);
                u64 v[8];
                for (int j = 0; j < 8; j++) v[j] = a[base + j * m + k];
                u64 w1 = wb[(std::size_t)k << fs];
                for (int jb = 0; jb < 8; jb += 2) {
                    u64 u = v[jb], tt = mm64(v[jb + 1], w1, np);
                    v[jb] = add64(u, tt);
                    v[jb + 1] = sub64(u, tt);
                }
                u64 w2[2];
                for (int jl = 0; jl < 2; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs - 1)];
                for (int jb = 0; jb < 8; jb += 4) {
                    for (int jl = 0; jl < 2; jl++) {
                        u64 u = v[jb + jl], tt = mm64(v[jb + jl + 2], w2[jl], np);
                        v[jb + jl] = add64(u, tt);
                        v[jb + jl + 2] = sub64(u, tt);
                    }
                }
                u64 w3[4];
                for (int jl = 0; jl < 4; jl++) w3[jl] = wb[(std::size_t)(jl * m + k) << (fs - 2)];
                for (int jl = 0; jl < 4; jl++) {
                    u64 u = v[jl], tt = mm64(v[jl + 4], w3[jl], np);
                    v[jl] = add64(u, tt);
                    v[jl + 4] = sub64(u, tt);
                }
                for (int j = 0; j < 8; j++) a[base + j * m + k] = v[j];
            }
        });
    }

     
    void fwd2(u64 *__restrict a, int logL) const {
        const int logm = logL - 2;
        const int m = 1 << logm;
        const int total = n >> 2;
        const int fs = logn - logL;
        const u64 *wb = w.data();
        const u64 np = mont64().np;
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt), t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int p0 = ((t >> logm) << logL) + k;
                u64 a0 = a[p0], a1 = a[p0 + m], a2 = a[p0 + 2 * m], a3 = a[p0 + 3 * m];
                u64 s0 = add64(a0, a2);
                u64 t0v = mm64(sub64(a0, a2), wb[(std::size_t)k << fs], np);
                u64 s1 = add64(a1, a3);
                u64 t1v = mm64(sub64(a1, a3), wb[(std::size_t)(k + m) << fs], np);
                u64 w2 = wb[(std::size_t)k << (fs + 1)];
                a[p0]         = add64(s0, s1);
                a[p0 + m]     = mm64(sub64(s0, s1), w2, np);
                a[p0 + 2 * m] = add64(t0v, t1v);
                a[p0 + 3 * m] = mm64(sub64(t0v, t1v), w2, np);
            }
        });
    }

    void inv2(u64 *__restrict a, int logL) const {
        const int logm = logL - 1;
        const int m = 1 << logm;
        const int total = n >> 2;
        const int fs1 = logn - logL;
        const int fs2 = fs1 - 1;
        const u64 *wb = iw.data();
        const u64 np = mont64().np;
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt), t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int k = t & (m - 1);
                int base = (t >> logm) << (logL + 1);
                int q0 = base + k, q1 = q0 + m, q2 = q1 + m, q3 = q2 + m;
                u64 a0 = a[q0], a1 = a[q1], b0 = a[q2], b1 = a[q3];
                u64 wA = wb[(std::size_t)k << fs1];
                u64 va = mm64(a1, wA, np), vb = mm64(b1, wA, np);
                u64 p0 = add64(a0, va), p1 = sub64(a0, va);
                u64 r0 = add64(b0, vb), r1 = sub64(b0, vb);
                u64 wB = wb[(std::size_t)k << fs2];
                u64 wC = wb[(std::size_t)(k + m) << fs2];
                u64 qa = mm64(r0, wB, np), qb = mm64(r1, wC, np);
                a[q0] = add64(p0, qa);
                a[q2] = sub64(p0, qa);
                a[q1] = add64(p1, qb);
                a[q3] = sub64(p1, qb);
            }
        });
    }
    void fwdStage(u64 *a, int s) const {
        const int half = n >> (s + 1);
        if (half <= 0) return;
        const int loghalf = logn - s - 1;
        const int total = n >> 1;
        const u64 *wb = w.data();
        const u64 np = mont64().np;
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt);
            int t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int i = (t >> loghalf) << (logn - s);
                int k = t & (half - 1);
                u64 u = a[i + k], v = a[i + k + half];
                a[i + k] = add64(u, v);
                a[i + k + half] = mm64(sub64(u, v), wb[(std::size_t)k << s], np);
            }
        });
    }

    void invStage(u64 *a, int s) const {
        const int half = 1 << (s - 1);
        const int loghalf = s - 1;
        const int total = n >> 1;
        const int se = logn - s;
        const u64 *wb = iw.data();
        const u64 np = mont64().np;
        cpuParFor(total, [&](int tid, int nt) {
            int t0 = (int)((long long)total * tid / nt);
            int t1 = (int)((long long)total * (tid + 1) / nt);
            for (int t = t0; t < t1; t++) {
                int i = (t >> loghalf) << s;
                int k = t & (half - 1);
                u64 u = a[i + k];
                u64 v = mm64(a[i + k + half], wb[(std::size_t)k << se], np);
                a[i + k]        = add64(u, v);
                a[i + k + half] = sub64(u, v);
            }
        });
    }

    void forward(u64 *__restrict a) const {
        int cur = logn;
        while (cur >= 4) { fwd16(a, cur); cur -= 4; }
        if (cur == 3) fwd8(a, cur);
        else if (cur == 2) fwd2(a, cur);
        else if (cur == 1) fwdStage(a, logn - 1);
    }

    void inverse(u64 *__restrict a) const {
        int cur = 1;
        while (logn - cur + 1 >= 4) { inv16(a, cur); cur += 4; }
        int rem = logn - cur + 1;
        if (rem == 3) { inv8(a, cur); cur += 3; }
        else if (rem == 2) { inv2(a, cur); cur += 2; }
        if (cur <= logn) invStage(a, cur);
    }};
inline Engine64 &engine64() { static thread_local Engine64 e; return e; }

struct RowEng64 {
    int n, logn;
    std::vector<u64> w, iw;
    RowEng64() : n(0), logn(0) {}
    void build(int n_) {
        if (n == n_) return;
        n = n_; logn = 0; while ((1 << logn) < n) logn++;
        int half = n >> 1; w.resize((std::size_t)half); iw.resize((std::size_t)half);
        const Mont64Ctx &c = mont64();
        u64 wn = powmod64(W64, 1ULL << (LOG64 - logn));
        u64 iwn = powmod64(wn, P64 - 2);
        u64 wnM = mm64(wn, c.r2, c.np), iwnM = mm64(iwn, c.r2, c.np);
        u64 x = c.one, y = c.one;
        for (int i = 0; i < half; i++) {
            w[(std::size_t)i] = x; iw[(std::size_t)i] = y;
            x = mm64(x, wnM, c.np); y = mm64(y, iwnM, c.np);
        }
    }
    void fwd16s(u64 *a, int logL) const {
        const int logm = logL - 4, m = 1 << logm, total = n >> 4, fs = logn - logL;
        const u64 *wb = w.data(); const u64 np = mont64().np;
        for (int t = 0; t < total; t++) {
            int k = t & (m - 1); int base = (t >> logm) << logL;
            u64 v[16];
            for (int j = 0; j < 16; j++) v[j] = a[base + j * m + k];
            u64 w1[8]; for (int j = 0; j < 8; j++) w1[j] = wb[(std::size_t)(j * m + k) << fs];
            for (int j = 0; j < 8; j++) {
                u64 u = v[j], tt = v[j + 8];
                v[j] = add64(u, tt); v[j + 8] = mm64(sub64(u, tt), w1[j], np);
            }
            u64 w2[4]; for (int jl = 0; jl < 4; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs + 1)];
            for (int jb = 0; jb < 16; jb += 8) for (int jl = 0; jl < 4; jl++) {
                u64 u = v[jb + jl], tt = v[jb + jl + 4];
                v[jb + jl] = add64(u, tt); v[jb + jl + 4] = mm64(sub64(u, tt), w2[jl], np);
            }
            u64 w3[2]; for (int jl = 0; jl < 2; jl++) w3[jl] = wb[(std::size_t)(jl * m + k) << (fs + 2)];
            for (int jb = 0; jb < 16; jb += 4) for (int jl = 0; jl < 2; jl++) {
                u64 u = v[jb + jl], tt = v[jb + jl + 2];
                v[jb + jl] = add64(u, tt); v[jb + jl + 2] = mm64(sub64(u, tt), w3[jl], np);
            }
            u64 w4 = wb[(std::size_t)k << (fs + 3)];
            for (int jb = 0; jb < 16; jb += 2) {
                u64 u = v[jb], tt = v[jb + 1];
                v[jb] = add64(u, tt); v[jb + 1] = mm64(sub64(u, tt), w4, np);
            }
            for (int j = 0; j < 16; j++) a[base + j * m + k] = v[j];
        }
    }
    void inv16s(u64 *a, int s) const {
        const int logm = s - 1, m = 1 << logm, total = n >> 4, fs = logn - s;
        const u64 *wb = iw.data(); const u64 np = mont64().np;
        for (int t = 0; t < total; t++) {
            int k = t & (m - 1); int base = (t >> logm) << (s + 3);
            u64 v[16];
            for (int j = 0; j < 16; j++) v[j] = a[base + j * m + k];
            u64 w1 = wb[(std::size_t)k << fs];
            for (int jb = 0; jb < 16; jb += 2) {
                u64 u = v[jb], tt = mm64(v[jb + 1], w1, np);
                v[jb] = add64(u, tt); v[jb + 1] = sub64(u, tt);
            }
            u64 w2[2]; for (int jl = 0; jl < 2; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs - 1)];
            for (int jb = 0; jb < 16; jb += 4) for (int jl = 0; jl < 2; jl++) {
                u64 u = v[jb + jl], tt = mm64(v[jb + jl + 2], w2[jl], np);
                v[jb + jl] = add64(u, tt); v[jb + jl + 2] = sub64(u, tt);
            }
            u64 w3[4]; for (int jl = 0; jl < 4; jl++) w3[jl] = wb[(std::size_t)(jl * m + k) << (fs - 2)];
            for (int jb = 0; jb < 16; jb += 8) for (int jl = 0; jl < 4; jl++) {
                u64 u = v[jb + jl], tt = mm64(v[jb + jl + 4], w3[jl], np);
                v[jb + jl] = add64(u, tt); v[jb + jl + 4] = sub64(u, tt);
            }
            u64 w4[8]; for (int jl = 0; jl < 8; jl++) w4[jl] = wb[(std::size_t)(jl * m + k) << (fs - 3)];
            for (int jl = 0; jl < 8; jl++) {
                u64 u = v[jl], tt = mm64(v[jl + 8], w4[jl], np);
                v[jl] = add64(u, tt); v[jl + 8] = sub64(u, tt);
            }
            for (int j = 0; j < 16; j++) a[base + j * m + k] = v[j];
        }
    }
    void fwdRadStage(u64 *a, int s) const {
        const int half = 1 << (s - 1), len = 1 << s, shift = logn - s;
        const u64 *wb = w.data(); const u64 np = mont64().np;
        for (int base = 0; base < n; base += len)
            for (int k = 0; k < half; k++) {
                u64 u = a[base + k], v = a[base + k + half];
                a[base + k] = add64(u, v);
                a[base + k + half] = mm64(sub64(u, v), wb[(std::size_t)k << shift], np);
            }
    }
    void invRadStage(u64 *a, int s) const {
        const int half = 1 << (s - 1), len = 1 << s, shift = logn - s;
        const u64 *wb = iw.data(); const u64 np = mont64().np;
        for (int base = 0; base < n; base += len)
            for (int k = 0; k < half; k++) {
                u64 u = a[base + k];
                u64 v = mm64(a[base + k + half], wb[(std::size_t)k << shift], np);
                a[base + k] = add64(u, v);
                a[base + k + half] = sub64(u, v);
            }
    }
    void fwd8s(u64 *a, int logL) const {
        const int logm = logL - 3, m = 1 << logm, total = n >> 3, fs = logn - logL;
        const u64 *wb = w.data(); const u64 np = mont64().np;
        for (int t = 0; t < total; t++) {
            int k = t & (m - 1); int base = (t >> logm) << logL;
            u64 v[8];
            for (int j = 0; j < 8; j++) v[j] = a[base + j * m + k];
            u64 w1[4]; for (int j = 0; j < 4; j++) w1[j] = wb[(std::size_t)(j * m + k) << fs];
            for (int j = 0; j < 4; j++) {
                u64 u = v[j], tt = v[j + 4];
                v[j] = add64(u, tt); v[j + 4] = mm64(sub64(u, tt), w1[j], np);
            }
            u64 w2[2]; for (int jl = 0; jl < 2; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs + 1)];
            for (int jb = 0; jb < 8; jb += 4) for (int jl = 0; jl < 2; jl++) {
                u64 u = v[jb + jl], tt = v[jb + jl + 2];
                v[jb + jl] = add64(u, tt); v[jb + jl + 2] = mm64(sub64(u, tt), w2[jl], np);
            }
            u64 w3 = wb[(std::size_t)k << (fs + 2)];
            for (int jb = 0; jb < 8; jb += 2) {
                u64 u = v[jb], tt = v[jb + 1];
                v[jb] = add64(u, tt); v[jb + 1] = mm64(sub64(u, tt), w3, np);
            }
            for (int j = 0; j < 8; j++) a[base + j * m + k] = v[j];
        }
    }
    void inv8s(u64 *a, int s) const {
        const int logm = s - 1, m = 1 << logm, total = n >> 3, fs = logn - s;
        const u64 *wb = iw.data(); const u64 np = mont64().np;
        for (int t = 0; t < total; t++) {
            int k = t & (m - 1); int base = (t >> logm) << (s + 2);
            u64 v[8];
            for (int j = 0; j < 8; j++) v[j] = a[base + j * m + k];
            u64 w1 = wb[(std::size_t)k << fs];
            for (int jb = 0; jb < 8; jb += 2) {
                u64 u = v[jb], tt = mm64(v[jb + 1], w1, np);
                v[jb] = add64(u, tt); v[jb + 1] = sub64(u, tt);
            }
            u64 w2[2]; for (int jl = 0; jl < 2; jl++) w2[jl] = wb[(std::size_t)(jl * m + k) << (fs - 1)];
            for (int jb = 0; jb < 8; jb += 4) for (int jl = 0; jl < 2; jl++) {
                u64 u = v[jb + jl], tt = mm64(v[jb + jl + 2], w2[jl], np);
                v[jb + jl] = add64(u, tt); v[jb + jl + 2] = sub64(u, tt);
            }
            u64 w3[4]; for (int jl = 0; jl < 4; jl++) w3[jl] = wb[(std::size_t)(jl * m + k) << (fs - 2)];
            for (int jl = 0; jl < 4; jl++) {
                u64 u = v[jl], tt = mm64(v[jl + 4], w3[jl], np);
                v[jl] = add64(u, tt); v[jl + 4] = sub64(u, tt);
            }
            for (int j = 0; j < 8; j++) a[base + j * m + k] = v[j];
        }
    }
    void fwd2s(u64 *a, int logL) const {
        const int logm = logL - 2, m = 1 << logm, total = n >> 2, fs = logn - logL;
        const u64 *wb = w.data(); const u64 np = mont64().np;
        for (int t = 0; t < total; t++) {
            int k = t & (m - 1); int p0 = ((t >> logm) << logL) + k;
            u64 a0 = a[p0], a1 = a[p0 + m], a2 = a[p0 + 2 * m], a3 = a[p0 + 3 * m];
            u64 s0 = add64(a0, a2);
            u64 t0v = mm64(sub64(a0, a2), wb[(std::size_t)k << fs], np);
            u64 s1 = add64(a1, a3);
            u64 t1v = mm64(sub64(a1, a3), wb[(std::size_t)(k + m) << fs], np);
            u64 w2 = wb[(std::size_t)k << (fs + 1)];
            a[p0] = add64(s0, s1);
            a[p0 + m] = mm64(sub64(s0, s1), w2, np);
            a[p0 + 2 * m] = add64(t0v, t1v);
            a[p0 + 3 * m] = mm64(sub64(t0v, t1v), w2, np);
        }
    }
    void inv2s(u64 *a, int logL) const {
        const int logm = logL - 1, m = 1 << logm, total = n >> 2;
        const int fs1 = logn - logL, fs2 = fs1 - 1;
        const u64 *wb = iw.data(); const u64 np = mont64().np;
        for (int t = 0; t < total; t++) {
            int k = t & (m - 1);
            int base = (t >> logm) << (logL + 1);
            int q0 = base + k, q1 = q0 + m, q2 = q1 + m, q3 = q2 + m;
            u64 a0 = a[q0], a1 = a[q1], b0 = a[q2], b1 = a[q3];
            u64 wA = wb[(std::size_t)k << fs1];
            u64 va = mm64(a1, wA, np), vb = mm64(b1, wA, np);
            u64 p0 = add64(a0, va), p1 = sub64(a0, va);
            u64 r0 = add64(b0, vb), r1 = sub64(b0, vb);
            u64 wB = wb[(std::size_t)k << fs2];
            u64 wC = wb[(std::size_t)(k + m) << fs2];
            u64 qa = mm64(r0, wB, np), qb = mm64(r1, wC, np);
            a[q0] = add64(p0, qa);
            a[q2] = sub64(p0, qa);
            a[q1] = add64(p1, qb);
            a[q3] = sub64(p1, qb);
        }
    }
    void bitrev(u64 *a) const {
        for (int i = 1, j = 0; i < n; i++) {
            int bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
    }
    void fwd(u64 *a) const {
        int cur = logn; while (cur >= 4) { fwd16s(a, cur); cur -= 4; }
        if (cur == 3) fwd8s(a, cur);
        else if (cur == 2) fwd2s(a, cur);
        else if (cur == 1) fwdRadStage(a, 1);
        bitrev(a);
    }
    void inv(u64 *a) const {
        bitrev(a);
        int cur = 1; while (logn - cur + 1 >= 4) { inv16s(a, cur); cur += 4; }
        int rem = logn - cur + 1;
        if (rem == 3) { inv8s(a, cur); cur += 3; }
        else if (rem == 2) { inv2s(a, cur); cur += 2; }
        if (cur <= logn) invRadStage(a, cur);
    }
};

static inline void nttTranspose(const u64 *src, u64 *dst, int R, int C) {
    const int B = 64;
    int tr = (R + B - 1) / B, tc = (C + B - 1) / B, total = tr * tc;
    cpuParFor(total, [&](int tid, int nt) {
        u64 buf[B * B];
        int t0 = (int)((long long)total * tid / nt), t1 = (int)((long long)total * (tid + 1) / nt);
        for (int t = t0; t < t1; t++) {
            int ti = t / tc, tj = t - ti * tc;
            int r0 = ti * B, c0 = tj * B;
            int nr = (R - r0 < B) ? (R - r0) : B;
            int nc = (C - c0 < B) ? (C - c0) : B;
            for (int r = 0; r < nr; r++) {
                const u64 *sp = src + (std::size_t)(r0 + r) * C + c0;
                u64 *bp = buf + r * B;
                for (int c = 0; c < nc; c++) bp[c] = sp[c];
            }
            for (int c = 0; c < nc; c++) {
                u64 *dp = dst + (std::size_t)(c0 + c) * R + r0;
                for (int r = 0; r < nr; r++) dp[r] = buf[r * B + c];
            }
        }
    });
}

struct FourEng64 {
    int n, n1, n2;
    u64 invn;
    RowEng64 e1, e2;
    RowEng64 direct;
    bool useDirect;
    std::vector<u64> phase, iphase, scratch;
    FourEng64() : n(0), n1(0), n2(0), invn(1), useDirect(false) {}
    void build(int n_) {
        if (n == n_) return;
        n = n_;
        invn = powmod64((u64)n, P64 - 2);
        int dt = 8192;
        if (n <= dt) {
            useDirect = true;
            direct.build(n);
            return;
        }
        useDirect = false;
        int lg = 0; while ((1 << lg) < n) lg++;
        int l1 = lg / 2;
        n1 = 1 << l1; n2 = 1 << (lg - l1);
        e1.build(n1); e2.build(n2);
        phase.resize((std::size_t)n2); iphase.resize((std::size_t)n2);
        scratch.resize((std::size_t)n);
        const Mont64Ctx &c = mont64();
        invn = powmod64((u64)n, P64 - 2);
        u64 rn = powmod64(W64, 1ULL << (LOG64 - lg));
        u64 irn = powmod64(rn, P64 - 2);
        u64 rnM = mm64(rn, c.r2, c.np), irnM = mm64(irn, c.r2, c.np);
        phase[0] = c.one; iphase[0] = c.one;
        for (int j = 1; j < n2; j++) {
            phase[(std::size_t)j] = mm64(phase[(std::size_t)(j - 1)], rnM, c.np);
            iphase[(std::size_t)j] = mm64(iphase[(std::size_t)(j - 1)], irnM, c.np);
        }
    }
    void forward(u64 *a) {
        if (useDirect) { direct.fwd(a); return; }
        const u64 np = mont64().np, one = mont64().one;
        u64 *sc = scratch.data();
        nttTranspose(a, sc, n1, n2);
        auto fwdRow = [&](int j) {
            u64 *row = sc + (std::size_t)j * n1;
            e1.fwd(row);
            u64 ph = phase[(std::size_t)j], tw = one;
            for (int k = 0; k < n1; k++) { row[k] = mm64(row[k], tw, np); tw = mm64(tw, ph, np); }
        };
        if (n <= 8192) { for (int j = 0; j < n2; j++) fwdRow(j); }
        else cpuParForForce(n2, [&](int tid, int nt) {
            int r0 = (int)((long long)n2 * tid / nt), r1 = (int)((long long)n2 * (tid + 1) / nt);
            for (int j = r0; j < r1; j++) fwdRow(j);
        });
        nttTranspose(sc, a, n2, n1);
        if (n <= 8192) { for (int k = 0; k < n1; k++) e2.fwd(a + (std::size_t)k * n2); }
        else cpuParForForce(n1, [&](int tid, int nt) {
            int r0 = (int)((long long)n1 * tid / nt), r1 = (int)((long long)n1 * (tid + 1) / nt);
            for (int k = r0; k < r1; k++) e2.fwd(a + (std::size_t)k * n2);
        });
    }
    void inverse(u64 *a) {
        const u64 np = mont64().np, one = mont64().one;
        if (useDirect) {
            direct.inv(a);
            cpuParFor(n, [&](int tid, int nt) {
                int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
                for (int i = i0; i < i1; i++) a[i] = mm64(a[i], invn, np);
            });
            return;
        }
        u64 *sc = scratch.data();
        if (n <= 8192) { for (int k = 0; k < n1; k++) e2.inv(a + (std::size_t)k * n2); }
        else cpuParForForce(n1, [&](int tid, int nt) {
            int r0 = (int)((long long)n1 * tid / nt), r1 = (int)((long long)n1 * (tid + 1) / nt);
            for (int k = r0; k < r1; k++) e2.inv(a + (std::size_t)k * n2);
        });
        nttTranspose(a, sc, n1, n2);
        auto invRow = [&](int j) {
            u64 *row = sc + (std::size_t)j * n1;
            u64 ph = iphase[(std::size_t)j], tw = one;
            for (int k = 0; k < n1; k++) { row[k] = mm64(row[k], tw, np); tw = mm64(tw, ph, np); }
            e1.inv(row);
        };
        if (n <= 8192) { for (int j = 0; j < n2; j++) invRow(j); }
        else cpuParForForce(n2, [&](int tid, int nt) {
            int r0 = (int)((long long)n2 * tid / nt), r1 = (int)((long long)n2 * (tid + 1) / nt);
            for (int j = r0; j < r1; j++) invRow(j);
        });
        nttTranspose(sc, a, n2, n1);
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) a[i] = mm64(a[i], invn, np);
        });
    }
};
inline FourEng64 &four64() { static thread_local FourEng64 e; return e; }

static inline u32 lim9_dig3(const u32 *d, int l, int o) {
    u32 v = d[l];
    if (o == 0) return v % 1000u;
    if (o == 1) return (v / 1000u) % 1000u;
    return v / 1000000u;
}struct Buf64 {
    std::vector<u64> A, B;
    u32vec digits;
};
inline Buf64 &buf64() { static thread_local Buf64 b; return b; }
inline BigInt mulCoreBase1e6_1p(const BigInt &a, const BigInt &b, bool square) {
    Buf64 &tb = buf64();
    const u32vec &da = BigInt::Priv::D(a);
    const u32vec &db = square ? da : BigInt::Priv::D(b);
    const int La = BigInt::Priv::L(a), Lb = square ? La : BigInt::Priv::L(b);
    int ngA = (La + 1) / 2;
    int ra = ngA * 3;
    auto lastDig = [&](const u32vec &d, int L, int idx) -> u32 {
        int pairIdx = idx / 3;
        u64 q0 = (2 * pairIdx + 1 <= L) ? (u64)d[(std::size_t)(2 * pairIdx + 1)] : 0ULL;
        u64 q1 = (2 * pairIdx + 2 <= L) ? (u64)d[(std::size_t)(2 * pairIdx + 2)] : 0ULL;
        u64 v = q0 + q1 * 1000000000ULL;
        int r = idx % 3;
        if (r == 0) return (u32)(v % 1000000ULL);
        v /= 1000000ULL;
        if (r == 1) return (u32)(v % 1000000ULL);
        return (u32)(v / 1000000ULL);
    };
    while (ra > 1 && lastDig(da, La, ra - 1) == 0) ra--;
    int rb = square ? ra : ((Lb + 1) / 2) * 3;
    if (!square) while (rb > 1 && lastDig(db, Lb, rb - 1) == 0) rb--;
    int need = ra + rb;
    int n = 1;
    while (n < need) n <<= 1;
    FourEng64 &e = four64();
    e.build(n);
    const Mont64Ctx &c = mont64();
    std::vector<u64> &A = tb.A;
    A.resize((std::size_t)n);
    if (square) tb.B.clear();
    std::vector<u64> &B = tb.B;
    if (!square) B.resize((std::size_t)n);
    u64 *Ap = A.data(), *Bp = square ? 0 : B.data();
    const u64 r2 = c.r2, np = c.np;
    cpuParFor(n, [&](int tid, int nt) {
        int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
        for (int i = i0; i < i1; i++) { Ap[i] = 0ULL; if (!square) Bp[i] = 0ULL; }
    });
    auto load = [&](const u32vec &d, int L, int r, u64 *dst) {
        int ng = (r + 2) / 3;
        cpuParFor(ng, [&](int tid, int nt) {
            int g0 = (int)((long long)ng * tid / nt), g1 = (int)((long long)ng * (tid + 1) / nt);
            for (int g = g0; g < g1; g++) {
                int i0 = 2 * g + 1;
                u64 x0 = (i0 <= L) ? (u64)d[(std::size_t)i0] : 0ULL;
                u64 x1 = (i0 + 1 <= L) ? (u64)d[(std::size_t)(i0 + 1)] : 0ULL;
                u64 v = x0 + x1 * 1000000000ULL;
                u32 d0 = (u32)(v % 1000000ULL); v /= 1000000ULL;
                u32 d1 = (u32)(v % 1000000ULL); v /= 1000000ULL;
                u32 d2 = (u32)v;
                int base = 3 * g;
                if (base < r) dst[(std::size_t)base] = mm64(d0, r2, np);
                if (base + 1 < r) dst[(std::size_t)(base + 1)] = mm64(d1, r2, np);
                if (base + 2 < r) dst[(std::size_t)(base + 2)] = mm64(d2, r2, np);
            }
        });
    };
    load(da, La, ra, Ap);
    if (!square) load(db, Lb, rb, Bp);
    e.forward(Ap);
    if (square) {
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) Ap[i] = mm64(Ap[i], Ap[i], np);
        });
    } else {
        e.forward(Bp);
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) Ap[i] = mm64(Ap[i], Bp[i], np);
        });
    }
    e.inverse(Ap);

    BigInt r;
    u32vec &dig = tb.digits;
    dig.resize((std::size_t)need + 16);
    u32 *dp = dig.data();
    u64 carry = 0;
    int len = 0;
    for (int k = 0; k < need; k++) {
        u64 v = Ap[k] + carry;
        dp[k] = (u32)(v % 1000000ULL);
        carry = v / 1000000ULL;
    }
    len = need;
    while (carry) {
        dp[len++] = (u32)(carry % 1000000ULL);
        carry /= 1000000ULL;
    }
    int ngOut = (len + 2) / 3;
    int padTo = ngOut * 3;
    if ((int)dig.size() < padTo) dig.resize((std::size_t)padTo);
    for (int i = len; i < padTo; i++) dp[i] = 0;
    int maxLimbs = 2 * ngOut + 16;
    GJ_::ensure(BigInt::Priv::D(r), (std::size_t)maxLimbs + 4);
    u32 *rp = BigInt::Priv::D(r).data();
    cpuParFor(ngOut, [&](int tid, int nt) {
        int g0 = (int)((long long)ngOut * tid / nt), g1 = (int)((long long)ngOut * (tid + 1) / nt);
        for (int g = g0; g < g1; g++) {
            const u32 *p = dp + (std::size_t)(3 * g);
            u64 v = (u64)p[0] + 1000000ULL * (u64)p[1] + 1000000000000ULL * (u64)p[2];
            rp[1 + 2 * g] = (u32)(v % 1000000000ULL);
            rp[2 + 2 * g] = (u32)(v / 1000000000ULL);
        }
    });
    int li = 1 + 2 * ngOut;
    while (li > 1 && rp[li - 1] == 0) li--;
    BigInt::Priv::L(r) = li - 1;
    GJ_::trim(r);
    BigInt::Priv::N(r) = (BigInt::Priv::N(a) != BigInt::Priv::N(b)) && !r.isZero();
    return r;
}
inline BigInt mulCoreBase1e5_1p(const BigInt &a, const BigInt &b, bool square) {
    using namespace GJ_NTT;
    const u32vec &da = BigInt::Priv::D(a);
    const u32vec &db = square ? da : BigInt::Priv::D(b);
    const int La = BigInt::Priv::L(a), Lb = square ? La : BigInt::Priv::L(b);
    const int ga = (La + 4) / 5, gb = square ? ga : (Lb + 4) / 5;
    const int ra = ga * 9, rb = gb * 9;
    const int need = ra + rb;
    int n = 1;
    while (n < need) n <<= 1;
    FourEng64 &e = four64();
    e.build(n);
    const Mont64Ctx &c = mont64();
    const u64 r2 = c.r2, np = c.np;
    Buf64 &tb = buf64();
    std::vector<u64> &A = tb.A;
    A.resize((std::size_t)n);
    std::vector<u64> *Bvec = 0;
    if (!square) { Bvec = &tb.B; Bvec->resize((std::size_t)n); }
    u64 *Ap = A.data(), *Bp = square ? 0 : Bvec->data();
    cpuParFor(n, [&](int tid, int nt) {
        int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
        for (int i = i0; i < i1; i++) { Ap[i] = 0ULL; if (!square) Bp[i] = 0ULL; }
    });
    auto loadGroups = [&](const u32 *d, int L, int ng, u64 *dst) {
        cpuParFor(ng, [&](int tid, int nt) {
            int g0 = (int)((long long)ng * tid / nt), g1 = (int)((long long)ng * (tid + 1) / nt);
            for (int g = g0; g < g1; g++) {
                u64 q[5];
                int base = 5 * g + 1;
                for (int i = 0; i < 5; i++) { int li = base + i; q[i] = (li <= L) ? (u64)d[(std::size_t)li] : 0ULL; }
                for (int r = 0; r < 9; r++) {
                    u64 rem = 0;
                    for (int i = 4; i >= 0; i--) {
                        u64 cur = rem * 1000000000ULL + q[i];
                        q[i] = cur / 100000ULL;
                        rem = cur % 100000ULL;
                    }
                    dst[(std::size_t)(9 * g + r)] = mm64(rem, r2, np);
                }
            }
        });
    };
    loadGroups(da.data(), La, ga, Ap);
    if (!square) loadGroups(db.data(), Lb, gb, Bp);
    e.forward(Ap);
    if (square) {
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) Ap[i] = mm64(Ap[i], Ap[i], np);
        });
    } else {
        e.forward(Bp);
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) Ap[i] = mm64(Ap[i], Bp[i], np);
        });
    }
    e.inverse(Ap);

    u32vec &dig = tb.digits;
    dig.resize((std::size_t)need + 16);
    u32 *dp = dig.data();
    u64 carry = 0;
    for (int k = 0; k < need; k++) {
        u64 v = Ap[k] + carry;
        dp[k] = (u32)(v % 100000ULL);
        carry = v / 100000ULL;
    }
    int len = need;
    while (carry) {
        dp[len++] = (u32)(carry % 100000ULL);
        carry /= 100000ULL;
    }
    int ngOut = (len + 8) / 9;
    int padTo = ngOut * 9;
    if ((int)dig.size() < padTo) dig.resize((std::size_t)padTo);
    for (int i = len; i < padTo; i++) dp[i] = 0;
    BigInt r;
    int maxLimbs = ngOut * 5 + 16;
    GJ_::ensure(BigInt::Priv::D(r), (std::size_t)maxLimbs + 4);
    u32 *rp = BigInt::Priv::D(r).data();
    cpuParFor(ngOut, [&](int tid, int nt) {
        int g0 = (int)((long long)ngOut * tid / nt), g1 = (int)((long long)ngOut * (tid + 1) / nt);
        for (int g = g0; g < g1; g++) {
            const u32 *p = dp + (std::size_t)(9 * g);
            u64 limbs[5] = {0,0,0,0,0};
            for (int rr = 8; rr >= 0; rr--) {
                u64 c2 = p[rr];
                for (int i = 0; i < 5; i++) {
                    u64 v = limbs[i] * 100000ULL + c2;
                    limbs[i] = v % 1000000000ULL;
                    c2 = v / 1000000000ULL;
                }
            }
            u32 *o = rp + 1 + 5 * g;
            for (int i = 0; i < 5; i++) o[i] = (u32)limbs[i];
        }
    });
    int li = 1 + 5 * ngOut;
    while (li > 1 && rp[li - 1] == 0) li--;
    BigInt::Priv::L(r) = li - 1;
    GJ_::trim(r);
    BigInt::Priv::N(r) = (BigInt::Priv::N(a) != BigInt::Priv::N(b)) && !r.isZero();
    return r;
}
inline BigInt mulCore2pBase1e6(const BigInt &a, const BigInt &b, bool square) {
    using namespace GJ_NTT;
    u32vec ea, eb;
    toBase1e6(a, ea);
    int ra = (int)ea.size();
    int rb = ra;
    if (!square) { toBase1e6(b, eb); rb = (int)eb.size(); }
    int need = ra + rb;
    int n = 1;
    while (n < need) n <<= 1;
    Engine<P1, P1_ROOT> &e1 = engine<P1, P1_ROOT>();
    Engine<P2, P2_ROOT> &e2 = engine<P2, P2_ROOT>();
    e1.build(n); e2.build(n);
    u32vec A((std::size_t)n, 0), B;
    if (!square) B.assign((std::size_t)n, 0);
    u32vec R1((std::size_t)need, 0), R2((std::size_t)need, 0);

     
    std::copy(ea.begin(), ea.end(), A.begin());
    e1.forward(A.data());
    if (square) {
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) A[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * A[(std::size_t)i] % P1);
        });
    } else {
        std::copy(eb.begin(), eb.end(), B.begin());
        e1.forward(B.data());
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) A[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * B[(std::size_t)i] % P1);
        });
    }
    e1.inverse(A.data());
    {
        u32 iv = e1.invn;
        cpuParFor(need, [&](int tid, int nt) {
            int i0 = (int)((long long)need * tid / nt), i1 = (int)((long long)need * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) R1[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * iv % P1);
        });
    }

     
    std::copy(ea.begin(), ea.end(), A.begin());
    std::fill(A.begin() + ea.size(), A.end(), 0);
    e2.forward(A.data());
    if (square) {
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) A[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * A[(std::size_t)i] % P2);
        });
    } else {
        std::copy(eb.begin(), eb.end(), B.begin());
        std::fill(B.begin() + eb.size(), B.end(), 0);
        e2.forward(B.data());
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) A[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * B[(std::size_t)i] % P2);
        });
    }
    e2.inverse(A.data());
    {
        u32 iv = e2.invn;
        cpuParFor(need, [&](int tid, int nt) {
            int i0 = (int)((long long)need * tid / nt), i1 = (int)((long long)need * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) R2[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * iv % P2);
        });
    }

     
    const Crt &c = crt();
    u32vec out((std::size_t)need + 8, 0);
    u64 carry = 0;
    for (int k = 0; k < need; k++) {
        u64 r1 = R1[(std::size_t)k];
        u64 r2 = R2[(std::size_t)k];
        u64 x1 = r1 % (u64)P2;
        u64 d1 = r2 + (u64)P2 - x1;
        if (d1 >= (u64)P2) d1 -= (u64)P2;
        u64 t1 = d1 * (u64)c.inv1_2 % (u64)P2;
        u64 x12 = r1 + (u64)P1 * t1;
        u64 v = x12 + carry;
        out[(std::size_t)k] = (u32)(v % 1000000ULL);
        carry = v / 1000000ULL;
    }
    int len = need;
    while (carry) {
        out[(std::size_t)len++] = (u32)(carry % 1000000ULL);
        carry /= 1000000ULL;
    }
    while (len > 1 && out[(std::size_t)(len - 1)] == 0) len--;
    out.resize((std::size_t)len);
    bool neg = (BigInt::Priv::N(a) != BigInt::Priv::N(b));
    return fromBase1e6(out, neg);
}
 
inline BigInt mulCore(const BigInt &a, const BigInt &b, bool square) {
    using namespace GJ_NTT;
    int need = BigInt::Priv::L(a) + BigInt::Priv::L(b);
    GJ_::checkCap(need + 1, "mul");
    int n = 1;
    while (n < need) n <<= 1;

    int mn = std::min(BigInt::Priv::L(a), BigInt::Priv::L(b));
    {
        long double bound = (long double)mn * 1e18L;
        long double lim = (long double)P1 * (long double)P2 * (long double)P3;
        if (bound >= lim) throw std::overflow_error("GJDJF: NTT coefficient overflow");
    }

#if GJ_ENABLE_CUDA
     
    if (n >= GJ_CUDA_MIN_LIMBS) {
        BigInt g;
        if (GJ_::cudaMulLimbs(a, b, square, g)) return g;
    }
#endif
     
    const bool two = ((long double)mn * 1e18L < (long double)P1 * (long double)P2);
#ifndef GJ_NO_BASE1E6
    if (!two && mn <= 6000000) {
        int ra6 = (3 * BigInt::Priv::L(a) + 1) / 2;
        int rb6 = square ? ra6 : (3 * BigInt::Priv::L(b) + 1) / 2;
        int n6 = 1; while (n6 < ra6 + rb6) n6 <<= 1;
        if (n6 <= (1 << LOG64)) return mulCoreBase1e6_1p(a, b, square);
    }
#endif
#ifndef GJ_NO_BASE1E5
    if (!two && mn > 6000000) {
        int ga = (BigInt::Priv::L(a) + 4) / 5, gb = (BigInt::Priv::L(b) + 4) / 5;
        int need5 = (ga + gb) * 9;
        int n5 = 1; while (n5 < need5) n5 <<= 1;
        if (n5 <= (1 << LOG64)) return mulCoreBase1e5_1p(a, b, square);
    }
#endif
    if (n > (1 << MAX_NTT_LOG))
        return mulSplitChunks(a, b, square);

    Engine<P1, P1_ROOT> &e1 = engine<P1, P1_ROOT>();
    Engine<P2, P2_ROOT> &e2 = engine<P2, P2_ROOT>();
    Engine<P3, P3_ROOT> &e3 = engine<P3, P3_ROOT>();
    e1.build(n); e2.build(n);
    if (!two) e3.build(n);

    Pool &pl = pool();
    bool usePool = !pl.busy;
    if (usePool) pl.busy = true;
    PoolRelease::Guard guard(usePool ? &pl.busy : 0);
    u32vec lA, lB, lR1, lR2;
    u32vec &A  = usePool ? pl.A  : lA;
    u32vec &B  = usePool ? pl.B  : lB;
    u32vec &R1 = usePool ? pl.R1 : lR1;
    u32vec &R2 = usePool ? pl.R2 : lR2;

     
    loadRes(A, a, n, P1);
    e1.forward(A.data());
    if (square) {
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) A[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * A[(std::size_t)i] % P1);
        });
    } else {
        loadRes(B, b, n, P1);
        e1.forward(B.data());
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) A[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * B[(std::size_t)i] % P1);
        });
    }
    e1.inverse(A.data());
    R1.resize((std::size_t)need);
    {
        u32 iv = e1.invn; u32 *rp = R1.data(); const u32 *ap = A.data();
        cpuParFor(need, [&](int tid, int nt) {
            int i0 = (int)((long long)need * tid / nt), i1 = (int)((long long)need * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) rp[i] = (u32)((u64)ap[i] * iv % P1);
        });
    }

     
    loadRes(A, a, n, P2);
    e2.forward(A.data());
    if (square) {
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) A[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * A[(std::size_t)i] % P2);
        });
    } else {
        loadRes(B, b, n, P2);
        e2.forward(B.data());
        cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) A[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * B[(std::size_t)i] % P2);
        });
    }
    e2.inverse(A.data());
    R2.resize((std::size_t)need);
    {
        u32 iv = e2.invn; u32 *rp = R2.data(); const u32 *ap = A.data();
        cpuParFor(need, [&](int tid, int nt) {
            int i0 = (int)((long long)need * tid / nt), i1 = (int)((long long)need * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) rp[i] = (u32)((u64)ap[i] * iv % P2);
        });
    }

     
    if (!two) {
        loadRes(A, a, n, P3);
        e3.forward(A.data());
        if (square) {
            cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) A[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * A[(std::size_t)i] % P3);
        });
        } else {
            loadRes(B, b, n, P3);
            e3.forward(B.data());
            cpuParFor(n, [&](int tid, int nt) {
            int i0 = (int)((long long)n * tid / nt), i1 = (int)((long long)n * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) A[(std::size_t)i] = (u32)((u64)A[(std::size_t)i] * B[(std::size_t)i] % P3);
        });
        }
        e3.inverse(A.data());
        u32 iv = e3.invn; u32 *ap = A.data();
        cpuParFor(need, [&](int tid, int nt) {
            int i0 = (int)((long long)need * tid / nt), i1 = (int)((long long)need * (tid + 1) / nt);
            for (int i = i0; i < i1; i++) ap[i] = (u32)((u64)ap[i] * iv % P3);
        });
    }

    const Crt &c = crt();
    const u64 B9 = (u64)GJ_::BASE;
    BigInt r;
    GJ_::ensure(BigInt::Priv::D(r), need + 4);
    u64 carry = 0;
    for (int k = 0; k < need; k++) {
        u32 r1 = R1[(std::size_t)k];
        u32 r2 = R2[(std::size_t)k];
        u32 x1 = (u32)((u64)r1 % (u64)P2);
        u64 d1 = (u64)r2 + (u64)P2 - (u64)x1;
        if (d1 >= (u64)P2) d1 -= (u64)P2;
        u64 t1 = d1 * (u64)c.inv1_2 % (u64)P2;
        u64 x12 = (u64)r1 + (u64)P1 * t1;                

        u32 c0, c1, c2;
        if (two) {
            c0 = (u32)(x12 % B9);
            u64 h = x12 / B9;
            c1 = (u32)(h % B9);
            c2 = (u32)(h / B9);
        } else {
            u32 r3 = A[(std::size_t)k];
            u32 x12m = (u32)(x12 % (u64)P3);
            u64 d2 = (u64)r3 + (u64)P3 - (u64)x12m;
            if (d2 >= (u64)P3) d2 -= (u64)P3;
            u64 t2 = d2 * (u64)c.inv12 % (u64)P3;
            u64 lo = (u64)c.p12lo * t2;                  
            u64 hi = (u64)c.p12hi * t2;                  
            u64 v  = x12 + lo;                           
            c0 = (u32)(v % B9);
            u64 hc = v / B9 + hi;
            c1 = (u32)(hc % B9);
            c2 = (u32)(hc / B9);
        }
        u64 v2 = (u64)c0 + carry;
        BigInt::Priv::D(r)[k + 1] = (u32)(v2 % B9);
        carry = v2 / B9 + (u64)c1 + (u64)c2 * B9;
    }
    int k = need;
    while (carry) {
        BigInt::Priv::D(r)[k + 1] = (u32)(carry % B9);
        carry /= B9;
        k++;
    }
    BigInt::Priv::L(r) = k;
    GJ_::trim(r);
    BigInt::Priv::N(r) = (BigInt::Priv::N(a) != BigInt::Priv::N(b)) && !r.isZero();
    return r;
}

typedef __int128 gjk_i128;
inline std::vector<gjk_i128> gjkRec(const std::vector<u32> &a, const std::vector<u32> &b) {
    int m = (int)a.size();
    std::vector<gjk_i128> out(2 * m - 1, 0);
    if (m <= 32) {
        for (int i = 0; i < m; i++) {
            u64 ai = a[i]; if (!ai) continue;
            for (int j = 0; j < m; j++) out[i + j] += (gjk_i128)ai * b[j];
        }
        return out;
    }
    int h = m / 2, l2 = m - h;
    std::vector<u32> a0(a.begin(), a.begin() + h), a1(a.begin() + h, a.end());
    std::vector<u32> b0(b.begin(), b.begin() + h), b1(b.begin() + h, b.end());
    std::vector<gjk_i128> z0 = gjkRec(a0, b0);
    std::vector<gjk_i128> z2 = gjkRec(a1, b1);
    std::vector<u32> as(l2), bs(l2);
    for (int i = 0; i < h; i++) { as[i] = a0[i] + a1[i]; bs[i] = b0[i] + b1[i]; }
    for (int i = h; i < l2; i++) { as[i] = a1[i]; bs[i] = b1[i]; }
    std::vector<gjk_i128> z1 = gjkRec(as, bs);
    for (int i = 0; i < (int)z1.size(); i++) {
        if (i < (int)z0.size()) z1[i] -= z0[i];
        if (i < (int)z2.size()) z1[i] -= z2[i];
    }
    for (int i = 0; i < (int)z0.size(); i++) out[i] += z0[i];
    for (int i = 0; i < (int)z1.size(); i++) out[i + h] += z1[i];
    for (int i = 0; i < (int)z2.size(); i++) out[i + 2 * h] += z2[i];
    return out;
}
inline BigInt mulKar(const BigInt &a, const BigInt &b) {
    int na = BigInt::Priv::L(a), nb = BigInt::Priv::L(b);
    int m = na > nb ? na : nb; if (m & 1) m++;
    std::vector<u32> va(m, 0), vb(m, 0);
    for (int i = 1; i <= na; i++) va[i - 1] = BigInt::Priv::D(a)[i];
    for (int i = 1; i <= nb; i++) vb[i - 1] = BigInt::Priv::D(b)[i];
    std::vector<gjk_i128> c = gjkRec(va, vb);
    BigInt r; GJ_::ensure(BigInt::Priv::D(r), 2 * m + 6);
    gjk_i128 carry = 0;
    int outn = 0;
    for (int k = 0; k < (int)c.size(); k++) {
        gjk_i128 v = c[k] + carry;
        gjk_i128 q = v / GJ_::BASE, rr = v % GJ_::BASE;
        if (rr < 0) { rr += GJ_::BASE; q -= 1; }
        BigInt::Priv::D(r)[k + 1] = (u32)rr;
        carry = q; outn = k + 1;
    }
    while (carry != 0) {
        gjk_i128 v = carry;
        gjk_i128 q = v / GJ_::BASE, rr = v % GJ_::BASE;
        if (rr < 0) { rr += GJ_::BASE; q -= 1; }
        BigInt::Priv::D(r)[++outn] = (u32)rr;
        carry = q;
    }
    if (outn < 1) outn = 1;
    BigInt::Priv::L(r) = outn;
    GJ_::trim(r);
    BigInt::Priv::N(r) = (BigInt::Priv::N(a) != BigInt::Priv::N(b)) && !r.isZero();
    return r;
}

typedef __int128 gjkf_i128;
inline void karFlat(const unsigned int *a, const unsigned int *b, int n, gjkf_i128 *out) {
    if (n <= 32) {
        for (int i = 0; i < n; i++) {
            unsigned long long ai = a[i]; if (!ai) continue;
            for (int j = 0; j < n; j++) out[i + j] += (gjkf_i128)ai * b[j];
        }
        return;
    }
    if (n & 1) {
        int np = n + 1;
        std::vector<unsigned int> pa(np, 0), pb(np, 0);
        for (int i = 0; i < n; i++) { pa[i] = a[i]; pb[i] = b[i]; }
        std::vector<gjkf_i128> oo(2 * np - 1, 0);
        karFlat(pa.data(), pb.data(), np, oo.data());
        for (int i = 0; i < 2 * n - 1; i++) out[i] += oo[i];
        return;
    }
    int h = n / 2;
    karFlat(a, b, h, out);
    karFlat(a + h, b + h, h, out + 2 * h);
    std::vector<unsigned int> sa(h + 1, 0), sb(h + 1, 0);
    unsigned long long ca = 0, cb = 0;
    for (int i = 0; i < h; i++) {
        unsigned long long va = (unsigned long long)a[i] + a[h + i] + ca;
        sa[i] = (unsigned int)(va % 1000000000ULL); ca = va / 1000000000ULL;
        unsigned long long vb = (unsigned long long)b[i] + b[h + i] + cb;
        sb[i] = (unsigned int)(vb % 1000000000ULL); cb = vb / 1000000000ULL;
    }
    sa[h] = (unsigned int)ca; sb[h] = (unsigned int)cb;
    std::vector<gjkf_i128> tmp(2 * h + 1, 0);
    karFlat(sa.data(), sb.data(), h + 1, tmp.data());
    for (int i = 0; i < 2 * h - 1; i++) tmp[i] -= out[i] + out[2 * h + i];
    for (int i = 0; i < 2 * h - 1; i++) out[h + i] += tmp[i];
}
inline BigInt mulKarFast(const BigInt &a, const BigInt &b) {
    int na = BigInt::Priv::L(a), nb = BigInt::Priv::L(b);
    int m = na > nb ? na : nb;
    std::vector<unsigned int> va(m, 0), vb(m, 0);
    for (int i = 1; i <= na; i++) va[i - 1] = BigInt::Priv::D(a)[i];
    for (int i = 1; i <= nb; i++) vb[i - 1] = BigInt::Priv::D(b)[i];
    std::vector<gjkf_i128> c(2 * m + 2, 0);
    karFlat(va.data(), vb.data(), m, c.data());
    BigInt r; GJ_::ensure(BigInt::Priv::D(r), 2 * m + 8);
    gjkf_i128 carry = 0;
    int outn = 0;
    for (int k = 0; k < 2 * m - 1; k++) {
        gjkf_i128 v = c[k] + carry;
        gjkf_i128 q = v / (gjkf_i128)GJ_::BASE;
        gjkf_i128 rr = v - q * (gjkf_i128)GJ_::BASE;
        if (rr < 0) { rr += GJ_::BASE; q -= 1; }
        BigInt::Priv::D(r)[k + 1] = (unsigned int)rr;
        carry = q; outn = k + 1;
    }
    while (carry != 0) {
        gjkf_i128 q = carry / (gjkf_i128)GJ_::BASE;
        gjkf_i128 rr = carry - q * (gjkf_i128)GJ_::BASE;
        if (rr < 0) { rr += GJ_::BASE; q -= 1; }
        BigInt::Priv::D(r)[++outn] = (unsigned int)rr;
        carry = q;
    }
    if (outn < 1) outn = 1;
    BigInt::Priv::L(r) = outn;
    GJ_::trim(r);
    BigInt::Priv::N(r) = (BigInt::Priv::N(a) != BigInt::Priv::N(b)) && !r.isZero();
    return r;
}

inline BigInt mul(const BigInt &a, const BigInt &b) {
    if (a.isZero() || b.isZero()) return BigInt();
     
     
    GJ_::checkResult((long long)a.digits() + (long long)b.digits() - 1, "mul");
    if (&a == &b) return mulSqr(a);                  
    if (std::min(BigInt::Priv::L(a), BigInt::Priv::L(b)) < GJ_NTT_THRESHOLD) return mulSchool(a, b);
    return mulCore(a, b, false);
}

 
inline BigInt mulSqr(const BigInt &a) {
    if (a.isZero()) return BigInt();
    GJ_::checkResult(2LL * a.digits() - 1LL, "sqr");    
    if (BigInt::Priv::L(a) < GJ_NTT_THRESHOLD) return mulSchool(a, a);
    return mulCore(a, a, true);
}

namespace GJ_ {

inline void divmodSmall(const BigInt &a, u32 m, BigInt &q, u32 &rem) {
    if (m == 0) throw std::runtime_error("GJDJF: division by zero");
    if (a.isZero()) { q = BigInt(); rem = 0; return; }
    BigInt r;
    ensure(BigInt::Priv::D(r), BigInt::Priv::L(a) + 2);
    BigInt::Priv::L(r) = BigInt::Priv::L(a);
    u64 cur = 0;
    for (int i = BigInt::Priv::L(a); i >= 1; i--) {
        cur = cur * (u64)BASE + (u64)BigInt::Priv::D(a)[i];
        BigInt::Priv::D(r)[i] = (u32)(cur / (u64)m);
        cur %= (u64)m;
    }
    rem = (u32)cur;
    trim(r);
    q = r;
}

 
inline void divmodAbs(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    using namespace GJ_;
    BigInt aa = absVal(a), bb = absVal(b);
    if (cmpAbs(aa, bb) < 0) { q = BigInt(); r = aa; return; }
    if (BigInt::Priv::N(a) || BigInt::Priv::N(b)) { divmodAbs(aa, bb, q, r); return; }
    if (BigInt::Priv::L(b) == 1) {
        u32 rem = 0; BigInt qq;
        divmodSmall(a, BigInt::Priv::D(b)[1], qq, rem);
        q = qq;
        r = BigInt((i64)rem);
        return;
    }
    const int n = BigInt::Priv::L(b), m = BigInt::Priv::L(a) - n;
    const u64 B9 = (u64)BASE;
    u32 dn = (u32)(B9 / ((u64)BigInt::Priv::D(b)[n] + 1));       

    u32vec v((std::size_t)n), u((std::size_t)(BigInt::Priv::L(a) + 1));
    {
        u64 carry = 0;
        for (int i = 1; i <= n; i++) {
            u64 cur = (u64)BigInt::Priv::D(b)[i] * dn + carry;
            v[(std::size_t)(i - 1)] = (u32)(cur % B9);
            carry = cur / B9;
        }
    }
    {
        u64 carry = 0;
        for (int i = 1; i <= BigInt::Priv::L(a); i++) {
            u64 cur = (u64)BigInt::Priv::D(a)[i] * dn + carry;
            u[(std::size_t)(i - 1)] = (u32)(cur % B9);
            carry = cur / B9;
        }
        u[(std::size_t)BigInt::Priv::L(a)] = (u32)carry;
    }

    const u32 vtop = v[(std::size_t)(n - 1)];
    const u32 vsec = v[(std::size_t)(n - 2)];
    u32vec qd((std::size_t)(m + 1), 0);

    for (int j = m; j >= 0; j--) {
        u64 num  = (u64)u[(std::size_t)(j + n)] * B9 + (u64)u[(std::size_t)(j + n - 1)];
        u64 qhat = num / (u64)vtop;
        u64 rhat = num % (u64)vtop;
        while (qhat >= B9 || qhat * (u64)vsec > rhat * B9 + (u64)u[(std::size_t)(j + n - 2)]) {
            qhat--;
            rhat += (u64)vtop;
            if (rhat >= B9) break;
        }
        u64 mulcarry = 0;
        i64 borrow = 0;
        for (int i = 0; i < n; i++) {
            u64 p = qhat * (u64)v[(std::size_t)i] + mulcarry;
            mulcarry = p / B9;
            u32 pl = (u32)(p % B9);
            i64 t = (i64)u[(std::size_t)(i + j)] - (i64)pl - borrow;
            borrow = 0;
            if (t < 0) { t += (i64)BASE; borrow = 1; }
            u[(std::size_t)(i + j)] = (u32)t;
        }
        i64 t = (i64)u[(std::size_t)(j + n)] - (i64)mulcarry - borrow;
        if (t < 0) {                        
            qhat--;
            i64 c2 = 0;
            for (int i = 0; i < n; i++) {
                i64 s = (i64)u[(std::size_t)(i + j)] + (i64)v[(std::size_t)i] + c2;
                c2 = 0;
                if (s >= (i64)BASE) { s -= (i64)BASE; c2 = 1; }
                u[(std::size_t)(i + j)] = (u32)s;
            }
            t += c2;
        }
        u[(std::size_t)(j + n)] = (u32)t;
        qd[(std::size_t)j] = (u32)qhat;
    }

    BigInt qq;
    ensure(BigInt::Priv::D(qq), m + 3);
    BigInt::Priv::L(qq) = m + 1;
    for (int i = 0; i <= m; i++) BigInt::Priv::D(qq)[i + 1] = qd[(std::size_t)i];
    trim(qq);
    q = qq;

     
    BigInt rr;
    ensure(BigInt::Priv::D(rr), n + 3);
    BigInt::Priv::L(rr) = n;
    u64 cur = 0;
    for (int i = n - 1; i >= 0; i--) {
        cur = cur * B9 + (u64)u[(std::size_t)i];
        BigInt::Priv::D(rr)[i + 1] = (u32)(cur / (u64)dn);
        cur %= (u64)dn;
    }
    trim(rr);
    r = rr;
}

#ifndef GJ_BZ_THRESHOLD
#define GJ_BZ_THRESHOLD 64         
#endif
#ifndef GJ_BZ_BASE
#define GJ_BZ_BASE 32              
#endif

inline bool &bzFailed() { static thread_local bool f = false; return f; }

inline BigInt limbShift(const BigInt &x, int k) {           
    BigInt y;
    if (x.isZero()) return y;
    ensure(BigInt::Priv::D(y), BigInt::Priv::L(x) + k + 3);
    for (int i = 1; i <= BigInt::Priv::L(x) + k + 2; i++) BigInt::Priv::D(y)[i] = 0;
    for (int i = 1; i <= BigInt::Priv::L(x); i++) BigInt::Priv::D(y)[i + k] = BigInt::Priv::D(x)[i];
    BigInt::Priv::L(y) = BigInt::Priv::L(x) + k;
    return y;
}

inline BigInt lowLimbs(const BigInt &x, int k) {            
    BigInt y;
    int t = std::min(BigInt::Priv::L(x), k);
    if (t <= 0) return y;
    ensure(BigInt::Priv::D(y), t + 2);
    for (int i = 1; i <= t; i++) BigInt::Priv::D(y)[i] = BigInt::Priv::D(x)[i];
    BigInt::Priv::L(y) = t;
    trim(y);
    return y;
}

inline BigInt highLimbs(const BigInt &x, int k) {           
    if (BigInt::Priv::L(x) <= k) return BigInt();
    BigInt y;
    int t = BigInt::Priv::L(x) - k;
    ensure(BigInt::Priv::D(y), t + 2);
    for (int i = 1; i <= t; i++) BigInt::Priv::D(y)[i] = BigInt::Priv::D(x)[i + k];
    BigInt::Priv::L(y) = t;
    trim(y);
    return y;
}

inline void highLimbsInto(const BigInt &x, int k, BigInt &y) {    
    int lx = BigInt::Priv::L(x);
    if (lx <= k) { y = BigInt(); return; }
    int t = lx - k;
    ensure(BigInt::Priv::D(y), t + 2);
    const u32vec &dx = BigInt::Priv::D(x);
    u32vec &dy = BigInt::Priv::D(y);
    for (int i = 1; i <= t; i++) dy[(std::size_t)i] = dx[(std::size_t)(i + k)];
    BigInt::Priv::L(y) = t;
    BigInt::Priv::N(y) = BigInt::Priv::N(x);
    trim(y);
}
inline void highLimbsInPlace(BigInt &x, int k) {                 
    int lx = BigInt::Priv::L(x);
    if (lx <= k) { x = BigInt(); return; }
    int t = lx - k;
    u32vec &dx = BigInt::Priv::D(x);
    for (int i = 1; i <= t; i++) dx[(std::size_t)i] = dx[(std::size_t)(i + k)];
    BigInt::Priv::L(x) = t;
    trim(x);
}
inline void bzD3n2n(const BigInt &A, const BigInt &B, int n, BigInt &Q, BigInt &R);

 
inline void bzD2n1n(const BigInt &A, const BigInt &B, int n, BigInt &Q, BigInt &R) {
    if (cmpAbs(A, B) < 0) { Q = BigInt(); R = A; return; }
    if (n < GJ_BZ_BASE) { divmodAbs(A, B, Q, R); return; }
    if (n & 1) {                                             
        BigInt Q2, R2;
        bzD2n1n(limbShift(A, 1), limbShift(B, 1), n + 1, Q2, R2);
        Q = Q2; R = highLimbs(R2, 1);
        return;
    }
    const int half = n >> 1;
    BigInt Q1, R1, Q2, R2;
    bzD3n2n(highLimbs(A, half), B, n, Q1, R1);
    bzD3n2n(add(limbShift(R1, half), lowLimbs(A, half)), B, n, Q2, R2);
    Q = add(limbShift(Q1, half), Q2);
    R = R2;
}

 
inline void bzD3n2n(const BigInt &A, const BigInt &B, int n, BigInt &Q, BigInt &R) {
    const int half = n >> 1;
    BigInt a12 = highLimbs(A, half);
    BigInt a3  = lowLimbs(A, half);
    BigInt a1  = highLimbs(A, 2 * half);       
    BigInt b1  = highLimbs(B, half);
    BigInt b2  = lowLimbs(B, half);

    BigInt Qh, Rh;
    if (cmpAbs(a1, b1) < 0) {
        bzD2n1n(a12, b1, half, Qh, Rh);
    } else {
        Qh = subAbs(limbShift(BigInt(1), half), BigInt(1));    
        Rh = add(subAbs(a12, limbShift(b1, half)), b1);
    }

    BigInt num = add(limbShift(Rh, half), a3);
    BigInt t   = mul(Qh, b2);
    bool neg = false;
    BigInt Rr;
    if (cmpAbs(num, t) >= 0) Rr = subAbs(num, t);
    else { Rr = subAbs(t, num); neg = true; }

    int guard = 0;
    while (neg) {
        if (++guard > 4) { bzFailed() = true; Q = BigInt(); R = BigInt(); return; }
        Qh = subAbs(Qh, BigInt(1));
        if (cmpAbs(Rr, B) > 0) Rr = subAbs(Rr, B);
        else { Rr = subAbs(B, Rr); neg = false; }
    }
    Q = Qh; R = Rr;
}

 
inline void divmodBZraw(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    bzFailed() = false;
    u32 k = (u32)((u64)BASE / ((u64)BigInt::Priv::D(b)[BigInt::Priv::L(b)] + 1));          
    BigInt A  = mulSmall(a, (i64)k);
    BigInt Bb = mulSmall(b, (i64)k);
    int sh = 0;
    if (BigInt::Priv::L(Bb) & 1) { A = limbShift(A, 1); Bb = limbShift(Bb, 1); sh = 1; }
    const int n = BigInt::Priv::L(Bb);

    BigInt Q, R;
    int chunks = (BigInt::Priv::L(A) + n - 1) / n;
    for (int c = chunks - 1; c >= 0 && !bzFailed(); c--) {
        BigInt cur = add(limbShift(R, n), lowLimbs(highLimbs(A, c * n), n));
        BigInt qi, ri;
        bzD2n1n(cur, Bb, n, qi, ri);
        Q = add(limbShift(Q, n), qi);
        R = ri;
    }
    if (bzFailed()) { divmodAbs(a, b, q, r); return; }
    if (sh) R = highLimbs(R, 1);
    {    
        BigInt rr; u32 rem = 0;
        divmodSmall(R, k, rr, rem);
        R = rr;
    }
    q = Q; r = R;
}

inline long long &bzFallbackCount() { static thread_local long long c = 0; return c; }

 
inline void divmodBZ(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    BigInt Q, R;
    divmodBZraw(a, b, Q, R);
    if (!bzFailed()) {
        BigInt chk = add(mul(Q, b), R);
        if (cmpAbs(chk, a) == 0 && cmpAbs(R, b) < 0) { q = Q; r = R; return; }
    }
    bzFallbackCount()++;
    divmodAbs(a, b, q, r);
}

#ifndef GJ_DIVNEWTON_MIN
#define GJ_DIVNEWTON_MIN 2000
#endif

inline BigInt topLimbs(const BigInt &x, int t) {
    int l = BigInt::Priv::L(x);
    if (t >= l) return x;
    if (t <= 0) return BigInt();
    return highLimbs(x, l - t);
}

 
inline BigInt shiftLimbs(const BigInt &x, int k) {
    if (k == 0) return x;
    if (k > 0) return highLimbs(x, k);
    return limbShift(x, -k);
}

inline bool recipApprox(const BigInt &b, int n, int m, BigInt &R) {
    int t0 = (n < 6) ? n : 6;
    BigInt seedR;
    divmodAbs(powBaseLimb(t0 + 2), topLimbs(b, t0), R, seedR);
    if (R.isZero()) return false;
    int k = 3;                                  
    while (k < m) {
        int k2 = 2 * k - 2;                     
        if (k2 > m) k2 = m;
        if (k2 <= k) return false;
        if (k2 < m) {
             
            long long T = 2LL * k2 - 1, P = 1;
            while (P * 2 <= T) P *= 2;
            if (T > P && T - P <= 64) { int alt = (int)(P / 2); if (alt > k) k2 = alt; }
        }
        int tc = (k2 < n) ? k2 : n;
        int s  = tc + 2 * k - k2 - 1;           
        if (s <= 0) return false;
        BigInt prod = mul(topLimbs(b, tc), mulSqr(R));
        BigInt y    = highLimbs(prod, s);
        BigInt tw   = limbShift(R, k2 - k);
        tw = add(tw, tw);
        if (cmpAbs(tw, y) <= 0) return false;
        R = subAbs(tw, y);
        k = k2;
    }
    return true;
}
 
 
inline bool divmodSingle(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    const int n  = BigInt::Priv::L(b);
    const int la = BigInt::Priv::L(a);
    const int need = la - n + 1;
    if (need <= 0) { q = BigInt(); r = a; return true; }
    const int m = need + 12;

    BigInt R;
    if (!recipApprox(b, n, m, R)) return false;

     
    int K = need + 30;
    if (K > la) K = la;
    BigInt ah = topLimbs(a, K);
    BigInt prod = mul(ah, R);
    int D = n + m - 1 - (la - K);         
    if (D < 0) return false;
    BigInt q0 = highLimbs(prod, D);
    if (q0.isZero()) return false;

    BigInt pb = mul(q0, b);
    int g = 0;
    while (cmpAbs(pb, a) > 0 && g < 4) { q0 = sub(q0, one()); pb = subAbs(pb, b); g++; }
    while (g < 16) {
        BigInt pb1 = add(pb, b);
        if (cmpAbs(pb1, a) > 0) break;
        q0 = add(q0, one()); pb = pb1; g++;
    }
    if (cmpAbs(pb, a) > 0) return false;
    BigInt rem = subAbs(a, pb);
    if (cmpAbs(rem, b) >= 0) return false;
    q = q0; r = rem;
    return true;
}

inline bool divmodNewton(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    const int n  = BigInt::Priv::L(b);
    const int la = BigInt::Priv::L(a);
    int need = la - n + 1;
    if (need <= 0) { q = BigInt(); r = a; return true; }
    int m = ((n < need) ? n : need) + 12;

    BigInt R;
    if (!recipApprox(b, n, m, R)) return false;

    q = BigInt();
    BigInt rem;
    int chunks = (la + n - 1) / n;
    for (int c = chunks - 1; c >= 0; c--) {
        BigInt cur = add(limbShift(rem, n), lowLimbs(highLimbs(a, c * n), n));
        if (cmpAbs(cur, b) < 0) { rem = cur; if (c > 0) q = limbShift(q, n); continue; }
        BigInt t  = highLimbs(mul(topLimbs(cur, n + m), R), n + m - 1);
        if (t.isZero()) t = one();
        BigInt pb = mul(t, b);
        int g = 0;
        while (cmpAbs(pb, cur) > 0 && g++ < 6) { t = sub(t, one()); pb = subAbs(pb, b); }
        while (g < 12) {
            BigInt pb1 = add(pb, b);
            if (cmpAbs(pb1, cur) <= 0) { t = add(t, one()); pb = pb1; g++; } else break;
        }
        if (cmpAbs(pb, cur) > 0) return false;
        rem = subAbs(cur, pb);
        if (cmpAbs(rem, b) >= 0) return false;
        q = add(limbShift(q, n), t);
    }
    r = rem;
    return true;
}
inline void divmodFast(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    const int nb = BigInt::Priv::L(b);
    const int na = BigInt::Priv::L(a);
    if (nb >= GJ_DIVNEWTON_MIN && na > nb) {
        if (na <= 2 * nb && divmodSingle(a, b, q, r)) return;
        if (divmodNewton(a, b, q, r)) return;
        divmodAbs(a, b, q, r);
        return;
    }
    if (nb >= GJ_BZ_THRESHOLD && na >= nb + 8) divmodBZ(a, b, q, r);
    else divmodAbs(a, b, q, r);
}

}  

inline BigInt div(const BigInt &a, const BigInt &b) {
    if (b.isZero()) throw std::runtime_error("GJDJF: division by zero");
    if (cmpAbs(a, b) < 0) return BigInt();
    BigInt q, r;
    if (!BigInt::Priv::N(a) && !BigInt::Priv::N(b)) {
        GJ_::divmodFast(a, b, q, r);
        return q;
    }
    BigInt aa = GJ_::absVal(a), bb = GJ_::absVal(b);
    GJ_::divmodFast(aa, bb, q, r);
    BigInt::Priv::N(q) = (BigInt::Priv::N(a) != BigInt::Priv::N(b)) && !q.isZero();
    return q;
}

inline BigInt mod(const BigInt &a, const BigInt &b) {
    if (b.isZero()) throw std::runtime_error("GJDJF: division by zero");
    if (cmpAbs(a, b) < 0) return a;
    BigInt q, r;
    if (!BigInt::Priv::N(a) && !BigInt::Priv::N(b)) {
        GJ_::divmodFast(a, b, q, r);
        return r;
    }
    BigInt aa = GJ_::absVal(a), bb = GJ_::absVal(b);
    GJ_::divmodFast(aa, bb, q, r);
    BigInt::Priv::N(r) = BigInt::Priv::N(a) && !r.isZero();
    return r;
}

inline std::pair<BigInt, BigInt> DivMod(const BigInt &a, const BigInt &b) {
    if (b.isZero()) throw std::runtime_error("GJDJF: division by zero");
    if (cmpAbs(a, b) < 0) {
        BigInt q;
        return std::make_pair(q, a);
    }
    BigInt q, r;
    if (!BigInt::Priv::N(a) && !BigInt::Priv::N(b)) {
        GJ_::divmodFast(a, b, q, r);
        return std::make_pair(q, r);
    }
    if (!BigInt::Priv::N(a)) {
        BigInt bb = GJ_::absVal(b);
        GJ_::divmodFast(a, bb, q, r);
        BigInt::Priv::N(q) = !q.isZero();
        BigInt::Priv::N(r) = false;
        return std::make_pair(q, r);
    }
    BigInt aa = GJ_::absVal(a);
    if (!BigInt::Priv::N(b)) {
        GJ_::divmodFast(aa, b, q, r);
        BigInt::Priv::N(q) = !q.isZero();
        BigInt::Priv::N(r) = !r.isZero();
        return std::make_pair(q, r);
    }
    BigInt bb = GJ_::absVal(b);
    GJ_::divmodFast(aa, bb, q, r);
    BigInt::Priv::N(q) = !q.isZero();
    BigInt::Priv::N(r) = !r.isZero();
    return std::make_pair(q, r);
}

inline bool DivMod(const std::string &a, const std::string &b,
                   std::string &q, std::string &r) {
    try {
        std::pair<BigInt, BigInt> pr = DivMod(BigInt(a), BigInt(b));
        q = pr.first.str();
        r = pr.second.str();
        return true;
    } catch (const std::exception &e) {
        q = r = std::string("ERR: ") + e.what();
        return false;
    }
}

namespace GJ_ {
inline bool toLongLong(const BigInt &x, long long limit, long long &out) {
    if (BigInt::Priv::N(x) || limit < 0) return false;
    u64 v = 0, lim = (u64)limit;
    for (int i = BigInt::Priv::L(x); i >= 1; i--) {
        if (v > lim / (u64)BASE) return false;
        v = v * (u64)BASE + (u64)BigInt::Priv::D(x)[i];
        if (v > lim) return false;
    }
    out = (long long)v;
    return true;
}

inline int bitLengthU64(u64 v) {
    int n = 0;
    while (v) { v >>= 1; n++; }
    return n;
}
}  

inline BigInt pow(const BigInt &base, const BigInt &exp) {
    using namespace GJ_;
    if (BigInt::Priv::N(exp)) throw std::runtime_error("GJDJF: negative exponent");
    if (exp.isZero()) return one();
    if (base.isZero()) return BigInt();
    bool baseNeg = BigInt::Priv::N(base);
    BigInt b = absVal(base);
    if (b.isOne()) return (baseNeg && exp.isOdd()) ? BigInt(-1) : one();

     
    long double lg;
    {
        int sh = 0;
        u64 hi = topDigits(b, std::min(b.digits(), 18), sh);
        lg = log10l((long double)hi) + (long double)sh;
    }
    long double maxExp = (long double)GJ_CAP_DIGITS / (lg > 0 ? lg : 1.0L);
    long long e = 0;
    if (!toLongLong(exp, 4000000000LL, e))
        throw std::runtime_error("GJDJF: exponent too large");
#if !GJ_UNLIMITED_PRECISION
    if ((long double)e > maxExp)
        throw std::overflow_error("GJDJF: power result exceeds CAP digits");
#else
    (void)maxExp;
#endif

     
    unsigned long long ee = (unsigned long long)e;
    int nb = bitLengthU64(ee);
    int W = (b.digits() <= 3 && nb >= 20) ? 9 : 4;
    int nOdd = 1 << (W - 1);
    std::vector<BigInt> odd((size_t)nOdd);
    odd[0] = b;
    BigInt b2 = mulSqr(b);
    for (int k = 1; k < nOdd; k++) odd[(size_t)k] = mul(odd[(size_t)(k - 1)], b2);

    BigInt ans = one();
    int i = nb - 1;
    while (i >= 0) {
        if (!((ee >> i) & 1ULL)) { ans = mulSqr(ans); i--; continue; }
        int l = i - 3; if (l < 0) l = 0;
        while (!((ee >> l) & 1ULL)) l++;
        unsigned long long w = (ee >> l) & ((1ULL << (i - l + 1)) - 1ULL);
        for (int k = 0; k < i - l + 1; k++) ans = mulSqr(ans);
        ans = mul(ans, odd[(w - 1) / 2]);
        i = l - 1;
    }
    BigInt::Priv::N(ans) = baseNeg && exp.isOdd() && !ans.isZero();
    return ans;
}

inline std::ostream &operator<<(std::ostream &os, const BigInt &x) {
    os << x.str(); return os;
}

inline std::istream &operator>>(std::istream &is, BigInt &x) {
    std::string s;
    if (!(is >> s)) return is;                   
    BigInt t;
    try {
        t = BigInt(s);
    } catch (...) {
        is.setstate(std::ios::failbit);
        return is;
    }
    x = t;
    return is;
}

namespace GJ_ {
inline std::string wrap2(const std::string &a, const std::string &b,
                         BigInt (*fn)(const BigInt &, const BigInt &)) {
    try { BigInt x(a), y(b); return fn(x, y).str(); }
    catch (const std::exception &e) { return std::string("ERR: ") + e.what(); }
}
}  

inline std::string Plu(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, add); }
inline std::string Sub(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, sub); }
inline std::string Mul(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, mul); }
inline std::string Div(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, div); }
inline std::string Mod(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, mod); }
inline std::string Pow(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, pow); }

inline std::string jia(const std::string &a, const std::string &b) { return Plu(a, b); }
inline std::string jian(const std::string &a, const std::string &b) { return Sub(a, b); }
inline std::string cheng(const std::string &a, const std::string &b) { return Mul(a, b); }
inline std::string chu(const std::string &a, const std::string &b) { return Div(a, b); }
inline std::string quyu(const std::string &a, const std::string &b) { return Mod(a, b); }
inline std::string chengfang(const std::string &a, const std::string &b) { return Pow(a, b); }
inline std::string chengfang1(const std::string &a, const std::string &b) { return Pow(a, b); }

inline BigInt jia(const BigInt &a, const BigInt &b) { return add(a, b); }
inline BigInt jian(const BigInt &a, const BigInt &b) { return sub(a, b); }
inline BigInt cheng(const BigInt &a, const BigInt &b) { return mul(a, b); }
inline BigInt chu(const BigInt &a, const BigInt &b) { return div(a, b); }
inline BigInt quyu(const BigInt &a, const BigInt &b) { return mod(a, b); }
inline BigInt chengfang(const BigInt &a, const BigInt &b) { return pow(a, b); }
inline BigInt chengfang1(const BigInt &a, const BigInt &b) { return pow(a, b); }

#if GJ_ENABLE_EXTENDED

namespace GJ_ {

 
inline u64 mulMod64(u64 a, u64 b, u64 m) {
    if (m == 0) return 0;
    a %= m; b %= m;
    u64 res = 0;
    while (b) {
        if (b & 1) { res += a; if (res >= m) res -= m; }
        a <<= 1; if (a >= m) a -= m;
        b >>= 1;
    }
    return res;
}
inline u64 powMod64(u64 a, u64 e, u64 m) {
    if (m == 0) return 0;
    u64 r = 1 % m;
    a %= m;
    while (e) {
        if (e & 1) r = mulMod64(r, a, m);
        a = mulMod64(a, a, m);
        e >>= 1;
    }
    return r;
}
inline u64 gcdU64(u64 a, u64 b) {
    while (b) { u64 t = a % b; a = b; b = t; }
    return a;
}

inline BigInt mulModNT(const BigInt &a, const BigInt &b, const BigInt &m) {
    return mod(mul(a, b), m);
}

}  

namespace GJ_RAW {

typedef unsigned long long u64;
typedef unsigned __int128  u128;

static const u64 B9 = 1000000000ULL;

 
inline void fromBig(const BigInt &x, std::vector<u64> &out) {
    out.clear();
    int L = BigInt::Priv::L(x);
    for (int i = L; i >= 1; i--) {
        u64 carry = (u64)BigInt::Priv::D(x)[(std::size_t)i];
        for (std::size_t j = 0; j < out.size(); j++) {
            u128 cur = (u128)out[j] * B9 + carry;
            out[j] = (u64)cur;
            carry = (u64)(cur >> 64);
        }
        if (carry) out.push_back(carry);
    }
    while (out.size() > 1 && out.back() == 0) out.pop_back();
    if (out.empty()) out.push_back(0);
}

 
inline BigInt toBig(std::vector<u64> v) {
    using namespace GJ_;
    u32vec digit;
    while (!(v.size() == 1 && v[0] == 0)) {
        u64 rem = 0;
        for (int i = (int)v.size() - 1; i >= 0; i--) {
            u128 cur = ((u128)rem << 64) | (u128)v[(std::size_t)i];
            v[(std::size_t)i] = (u64)(cur / B9);
            rem = (u64)(cur % B9);
        }
        digit.push_back((unsigned int)rem);
        while (v.size() > 1 && v.back() == 0) v.pop_back();
    }
    BigInt r;
    u32vec &D = BigInt::Priv::D(r);
    D.assign(digit.size() + 2, 0);
    for (std::size_t i = 0; i < digit.size(); i++) D[i + 1] = digit[i];
    BigInt::Priv::L(r) = digit.empty() ? 1 : (int)digit.size();
    trim(r);
    return r;
}

inline int cmpRaw(const std::vector<u64> &a, const std::vector<u64> &b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (int i = (int)a.size() - 1; i >= 0; i--)
        if (a[(std::size_t)i] != b[(std::size_t)i])
            return a[(std::size_t)i] < b[(std::size_t)i] ? -1 : 1;
    return 0;
}

 
inline void subRaw(std::vector<u64> &a, const std::vector<u64> &b) {
    u64 borrow = 0;
    for (std::size_t i = 0; i < a.size(); i++) {
        u64 bi = (i < b.size()) ? b[i] : 0;
        u128 cur = (u128)a[i] - (u128)bi - (u128)borrow;
        a[i] = (u64)cur;
        borrow = (u64)((cur >> 64) & 1);
    }
    while (a.size() > 1 && a.back() == 0) a.pop_back();
}

inline std::vector<u64> mulRaw(const std::vector<u64> &a, const std::vector<u64> &b) {
    if ((a.size() == 1 && a[0] == 0) || (b.size() == 1 && b[0] == 0))
        return std::vector<u64>(1, 0);
    std::vector<u64> r(a.size() + b.size(), 0);
    for (std::size_t i = 0; i < a.size(); i++) {
        u64 carry = 0, ai = a[i];
        for (std::size_t j = 0; j < b.size(); j++) {
            u128 cur = (u128)ai * b[j] + r[i + j] + carry;
            r[i + j] = (u64)cur;
            carry = (u64)(cur >> 64);
        }
        r[i + b.size()] = carry;
    }
    while (r.size() > 1 && r.back() == 0) r.pop_back();
    return r;
}

 
inline u64 negInvMod2_64(u64 m0) {
    u64 x = 1;
    for (int i = 0; i < 6; i++) x *= 2 - m0 * x;
    return (u64)(0 - x);
}

namespace GJ_MPN {

const int KARA_TH = 24;

inline void zero_n(u64 *r, int n) { for (int i = 0; i < n; i++) r[i] = 0; }
inline void copy_n(u64 *r, const u64 *a, int n) { for (int i = 0; i < n; i++) r[i] = a[i]; }

inline int cmp_n(const u64 *a, const u64 *b, int n) {
    for (int i = n - 1; i >= 0; i--)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

inline u64 add_n(u64 *r, const u64 *a, const u64 *b, int n) {
    unsigned long long c = 0;
    for (int i = 0; i < n; i++) {
        u128 s = (u128)a[i] + b[i] + c;
        r[i] = (u64)s;
        c = (u64)(s >> 64);
    }
    return c;
}

inline u64 sub_n(u64 *r, const u64 *a, const u64 *b, int n) {
    u64 br = 0;
    for (int i = 0; i < n; i++) {
        u128 d = (u128)a[i] - b[i] - br;
        r[i] = (u64)d;
        br = (u64)((d >> 64) & 1);
    }
    return br;
}

 
inline void add_into(u64 *dst, int dn, int off, const u64 *src, int len) {
    unsigned long long c = 0;
    for (int i = 0; i < len; i++) {
        u128 s = (u128)dst[off + i] + src[i] + c;
        dst[off + i] = (u64)s;
        c = (u64)(s >> 64);
    }
    int k = off + len;
    while (c && k < dn) {
        u128 s = (u128)dst[k] + c;
        dst[k] = (u64)s;
        c = (u64)(s >> 64);
        k++;
    }
}

 
inline void sub_from(u64 *dst, int dn, const u64 *src, int off, int len) {
    u64 br = 0;
    for (int i = 0; i < len; i++) {
        u64 sv = src[off + i];
        u64 dv = dst[i];
        u64 d1 = dv - sv;
        u64 b1 = (dv < sv) ? 1ULL : 0ULL;
        u64 d2 = d1 - br;
        u64 b2 = (d1 < br) ? 1ULL : 0ULL;
        dst[i] = d2;
        br = b1 | b2;
    }
    int k = len;
    while (br && k < dn) {
        u64 dv = dst[k];
        dst[k] = dv - br;
        br = (dv < br) ? 1ULL : 0ULL;
        k++;
    }
}

 
inline u64 mul_1(u64 *r, const u64 *a, u64 b, int n) {
    unsigned long long c = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        u128 p0 = (u128)a[i] * b + c;         r[i]     = (u64)p0; c = (u64)(p0 >> 64);
        u128 p1 = (u128)a[i + 1] * b + c;     r[i + 1] = (u64)p1; c = (u64)(p1 >> 64);
        u128 p2 = (u128)a[i + 2] * b + c;     r[i + 2] = (u64)p2; c = (u64)(p2 >> 64);
        u128 p3 = (u128)a[i + 3] * b + c;     r[i + 3] = (u64)p3; c = (u64)(p3 >> 64);
    }
    for (; i < n; i++) {
        u128 p = (u128)a[i] * b + c;
        r[i] = (u64)p;
        c = (u64)(p >> 64);
    }
    return c;
}

 
inline u64 addmul_1(u64 *r, const u64 *a, u64 b, int n) {
    unsigned long long c = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        u128 p0 = (u128)a[i] * b + r[i] + c;          r[i]     = (u64)p0; c = (u64)(p0 >> 64);
        u128 p1 = (u128)a[i + 1] * b + r[i + 1] + c;  r[i + 1] = (u64)p1; c = (u64)(p1 >> 64);
        u128 p2 = (u128)a[i + 2] * b + r[i + 2] + c;  r[i + 2] = (u64)p2; c = (u64)(p2 >> 64);
        u128 p3 = (u128)a[i + 3] * b + r[i + 3] + c;  r[i + 3] = (u64)p3; c = (u64)(p3 >> 64);
    }
    for (; i < n; i++) {
        u128 p = (u128)a[i] * b + r[i] + c;
        r[i] = (u64)p;
        c = (u64)(p >> 64);
    }
    return c;
}

 
inline u64 submul_1(u64 *r, const u64 *a, u64 b, int n) {
    u64 br = 0;
    for (int i = 0; i < n; i++) {
        u128 p = (u128)a[i] * b + br;
        u64 lo = (u64)p, hi = (u64)(p >> 64);
        u64 rv = r[i];
        r[i] = rv - lo;
        br = hi + ((rv < lo) ? 1ULL : 0ULL);
    }
    return br;
}

 
inline void mul_basecase(u64 *r, const u64 *a, int n, const u64 *b, int m) {
    u64 c = mul_1(r, a, b[0], n);
    r[n] = c;
    for (int j = 1; j < m; j++) {
        c = addmul_1(r + j, a, b[j], n);
        r[j + n] = c;
    }
}

inline void sqr_basecase(u64 *r, const u64 *a, int n) {
    zero_n(r, 2 * n);
    for (int i = 0; i < n; i++) {
        u64 ai = a[i];
        u128 p = (u128)ai * ai;
        u64 plo = (u64)p, phi = (u64)(p >> 64);
        int k0 = 2 * i;
        u64 old = r[k0];
        r[k0] = old + plo;
        u64 cy = (r[k0] < old) ? 1ULL : 0ULL;
        u128 s1 = (u128)r[k0 + 1] + phi + cy;
        r[k0 + 1] = (u64)s1;
        cy = (u64)(s1 >> 64);
        int kk = k0 + 2;
        while (cy) {
            u128 s2 = (u128)r[kk] + cy;
            r[kk] = (u64)s2;
            cy = (u64)(s2 >> 64);
            kk++;
        }
        if (i + 1 < n) {
            int cnt = n - i - 1;
            u64 lo2 = ai << 1;
            u64 hi2 = ai >> 63;
            u64 c1 = addmul_1(r + (2 * i + 1), a + (i + 1), lo2, cnt);
            int kp = 2 * i + 1 + cnt;
            while (c1) {
                u128 s3 = (u128)r[kp] + c1;
                r[kp] = (u64)s3;
                c1 = (u64)(s3 >> 64);
                kp++;
            }
            if (hi2) {
                u64 c2 = addmul_1(r + (2 * i + 2), a + (i + 1), 1ULL, cnt);
                kp = 2 * i + 2 + cnt;
                while (c2) {
                    u128 s4 = (u128)r[kp] + c2;
                    r[kp] = (u64)s4;
                    c2 = (u64)(s4 >> 64);
                    kp++;
                }
            }
        }
    }
}
inline void kara_impl(u64 *r, const u64 *a, const u64 *b, int n, u64 *ws);

 
inline void mul(u64 *r, const u64 *a, int n, const u64 *b, int m, u64 *ws) {
    if (n == m && n >= KARA_TH) {
        if ((n & 1) == 0) { kara_impl(r, a, b, n, ws); return; }
        if (n <= 512) {
            int pn = n + 1;
            while (pn & 3) pn++;
            u64 aa[520], bb[520], rr[1040];
            for (int i = 0; i < n; i++) { aa[i] = a[i]; bb[i] = b[i]; }
            for (int i = n; i < pn; i++) { aa[i] = 0; bb[i] = 0; }
            kara_impl(rr, aa, bb, pn, ws);
            for (int i = 0; i < 2 * n; i++) r[i] = rr[i];
            return;
        }
    }
    if (n >= m) mul_basecase(r, a, n, b, m);
    else mul_basecase(r, b, m, a, n);
}

inline void sqr(u64 *r, const u64 *a, int n, u64 *ws) {
    if (n < 4) { sqr_basecase(r, a, n); return; }
    mul(r, a, n, a, n, ws);
}

 
inline void kara_impl(u64 *r, const u64 *a, const u64 *b, int n, u64 *ws) {
    if (n < KARA_TH || (n & 1)) { mul_basecase(r, a, n, b, n); return; }
    const int h = n / 2;
    u64 *sa = ws;                      
    u64 *sb = ws + (h + 1);            
    u64 *z1 = ws + 2 * (h + 1);        
    u64 *sub = z1 + (2 * h + 2);       
    zero_n(r, 2 * n);
    mul(r, a, h, b, h, sub);                       
    mul(r + 2 * h, a + h, h, b + h, h, sub);       

    u64 ca = 0, cb = 0;
    for (int i = 0; i < h; i++) {
        u128 s = (u128)a[i] + a[h + i] + ca;
        sa[i] = (u64)s; ca = (u64)(s >> 64);
    }
    sa[h] = ca;
    for (int i = 0; i < h; i++) {
        u128 s = (u128)b[i] + b[h + i] + cb;
        sb[i] = (u64)s; cb = (u64)(s >> 64);
    }
    sb[h] = cb;

    zero_n(z1, 2 * h + 2);
    mul(z1, sa, h + 1, sb, h + 1, sub);            
    sub_from(z1, 2 * h + 2, r, 0, 2 * h);          
    sub_from(z1, 2 * h + 2, r, 2 * h, 2 * h);      
    add_into(r, 4 * h, h, z1, 2 * h + 2);          
}

 
inline void redc(u64 *t, const u64 *m, int n, u64 m0inv) {
    for (int i = 0; i < n; i++) {
        u64 u = t[i] * m0inv;
        u64 c = addmul_1(t + i, m, u, n);
        int k = i + n;
        u128 s = (u128)t[k] + c;
        t[k] = (u64)s;
        u64 cy = (u64)(s >> 64);
        while (cy) {
            k++;
            u128 s2 = (u128)t[k] + cy;
            t[k] = (u64)s2;
            cy = (u64)(s2 >> 64);
        }
    }
}

}  

 
inline void montMulFast(const u64 *a, const u64 *b, u64 *t, const u64 *m, int n, u64 m0inv,
                        u64 *ws = 0) {
    std::vector<u64> autoWs;
    if (!ws) {
        autoWs.assign((std::size_t)(8 * n + 256), 0);
        ws = &autoWs[0];
    }
    GJ_MPN::zero_n(t, 2 * n + 4);
    GJ_MPN::mul(t, a, n, b, n, ws);           
    GJ_MPN::redc(t, m, n, m0inv);
    u64 hi = t[2 * n];                        
    for (int i = 0; i < n; i++) t[i] = t[n + i];
    bool ge = (hi != 0);
    if (!ge) {
        ge = true;
        for (int i = n - 1; i >= 0; i--) {
            if (t[i] != m[i]) { ge = (t[i] > m[i]); break; }
        }
    }
    if (ge) GJ_MPN::sub_n(t, t, m, n);
}

 
inline void montMul(const u64 *a, const u64 *b, std::vector<u64> &t,
                    const u64 *m, int n, u64 m0inv) {
    std::vector<u64> buf((std::size_t)(2 * n + 4), 0);
    std::vector<u64> ws((std::size_t)(8 * n + 256), 0);
    montMulFast(a, b, &buf[0], m, n, m0inv);
    t.assign((std::size_t)n, 0);
    for (int i = 0; i < n; i++) t[(std::size_t)i] = buf[(std::size_t)i];
    while (t.size() > 1 && t.back() == 0) t.pop_back();
}

 
inline std::vector<u64> pow2Mod(int bits, const std::vector<u64> &m) {
    if (m.size() == 1 && m[0] <= 1) return std::vector<u64>(1, 0);
    const int n = (int)m.size();
    std::vector<u64> r(1, 1);
    for (int i = 0; i < bits; i++) {
         
        u64 carry = 0;
        for (std::size_t j = 0; j < r.size(); j++) {
            u64 nx = r[j] << 1;
            u64 cb = r[j] >> 63;    
            r[j] = nx | carry;
            carry = cb;
        }
        if (carry) r.push_back(carry);
        while (r.size() > 1 && r.back() == 0) r.pop_back();
         
        bool need = false;
        if ((int)r.size() > n) need = true;
        else {
            need = true;
            for (int j = n - 1; j >= 0; j--) {
                u64 rv = (j < (int)r.size()) ? r[(std::size_t)j] : 0;
                if (rv != m[(std::size_t)j]) { need = rv > m[(std::size_t)j]; break; }
            }
        }
        if (need) {
             
            u64 borrow = 0;
            for (int j = 0; j < n; j++) {
                u64 av = (j < (int)r.size()) ? r[(std::size_t)j] : 0;
                u64 sub = m[(std::size_t)j];
                u64 d1 = av - sub;
                u64 b1 = (av < sub) ? 1ULL : 0ULL;
                u64 d2 = d1 - borrow;
                u64 b2 = (d1 < borrow) ? 1ULL : 0ULL;
                r[(std::size_t)j] = d2;
                borrow = b1 | b2;
            }
            if ((int)r.size() > n) r[(std::size_t)n] -= borrow;
            while (r.size() > 1 && r.back() == 0) r.pop_back();
        }
    }
    return r;
}

inline bool rawPowMod(const BigInt &base, const BigInt &exp, const BigInt &m, BigInt &out) {
    using namespace GJ_;
    if (m.isZero() || BigInt::Priv::N(m)) return false;
    if (BigInt::Priv::N(exp)) return false;

    std::vector<u64> M, A;
    fromBig(m, M);
    fromBig(base, A);
    if ((M[0] & 1ULL) == 0) {
        int k = 0; u64 w0 = M[0];
        while (k < 63 && (((w0 >> k) & 1ULL) == 0)) k++;
        if (k >= 63) return false;
        std::vector<u64> Mo = M;
        if (k) {
            for (int j = 0; j < (int)Mo.size(); j++) {
                u64 hi = (j + 1 < (int)Mo.size()) ? Mo[j + 1] : 0;
                Mo[j] = (Mo[j] >> k) | (hi << (64 - k));
            }
        }
        while (Mo.size() > 1 && Mo.back() == 0) Mo.pop_back();
        BigInt oddB = toBig(Mo);
        BigInt bb = base;
        while (cmp(bb, oddB) >= 0) bb = sub(bb, oddB);
        BigInt xo;
        if (!rawPowMod(bb, exp, oddB, xo)) return false;
        const u64 mask = (1ULL << k) - 1ULL;
        std::vector<u64> E;
        fromBig(exp, E);
        u64 b = A[0] & mask, r2 = 1ULL & mask;
        for (size_t j = 0; j < E.size(); j++) {
            u64 w = E[j];
            for (int bit = 0; bit < 64; bit++) {
                if ((w >> bit) & 1ULL) r2 = (u64)(((u128)r2 * b) & mask);
                b = (u64)(((u128)b * b) & mask);
            }
        }
        u64 xml = 0;
        for (int j = BigInt::Priv::L(xo); j >= 0; j--)
            xml = (u64)(((u128)xml * (u64)BASE + BigInt::Priv::D(xo)[j]) & mask);
        u64 inv = 1;
        for (int it = 0; it < 6; it++) inv = (inv * (2ULL - Mo[0] * inv)) & mask;
        u64 tt = (u64)(((u128)((r2 - xml) & mask) * inv) & mask);
        out = add(xo, mulSmall(oddB, (i64)tt));
        return true;
    }
    if (cmpRaw(A, M) >= 0) return false;
    int n = (int)M.size();

    u64 m0inv = negInvMod2_64(M[0]);
    std::vector<u64> Rm2 = pow2Mod(128 * n, M);
    Rm2.resize((std::size_t)n, 0);
    A.resize((std::size_t)n, 0);

    std::vector<u64> E;
    fromBig(exp, E);
    int ebits = (int)(E.size() * 64);
    while (ebits > 0) {
        int w = (ebits - 1) / 64, b = (ebits - 1) % 64;
        if ((E[(std::size_t)w] >> b) & 1ULL) break;
        ebits--;
    }
    if (ebits == 0) { out = BigInt(1) % m; return true; }

    const int W = 7;                       
    const int TS = 1 << (W - 1);            
    std::vector<u64> tab((std::size_t)TS * (std::size_t)n, 0);
    std::vector<u64> buf((std::size_t)(2 * n + 4), 0);
    std::vector<u64> ws((std::size_t)(8 * n + 256), 0);
    std::vector<u64> cur((std::size_t)n, 0), t0sq((std::size_t)n, 0), oneM((std::size_t)n, 0);

     
    montMulFast(&A[0], &Rm2[0], &buf[0], &M[0], n, m0inv, &ws[0]);
    for (int i = 0; i < n; i++) tab[(std::size_t)i] = buf[i];               
    montMulFast(&tab[0], &tab[0], &buf[0], &M[0], n, m0inv, &ws[0]);
    for (int i = 0; i < n; i++) t0sq[(std::size_t)i] = buf[i];              
    for (int k = 1; k < TS; k++) {
        montMulFast(&tab[(std::size_t)(k - 1) * n], &t0sq[0], &buf[0], &M[0], n, m0inv, &ws[0]);
        for (int i = 0; i < n; i++) tab[(std::size_t)k * n + i] = buf[i];
    }
    oneM[0] = 1;    

    bool started = false;
    int i = ebits - 1;
    while (i >= 0) {
        if (!(((E[(std::size_t)(i / 64)] >> (i % 64)) & 1ULL))) {
            if (started) {
                montMulFast(&cur[0], &cur[0], &buf[0], &M[0], n, m0inv, &ws[0]);
                for (int k = 0; k < n; k++) cur[(std::size_t)k] = buf[k];
            }
            i--;
            continue;
        }
        int l = i - W + 1;
        if (l < 0) l = 0;
        while (!(((E[(std::size_t)(l / 64)] >> (l % 64)) & 1ULL))) l++;
        int val = 0;
        for (int k = i; k >= l; k--) val = (val << 1) | (int)((E[(std::size_t)(k / 64)] >> (k % 64)) & 1ULL);
        int len = i - l + 1;
        if (started) {
            for (int k = 0; k < len; k++) {
                montMulFast(&cur[0], &cur[0], &buf[0], &M[0], n, m0inv, &ws[0]);
                for (int kk = 0; kk < n; kk++) cur[(std::size_t)kk] = buf[kk];
            }
        }
        const u64 *tp = &tab[(std::size_t)((val - 1) / 2) * n];
        if (!started) {
            for (int k = 0; k < n; k++) cur[(std::size_t)k] = tp[k];
            started = true;
        } else {
            montMulFast(&cur[0], tp, &buf[0], &M[0], n, m0inv, &ws[0]);
            for (int k = 0; k < n; k++) cur[(std::size_t)k] = buf[k];
        }
        i = l - 1;
    }

    montMulFast(&cur[0], &oneM[0], &buf[0], &M[0], n, m0inv, &ws[0]);
    std::vector<u64> res(&buf[0], &buf[0] + n);
    out = toBig(res);
    return true;
}

}  

inline BigInt powMod(BigInt base, BigInt exp, const BigInt &m) {
    using namespace GJ_;
    if (m.isZero()) throw std::runtime_error("GJDJF: modulus is zero");
    if (BigInt::Priv::N(exp)) throw std::runtime_error("GJDJF: negative exponent in powMod");
    bool mneg = BigInt::Priv::N(m);
    BigInt mm = absVal(m);
    if (mm.isOne()) return BigInt();
    base = mod(base, mm);
    if (BigInt::Priv::N(base)) base = add(base, mm);
    if (exp.isZero()) return one();

    {    
        u64 ub = 0, um = 0, ue = 0;
        if (fitsU64(base, ub) && fitsU64(mm, um) && fitsU64(exp, ue)) {
            return BigInt((long long)powMod64(ub, ue, um));
        }
    }

    {    
        BigInt ro;
        if (GJ_RAW::rawPowMod(base, exp, mm, ro)) return ro;
    }

    std::vector<unsigned char> bits;
    bits.reserve((std::size_t)exp.digits() * 4);
    {
        BigInt e = exp;
        while (!e.isZero()) {
            u32 rem = 0; BigInt q;
            divmodSmall(e, 2u, q, rem);
            bits.push_back((unsigned char)rem);
            e = q;
        }
    }

    BigInt odd[8];
    odd[0] = base;
    BigInt b2 = mod(mulSqr(base), mm);
    for (int k = 1; k < 8; k++) odd[k] = mod(mul(odd[k - 1], b2), mm);

    BigInt ans = one();
    int i = (int)bits.size() - 1;
    while (i >= 0) {
        if (!bits[(std::size_t)i]) { ans = mod(mulSqr(ans), mm); i--; continue; }
        int l = i - 3; if (l < 0) l = 0;
        while (!bits[(std::size_t)l]) l++;
        int wv = 0;
        for (int k = i; k >= l; k--) wv = (wv << 1) | (int)bits[(std::size_t)k];
        for (int k = 0; k < i - l + 1; k++) ans = mod(mulSqr(ans), mm);
        ans = mod(mul(ans, odd[(wv - 1) / 2]), mm);
        i = l - 1;
    }
    (void)mneg;
    return ans;
}

inline BigInt PowMod(const BigInt &a, const BigInt &e, const BigInt &m) {
    return powMod(a, e, m);
}

inline long long ModPow(long long a, long long e, long long m) {
    if (m <= 0) throw std::invalid_argument("GJDJF: modulus must be positive");
    if (e < 0)  throw std::invalid_argument("GJDJF: exponent must not be negative");
    long long b = a % m;
    if (b < 0) b += m;
    return (long long)GJ_::powMod64((GJ_::u64)b, (GJ_::u64)e, (GJ_::u64)m);
}

inline std::string ModPow(const std::string &a, const std::string &e, const std::string &m) {
    try {
        BigInt base(a), exp(e), modu(m);
        if (modu.isZero()) return std::string("ERR: modulus is zero");
        if (BigInt::Priv::N(modu))      return std::string("ERR: modulus must be positive");
        if (BigInt::Priv::N(exp))       return std::string("ERR: exponent must not be negative");
        return powMod(base, exp, modu).str();
    } catch (const std::exception &ex) { return std::string("ERR: ") + ex.what(); }
}

namespace GJ_ {

 
inline int jacobiSymbol(BigInt a, BigInt n) {
    if (!n.isOdd()) return 0;
    a = mod(a, n);
    if (BigInt::Priv::N(a)) a = add(a, n);
    int res = 1;
    while (!a.isZero()) {
        while (!a.isOdd()) {                        
            BigInt q; u32 rem = 0;
            divmodSmall(a, 2u, q, rem);
            a = q;
             
            u32 n8 = BigInt::Priv::D(n)[1] % 8u;
            if (n8 == 3u || n8 == 5u) res = -res;
        }
        BigInt t = a; a = n; n = t;                 
         
        if ((BigInt::Priv::D(a)[1] % 4u == 3u) && (BigInt::Priv::D(n)[1] % 4u == 3u)) res = -res;
        a = mod(a, n);
        if (BigInt::Priv::N(a)) a = add(a, n);
    }
    return n.isOne() ? res : 0;
}

 
inline BigInt normMod(const BigInt &x, const BigInt &n) {
    BigInt r = mod(x, n);
    if (BigInt::Priv::N(r)) r = add(r, n);
    return r;
}

 
inline BigInt halfMod(const BigInt &x, const BigInt &n) {
    BigInt t = x;
    if (t.isOdd()) t = add(t, n);                   
    BigInt q; u32 rem = 0;
    divmodSmall(t, 2u, q, rem);
    return q;
}

inline bool strongLucas(const BigInt &n) {
     
    BigInt Dabs(5);
    int sign = 1;                                   
    BigInt D;
    for (int tries = 0; ; tries++) {
        BigInt Dv = (sign > 0) ? Dabs : sub(BigInt(), Dabs);
        int j = jacobiSymbol(Dv, n);
        if (j == 0) return cmpAbs(Dabs, n) == 0;    
        if (j == -1) { D = Dv; break; }
        Dabs = add(Dabs, two());
        sign = -sign;
        if (tries >= 63) {
             
            BigInt r = Isqrt(n);
            return !(cmp(mulSqr(r), n) == 0);
        }
    }

    BigInt Q = div(sub(one(), D), BigInt(4));       
    BigInt Qm = normMod(Q, n);
    BigInt Dm = normMod(D, n);

     
    BigInt dd = add(n, one());
    int s = 0;
    while (!dd.isOdd()) {
        BigInt q; u32 rem = 0;
        divmodSmall(dd, 2u, q, rem);
        dd = q; s++;
    }
    if (s == 0) return false;                       

    std::vector<unsigned char> bits;                
    {
        BigInt t = dd;
        while (!t.isZero()) {
            BigInt q; u32 rem = 0;
            divmodSmall(t, 2u, q, rem);
            bits.push_back((unsigned char)rem);
            t = q;
        }
    }
    if (bits.empty()) return false;

     
    BigInt U = one(), V = one(), Qk = Qm;           
    for (int i = (int)bits.size() - 2; i >= 0; i--) {
        BigInt U2  = normMod(mul(U, V), n);                         
        BigInt V2  = normMod(sub(mulSqr(V), mul(two(), Qk)), n);    
        BigInt Qk2 = normMod(mulSqr(Qk), n);                        
        U = U2; V = V2; Qk = Qk2;
        if (bits[(std::size_t)i]) {
            BigInt Un = halfMod(normMod(add(U, V), n), n);               
            BigInt Vn = halfMod(normMod(add(mul(Dm, U), V), n), n);      
            U = Un; V = Vn;
            Qk = normMod(mul(Qk, Q), n);                                 
        }
    }

     
    if (U.isZero() || V.isZero()) return true;
    for (int r = 1; r < s; r++) {
        V  = normMod(sub(mulSqr(V), mul(two(), Qk)), n);
        Qk = normMod(mulSqr(Qk), n);
        if (V.isZero()) return true;
    }
    return false;
}

}  

inline bool IsPrime(long long v) {
    using namespace GJ_;
    if (v < 2) return false;
    u64 n = (u64)v;
    static const unsigned int tiny[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (int i = 0; i < 12; i++) {
        if (n % tiny[i] == 0) return n == tiny[i];
    }
    u64 d = n - 1;
    int s = 0;
    while ((d & 1) == 0) { d >>= 1; s++; }
    for (int i = 0; i < 12; i++) {
        u64 a = tiny[i] % n;
        if (a == 0) continue;
        u64 x = powMod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool ok = false;
        for (int r = 1; r < s; r++) {
            x = mulMod64(x, x, n);
            if (x == n - 1) { ok = true; break; }
        }
        if (!ok) return false;
    }
    return true;
}

inline bool IsPrime(const BigInt &n) {
    using namespace GJ_;
    if (BigInt::Priv::N(n)) return false;
    if (BigInt::Priv::L(n) <= 2) {
        u64 v = 0;
        if (fitsU64(n, v)) return IsPrime((long long)v);
    }
    static const u32 tiny[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (int i = 0; i < 12; i++) {
        u32 rem = 0; BigInt q;
        divmodSmall(n, tiny[i], q, rem);
        if (rem == 0) return false;
    }
    BigInt nm1 = sub(n, one());
    BigInt d = nm1;
    int s = 0;
    while (!d.isOdd()) {
        u32 rem = 0; BigInt q;
        divmodSmall(d, 2u, q, rem);
        d = q; s++;
    }
    for (int i = 0; i < 12; i++) {
        BigInt x = powMod(BigInt((long long)tiny[i]), d, n);
        if (x.isOne() || cmp(x, nm1) == 0) continue;
        bool ok = false;
        for (int r = 1; r < s; r++) {
            x = mod(mulSqr(x), n);
            if (cmp(x, nm1) == 0) { ok = true; break; }
        }
        if (!ok) return false;
    }
     
     
    if (n.digits() <= 23) return true;
    return strongLucas(n);
}

inline bool IsPrime(const std::string &s) {
    try { return IsPrime(BigInt(s)); }
    catch (...) { return false; }
}

inline BigInt egcdClassic(const BigInt &a, const BigInt &b, BigInt &x, BigInt &y) {
    using namespace GJ_;
    if (b.isZero()) { x = one(); y = BigInt(); return a; }
    BigInt x1, y1;
    std::pair<BigInt, BigInt> dm = DivMod(a, b);
    BigInt g = egcdClassic(b, dm.second, x1, y1);
    x = y1;
    y = sub(x1, mul(dm.first, y1));
    return g;
}

// ��չŷ����ã����� gcd������������ a*x + b*y = gcd �� x��y��
inline BigInt Egcd(const BigInt &a, const BigInt &b, BigInt &x, BigInt &y);
inline bool ModInverse(const BigInt &a, const BigInt &m, BigInt &inv) {
    using namespace GJ_;
    if (m.isZero() || cmpAbs(m, one()) == 0) return false;
    BigInt x, y;
    BigInt aa = a;
    if (cmpAbs(a, m) >= 0) aa = DivMod(a, m).second;
    BigInt g = Egcd(aa, m, x, y);
    if (cmpAbs(g, one()) != 0) return false;
    if (cmpAbs(x, m) >= 0) x = DivMod(x, m).second;
    if (BigInt::Priv::N(x)) {
        inv = add(x, m);
    } else {
        inv = x;
    }
    return true;
}

inline BigInt mulModNT(const BigInt &a, const BigInt &b, const BigInt &m) {
    using namespace GJ_;
    return DivMod(mul(a, b), m).second;
}

inline bool isEvenInt(const BigInt &x) {
    using namespace GJ_;
    if (x.isZero()) return true;
    return (BigInt::Priv::D(x)[1] & 1u) == 0;
}

 
inline const std::vector<unsigned> &smallTrialPrimes() {
    static std::vector<unsigned> sp;
    if (sp.empty()) {
        const int LIM = 2000;
        std::vector<unsigned char> cp(LIM + 1, 0);
        for (int i = 2; i <= LIM; i++) if (!cp[i]) {
            sp.push_back((unsigned)i);
            if ((long long)i * i <= LIM) for (int j = i * i; j <= LIM; j += i) cp[j] = 1;
        }
    }
    return sp;
}

inline bool mrPassWithBase(const BigInt &n, const BigInt &nm1, const BigInt &d, int s, const BigInt &a) {
    using namespace GJ_;
    BigInt x = powMod(a, d, n);
    if (cmpAbs(x, one()) == 0 || cmpAbs(x, nm1) == 0) return true;
    for (int j = 1; j < s; j++) {
        x = DivMod(mul(x, x), n).second;
        if (cmpAbs(x, nm1) == 0) return true;
    }
    return false;
}
inline bool IsProbablePrime(const BigInt &n, int rounds = 12, bool preSived = false) {
    using namespace GJ_;
    if (BigInt::Priv::N(n) || n.isZero()) return false;
    if (cmpAbs(n, one()) == 0) return false;
    if (cmpAbs(n, two()) == 0 || cmpAbs(n, BigInt(3)) == 0) return true;
    if (isEvenInt(n)) return false;
    if (!preSived) {
        const std::vector<unsigned> &sp = smallTrialPrimes();
        for (size_t i = 1; i < sp.size(); i++) {
            BigInt q; u32 r = 0;
            divmodSmall(n, sp[i], q, r);
            if (r == 0) return cmpAbs(n, BigInt((long long)sp[i])) == 0;
        }
    }

    BigInt nm1 = sub(n, one());
    int s = 0;
    BigInt d = nm1;
    while (isEvenInt(d)) { BigInt h; u32 r = 0; divmodSmall(d, 2u, h, r); d = h; s++; }

    unsigned long long seed = 88172645463325252ULL;
    const unsigned small_b[] = {2u,3u,5u,7u,11u,13u,17u,19u,23u,29u,31u,37u};
    int nb = (int)(sizeof(small_b)/sizeof(small_b[0]));
    int total = rounds > nb ? rounds : nb;
    std::vector<BigInt> bases;
    bases.reserve((size_t)total);
    for (int i = 0; i < total; i++) {
        BigInt a;
        if (i < nb) {
            BigInt t((long long)small_b[i]); BigInt md = DivMod(t, nm1).second;
            a = add(md, one());
            if (i == 0) a = two();
        } else {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            unsigned long long v = (seed >> 17) | 1ULL;
            BigInt md = DivMod(BigInt((long long)(v % 1000000007ULL)), nm1).second;
            a = add(add(md, one()), one());
        }
        if (cmpAbs(a, nm1) >= 0) a = sub(nm1, one());
        if (cmpAbs(a, two()) < 0) a = two();
        bases.push_back(a);
    }
    std::vector<unsigned char> weak((size_t)total, 0);
    {
        BigInt x = powMod(bases[0], d, n);
        if (!(cmpAbs(x, one()) == 0 || cmpAbs(x, nm1) == 0)) {
            bool composite = true;
            for (int j = 1; j < s; j++) {
                x = DivMod(mul(x, x), n).second;
                if (cmpAbs(x, nm1) == 0) { composite = false; break; }
            }
            if (composite) return false;
        }
    }
    int remaining = total - 1;
    if (remaining > 0) {
        if (remaining >= 4 && !noParFlag()) {
            auto work = [&](int tid, int nt) {
                for (int idx = tid; idx < remaining; idx += nt) {
                    int i = idx + 1;
                    if (!mrPassWithBase(n, nm1, d, s, bases[(size_t)i])) weak[(size_t)idx] = 1;
                }
            };
            cpuParForForce(remaining, work);
            for (int i = 0; i < remaining; i++) if (weak[(size_t)i]) return false;
        } else {
            for (int i = 1; i < total; i++)
                if (!mrPassWithBase(n, nm1, d, s, bases[(size_t)i])) return false;
        }
    }
    return true;
}

inline BigInt NextPrime(const BigInt &n) {
    using namespace GJ_;
    BigInt c = add(n, one());
    if (cmpAbs(c, two()) <= 0) return two();
    if (isEvenInt(c)) c = add(c, one());
    if (cmpAbs(c, BigInt(2001)) < 0) {
        while (!IsProbablePrime(c, 20)) c = add(c, BigInt(2));
        return c;
    }
    const std::vector<unsigned> &sp = smallTrialPrimes();
    const int B = 256;
    BigInt twoV(2);
    for (;;) {
        std::vector<unsigned char> bad(B, 0);
        for (size_t pi = 1; pi < sp.size(); pi++) {
            unsigned p = sp[pi];
            BigInt q; u32 r = 0;
            divmodSmall(c, p, q, r);
            unsigned inv2 = (p + 1) >> 1;
            unsigned k0 = (unsigned)(((u64)((p - r) % p) * inv2) % p);
            for (unsigned k = k0; k < (unsigned)B; k += p) bad[k] = 1;
        }
        BigInt cur = c;
        std::vector<BigInt> cand;
        cand.reserve(64);
        for (int k = 0; k < B; k++, cur = add(cur, twoV)) {
            if (bad[k]) continue;
            cand.push_back(cur);
        }
        size_t base = 0;
        while (base < cand.size()) {
            int cnt = (int)(cand.size() - base);
            if (cnt > 16) cnt = 16;
            std::vector<unsigned char> pass((size_t)cnt, 0);
            cpuParForForce(cnt, [&](int tid, int nt) {
                bool oldp = noParFlag(); noParFlag() = true;
                for (int idx = tid; idx < cnt; idx += nt) {
                    const BigInt &cc = cand[base + (size_t)idx];
                    BigInt nm1 = sub(cc, one());
                    int s = 0; BigInt dd = nm1;
                    while (isEvenInt(dd)) { BigInt h; u32 rr = 0; divmodSmall(dd, 2u, h, rr); dd = h; s++; }
                    if (mrPassWithBase(cc, nm1, dd, s, twoV)) pass[(size_t)idx] = 1;
                }
                noParFlag() = oldp;
            });
            for (int j = 0; j < cnt; j++) {
                if (!pass[(size_t)j]) continue;
                const BigInt &cc = cand[base + (size_t)j];
                if (IsProbablePrime(cc, 20, true)) return cc;
            }
            base += (size_t)cnt;
        }
        c = cur;
    }
}


using namespace GJ_;
struct GjHMat { BigInt a, b, c, d; };

inline GjHMat gjHId() {
    GjHMat M; M.a = one(); M.b = BigInt(); M.c = BigInt(); M.d = one(); return M;
}

inline bool gjHIsId(const GjHMat &M) {
    return M.b.isZero() && M.c.isZero() && M.a.isOne() && M.d.isOne();
}
inline void gjHApply(const GjHMat &M, const BigInt &x, const BigInt &y, BigInt &u, BigInt &v) {
    if (gjHIsId(M)) { u = x; v = y; return; }
    int lx = BigInt::Priv::L(x);
    int lm = BigInt::Priv::L(M.a);
    if (lx >= 384 || lm >= 192) {
        BigInt p[4];
        BigInt *pp = p;
        cpuParForForce(4, [&](int tid, int nt) {
            bool old = noParFlag(); noParFlag() = true;
            for (int t = tid; t < 4; t += nt) {
                if (t == 0) pp[0] = mul(M.a, x);
                else if (t == 1) pp[1] = mul(M.b, y);
                else if (t == 2) pp[2] = mul(M.c, x);
                else pp[3] = mul(M.d, y);
            }
            noParFlag() = old;
        });
        u = add(pp[0], pp[1]);
        v = add(pp[2], pp[3]);
        return;
    }
    u = add(mul(M.a, x), mul(M.b, y));
    v = add(mul(M.c, x), mul(M.d, y));
}

inline GjHMat gjHMul(const GjHMat &X, const GjHMat &Y) {
    if (gjHIsId(X)) return Y;
    if (gjHIsId(Y)) return X;
    GjHMat Z;
    BigInt p1, p2, p3, p4, p5, p6, p7;
    int lm = BigInt::Priv::L(X.a) + BigInt::Priv::L(Y.a);
    if (lm >= 512) {
        BigInt A0 = add(X.a, X.d), B0 = add(Y.a, Y.d);
        BigInt A1 = add(X.c, X.d);
        BigInt B2 = sub(Y.b, Y.d);
        BigInt B3 = sub(Y.c, Y.a);
        BigInt A4 = add(X.a, X.b);
        BigInt A5 = sub(X.c, X.a), B5 = add(Y.a, Y.b);
        BigInt A6 = sub(X.b, X.d), B6 = add(Y.c, Y.d);
        BigInt *pp[7] = { &p1, &p2, &p3, &p4, &p5, &p6, &p7 };
        cpuParForForce(7, [&](int tid, int nt) {
            bool old = noParFlag(); noParFlag() = true;
            for (int t = tid; t < 7; t += nt) {
                switch (t) {
                    case 0: *pp[0] = mul(A0, B0); break;
                    case 1: *pp[1] = mul(A1, Y.a); break;
                    case 2: *pp[2] = mul(X.a, B2); break;
                    case 3: *pp[3] = mul(X.d, B3); break;
                    case 4: *pp[4] = mul(A4, Y.d); break;
                    case 5: *pp[5] = mul(A5, B5); break;
                    default: *pp[6] = mul(A6, B6); break;
                }
            }
            noParFlag() = old;
        });
    } else {
        p1 = mul(add(X.a, X.d), add(Y.a, Y.d));
        p2 = mul(add(X.c, X.d), Y.a);
        p3 = mul(X.a, sub(Y.b, Y.d));
        p4 = mul(X.d, sub(Y.c, Y.a));
        p5 = mul(add(X.a, X.b), Y.d);
        p6 = mul(sub(X.c, X.a), add(Y.a, Y.b));
        p7 = mul(sub(X.b, X.d), add(Y.c, Y.d));
    }
    Z.a = add(sub(add(p1, p4), p5), p7);
    Z.b = add(p3, p5);
    Z.c = add(p2, p4);
    Z.d = add(sub(add(p1, p3), p2), p6);
    return Z;
}

inline GjHMat gjHSwapStep(const GjHMat &M, const BigInt &q) {
    GjHMat R;
    R.a = M.c;
    R.b = M.d;
    R.c = sub(M.a, mul(q, M.c));
    R.d = sub(M.b, mul(q, M.d));
    return R;
}

static long long gjDbgBaseDiv=0, gjDbgBaseLimbs=0, gjDbgMidDiv=0, gjDbgMidLimbs=0, gjDbgNode=0, gjDbgBatch=0, gjDbgBSteps=0;
static double gjTmBase=0, gjTmApply=0, gjTmSwap=0, gjTmHMul=0, gjTmMidDiv=0;
inline GjHMat gjHalfGcdT(const BigInt &a, const BigInt &b, int target, int dep = 0) {
    gjDbgNode++;
    if (dep > 200) { fprintf(stderr, "DEEP n=%d t=%d\n", BigInt::Priv::L(a), target); abort(); }
    int n = BigInt::Priv::L(a);
    if (b.isZero() || BigInt::Priv::L(b) <= target) return gjHId();
    int hth = 128;
    int gf = 8;
    if (n <= hth) {
        auto tb0 = std::chrono::steady_clock::now();
        GjHMat M = gjHId();
        BigInt x = a, y = b;
        while (!y.isZero() && BigInt::Priv::L(y) > target) {
            int nx = BigInt::Priv::L(x), ny = BigInt::Priv::L(y);
            bool didBatch = false;
            if (nx >= 2 && ny == nx) {
                int tw = (nx >= 4) ? 4 : nx;
                unsigned __int128 xx = 0, yy = 0;
                for (int i = 0; i < tw; i++) {
                    xx = xx * (unsigned __int128)BASE + (u64)BigInt::Priv::D(x)[nx - i];
                    yy = yy * (unsigned __int128)BASE + (u64)BigInt::Priv::D(y)[ny - i];
                }
                i64 m00 = 1, m01 = 0, m10 = 0, m11 = 1;
                const i64 LIM = 800000000000000000LL;
                int steps = 0;
                while (yy != 0) {
                    unsigned __int128 qq = xx / yy;
                    if (qq == 0 || qq > (u64)4000000000ULL || qq != (xx + 1) / yy) break;
                    u64 q = (u64)qq;
                    __int128 qq128 = (__int128)q;
                    __int128 n00 = m10, n01 = m11;
                    __int128 n10 = (__int128)m00 - qq128 * (__int128)m10;
                    __int128 n11 = (__int128)m01 - qq128 * (__int128)m11;
                    auto tiny = [](__int128 v) { return v < 0 ? -v : v; };
                    if (tiny(n00) > LIM || tiny(n01) > LIM || tiny(n10) > LIM || tiny(n11) > LIM) break;
                    unsigned __int128 rr = xx - qq * yy;
                    __int128 ce = tiny(n10) + tiny(n11);
                    if (ce * (__int128)gf >= (__int128)rr) break;
                    m00=(i64)n00; m01=(i64)n01; m10=(i64)n10; m11=(i64)n11;
                    xx = yy; yy = rr; steps++;
                }
                if (steps > 0) { gjDbgBatch++; gjDbgBSteps += steps;
                    BigInt nx1 = add(mulSmall(x, m00), mulSmall(y, m01));
                    BigInt ny1 = add(mulSmall(x, m10), mulSmall(y, m11));
                    if (!BigInt::Priv::N(nx1) && !BigInt::Priv::N(ny1)) {
                        if (BigInt::Priv::L(ny1) < ny) {
                            GjHMat T;
                            T.a = add(mulSmall(M.a, m00), mulSmall(M.c, m01));
                            T.b = add(mulSmall(M.b, m00), mulSmall(M.d, m01));
                            T.c = add(mulSmall(M.a, m10), mulSmall(M.c, m11));
                            T.d = add(mulSmall(M.b, m10), mulSmall(M.d, m11));
                            M = T; x = nx1; y = ny1; didBatch = true;
                        }
                    }
                }
            }
            if (!didBatch) {
                gjDbgBaseDiv++; gjDbgBaseLimbs += BigInt::Priv::L(x);
                std::pair<BigInt, BigInt> qr = DivMod(x, y);
                M = gjHSwapStep(M, qr.first);
                x = y; y = qr.second;
            }
        }
        gjTmBase += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tb0).count();
        return M;
    }
    int sh = n / 2;
    BigInt a1 = highLimbs(a, sh);
    BigInt b1 = highLimbs(b, sh);
    GjHMat R = gjHalfGcdT(a1, b1, BigInt::Priv::L(a1) / 2 + 4, dep + 1);
    BigInt c, d;
    { auto ta0=std::chrono::steady_clock::now(); gjHApply(R, a, b, c, d); gjTmApply += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-ta0).count(); }
    if (d.isZero() || BigInt::Priv::L(d) <= target) return R;
    gjDbgMidDiv++; gjDbgMidLimbs += BigInt::Priv::L(c);
    auto td0=std::chrono::steady_clock::now();
    std::pair<BigInt, BigInt> qr = DivMod(c, d);
    gjTmMidDiv += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-td0).count();
    auto ts0=std::chrono::steady_clock::now();
    R = gjHSwapStep(R, qr.first);
    gjTmSwap += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-ts0).count();
    c = d; d = qr.second;
    if (d.isZero() || BigInt::Priv::L(d) <= target) return R;
    int k = 2 * target - BigInt::Priv::L(c);
    if (k < 0) k = 0;
    GjHMat S = gjHalfGcdT(highLimbs(c, k), highLimbs(d, k), target - k + 4, dep + 1);
    auto tm0=std::chrono::steady_clock::now();
    GjHMat RR = gjHMul(S, R);
    gjTmHMul += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tm0).count();
    return RR;
}

inline GjHMat gjHalfGcd(const BigInt &a, const BigInt &b) {
    return gjHalfGcdT(a, b, BigInt::Priv::L(a) / 2 + 4);
}

 
// ---------- ���ۣ�GCD / ��չŷ����� / ģ�� / ģ�� / ���� ----------
inline BigInt Gcd(BigInt a, BigInt b) {
    using namespace GJ_;
    a = absVal(a); b = absVal(b);
    if (a.isZero()) return b;
    if (b.isZero()) return a;
    if (cmpAbs(a, b) < 0) std::swap(a, b);
    while (BigInt::Priv::L(b) > 2) {
        if (BigInt::Priv::L(a) > BigInt::Priv::L(b)) {
            BigInt t = mod(a, b);
            if (t.isZero()) return b;
            a = b; b = t; continue;
        }
        GjHMat M = gjHalfGcd(a, b);
        BigInt na, nb;
        gjHApply(M, a, b, na, nb);
        if (nb.isZero()) return absVal(na);
        na = absVal(na); nb = absVal(nb);
        if (cmpAbs(na, nb) < 0) std::swap(na, nb);
        if (BigInt::Priv::L(nb) >= BigInt::Priv::L(b)) {
            BigInt t = mod(na, nb);
            if (t.isZero()) return nb;
            a = nb; b = t;
        } else { a = na; b = nb; }
    }
    u64 ub = 0, ua = 0;
    fitsU64(b, ub);
    if (fitsU64(a, ua)) return BigInt((long long)gcdU64(ua, ub));
    BigInt r = mod(a, b); u64 ur = 0; fitsU64(r, ur);
    if (getenv("GJ_GD")) fprintf(stderr, "GD nodes=%lld batch=%lld bsteps=%lld baseDiv=%lld baseLimbs=%lld midDiv=%lld midLimbs=%lld | base=%.1f apply=%.1f midDiv=%.1f swap=%.1f hmul=%.1f\n", gjDbgNode, gjDbgBatch, gjDbgBSteps, gjDbgBaseDiv, gjDbgBaseLimbs, gjDbgMidDiv, gjDbgMidLimbs, gjTmBase, gjTmApply, gjTmMidDiv, gjTmSwap, gjTmHMul);
    return BigInt((long long)gcdU64(ub, ur));
}

inline std::string Gcd(const std::string &a, const std::string &b) {
    try { return Gcd(BigInt(a), BigInt(b)).str(); }
    catch (const std::exception &e) { return std::string("ERR: ") + e.what(); }
}

inline BigInt Egcd(const BigInt &a, const BigInt &b, BigInt &x, BigInt &y) {
    using namespace GJ_;
    if (a.isZero() || b.isZero() || BigInt::Priv::L(a) <= 24 || BigInt::Priv::L(b) <= 24) {
        return egcdClassic(a, b, x, y);
    }
    bool na = BigInt::Priv::N(a), nb = BigInt::Priv::N(b);
    BigInt aa = na ? sub(BigInt(), a) : a;
    BigInt bb = nb ? sub(BigInt(), b) : b;
    if (cmpAbs(aa, bb) < 0) std::swap(aa, bb);
    GjHMat M = gjHalfGcdT(aa, bb, 4, 0);
    BigInt u, v;
    gjHApply(M, aa, bb, u, v);
    bool nu = BigInt::Priv::N(u), nv = BigInt::Priv::N(v);
    BigInt uu = nu ? sub(BigInt(), u) : u;
    BigInt vv = nv ? sub(BigInt(), v) : v;
    BigInt al, be;
    BigInt g = egcdClassic(uu, vv, al, be);
    if (nu && !al.isZero()) al = sub(BigInt(), al);
    if (nv && !be.isZero()) be = sub(BigInt(), be);
    x = add(mul(M.a, al), mul(M.c, be));
    y = add(mul(M.b, al), mul(M.d, be));
    if (na && !x.isZero()) x = sub(BigInt(), x);
    if (nb && !y.isZero()) y = sub(BigInt(), y);
    return g;
}

inline long long Gcd(long long a, long long b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b) { long long t = a % b; a = b; b = t; }
    return a;
}

inline BigInt Lcm(const BigInt &a, const BigInt &b) {
    if (a.isZero() || b.isZero()) return BigInt();
    BigInt g = Gcd(a, b);
    BigInt r = mul(GJ_::absVal(div(a, g)), GJ_::absVal(b));
    BigInt::Priv::N(r) = false;
    return r;
}

inline std::string Lcm(const std::string &a, const std::string &b) {
    try { return Lcm(BigInt(a), BigInt(b)).str(); }
    catch (const std::exception &e) { return std::string("ERR: ") + e.what(); }
}

inline long long Lcm(long long a, long long b) {
    if (a == 0 || b == 0) return 0;
    long long g = Gcd(a, b);
    return (a / g) * b;
}

inline BigInt prodRange(long long lo, long long hi) {
    using namespace GJ_;
    if (lo > hi) return one();
    long long n = hi - lo + 1;
    if (n <= 32) {
        u64 acc = 1;
        for (long long i = lo; i <= hi; i++) {
            if (acc <= 1000000000000000000ULL / (u64)i) acc *= (u64)i;
            else {
                BigInt r((long long)acc);
                for (long long j = i; j <= hi; j++) r = mulSmall(r, (i64)j);
                return r;
            }
        }
        return BigInt((long long)acc);
    }
    long long mid = lo + n / 2;
    return mul(prodRange(lo, mid), prodRange(mid + 1, hi));
}

inline BigInt prodRangeFast(long long lo, long long hi) {
    using namespace GJ_;
    using namespace GJ_NTT;
    if (lo > hi) return one();
    long long n = hi - lo + 1;
    int BLK = 512;
    if (n <= BLK) return prodRange(lo, hi);
    size_t nb = (size_t)((n + BLK - 1) / BLK);
    std::vector<BigInt> vals(nb);
    int ptv = 4;
    if (ptv > 0 && (int)nb >= ptv) {
        cpuParForForce((int)nb, [&](int tid, int nt) {
            bool old = noParFlag(); noParFlag() = true;
            size_t b0 = nb * (size_t)tid / (size_t)nt;
            size_t b1 = nb * (size_t)(tid + 1) / (size_t)nt;
            for (size_t i = b0; i < b1; i++) {
                long long a = lo + (long long)i * BLK;
                long long b = a + BLK - 1; if (b > hi) b = hi;
                vals[i] = prodRange(a, b);
            }
            noParFlag() = old;
        });
    } else {
        for (size_t i = 0; i < nb; i++) {
            long long a = lo + (long long)i * BLK;
            long long b = a + BLK - 1; if (b > hi) b = hi;
            vals[i] = prodRange(a, b);
        }
    }
    while (vals.size() > 1) {
        size_t sz = vals.size();
        size_t pairs = (sz + 1) >> 1;
        std::vector<BigInt> nxt(pairs);
        if (ptv > 0 && (int)pairs >= ptv) {
            cpuParForForce((int)pairs, [&](int tid, int nt) {
                bool old = noParFlag(); noParFlag() = true;
                size_t b0 = pairs * (size_t)tid / (size_t)nt;
                size_t b1 = pairs * (size_t)(tid + 1) / (size_t)nt;
                for (size_t i = b0; i < b1; i++) {
                    size_t j = i * 2;
                    if (j + 1 < sz) nxt[i] = mul(vals[j], vals[j + 1]);
                    else nxt[i] = std::move(vals[j]);
                }
                noParFlag() = old;
            });
        } else {
            for (size_t i = 0; i < pairs; i++) {
                size_t j = i * 2;
                if (j + 1 < sz) nxt[i] = mul(vals[j], vals[j + 1]);
                else nxt[i] = std::move(vals[j]);
            }
        }
        vals.swap(nxt);
    }
    return vals[0];
}

inline BigInt productTreeVec(std::vector<BigInt> &vals);
inline BigInt powU64Small(u64 p, long long e) {
    BigInt r(1), b((long long)p);
    while (e > 0) { if (e & 1) r = mul(r, b); e >>= 1; if (e) b = mulSqr(b); }
    return r;
}
inline BigInt facPrime(long long n) {
    using namespace GJ_;
    if (n <= 1) return one();
    auto tb0 = std::chrono::steady_clock::now();
    std::vector<unsigned char> comp((size_t)n + 1, 0);
    for (long long i = 2; i * i <= n; i++) if (!comp[(size_t)i])
        for (long long j = i * i; j <= n; j += i) comp[(size_t)j] = 1;
    auto tb1 = std::chrono::steady_clock::now();
    std::vector<BigInt> vals;
    vals.reserve((size_t)(n / 64 + 32));
    const u64 LIM = 1000000000000000000ULL;
    int LEAF_LIMBS = 128;
    std::vector<u32> lf(1, 1);
    auto flushLeaf = [&]() {
        BigInt b; GJ_::ensure(BigInt::Priv::D(b), lf.size() + 4);
        for (size_t i = 0; i < lf.size(); i++) BigInt::Priv::D(b)[1 + i] = lf[i];
        BigInt::Priv::L(b) = (int)lf.size();
        GJ_::trim(b);
        vals.push_back(std::move(b));
        lf.assign(1, 1);
    };
    auto mulLeaf1 = [&](u64 pe) {
        u64 carry = 0;
        for (size_t i = 0; i < lf.size(); i++) {
            u64 v = (u64)lf[i] * pe + carry;
            lf[i] = (u32)(v % 1000000000ULL);
            carry = v / 1000000000ULL;
        }
        while (carry) { lf.push_back((u32)(carry % 1000000000ULL)); carry /= 1000000000ULL; }
    };
    auto mulLeaf = [&](u64 pe) {
        if (pe >= 1000000000ULL) { mulLeaf1(pe % 1000000000ULL); mulLeaf1(pe / 1000000000ULL); }
        else mulLeaf1(pe);
    };
    for (long long p = 2; p <= n; p++) {
        if (comp[(size_t)p]) continue;
        long long e = 0;
        for (long long t = n; t; t /= p) e += t / p;
        u64 pe = 1; bool fits = true;
        u64 up = (u64)p;
        for (long long z = 0; z < e; z++) {
            if (pe > LIM / up) { fits = false; break; }
            pe *= up;
        }
        if (fits) {
            mulLeaf(pe);
            if ((int)lf.size() >= LEAF_LIMBS) flushLeaf();
        } else {
            while (e > 0) {
                u64 cpe = 1; long long c = 0;
                while (c < e && cpe <= LIM / up) { cpe *= up; c++; }
                mulLeaf(cpe); e -= c;
                if ((int)lf.size() >= LEAF_LIMBS) flushLeaf();
            }
        }
    }
    if (!(lf.size() == 1 && lf[0] == 1)) flushLeaf();
    auto tb2 = std::chrono::steady_clock::now();
    BigInt r = productTreeVec(vals);
    auto tb3 = std::chrono::steady_clock::now();
    if (getenv("GJ_FP")) fprintf(stderr, "FAC sieve=%.2f loop=%.2f tree=%.2f\n",
        std::chrono::duration<double,std::milli>(tb1-tb0).count(),
        std::chrono::duration<double,std::milli>(tb2-tb1).count(),
        std::chrono::duration<double,std::milli>(tb3-tb2).count());
    return r;
}
inline BigInt Fac(long long n) {
    if (n < 0) throw std::invalid_argument("GJDJF: factorial of negative number");
    if (n > 4000000LL) throw std::runtime_error("GJDJF: factorial argument too large");
    if (getenv("GJ_FACPRIME")) return facPrime(n);
    return prodRangeFast(1, n);
}

inline BigInt Fac(const BigInt &n) {
    long long v = 0;
    if (!GJ_::toLongLong(n, 4000000LL, v))
        throw std::runtime_error("GJDJF: factorial argument too large");
    return Fac(v);
}

inline std::string Fac(const std::string &s) {
    try { return Fac(BigInt(s)).str(); }
    catch (const std::exception &e) { return std::string("ERR: ") + e.what(); }
}

inline BigInt productTreeVec(std::vector<BigInt> &vals) {
    using namespace GJ_;
    using namespace GJ_NTT;
    int ptv = 4;
    if (vals.empty()) return one();
    while (vals.size() > 1) {
        size_t sz = vals.size();
        size_t pairs = (sz + 1) >> 1;
        std::vector<BigInt> nxt(pairs);
        if (pairs >= (size_t)ptv && ptv > 0) {
            cpuParForForce((int)pairs, [&](int tid, int nt) {
                bool old = noParFlag(); noParFlag() = true;
                size_t b0 = pairs * (size_t)tid / (size_t)nt;
                size_t b1 = pairs * (size_t)(tid + 1) / (size_t)nt;
                for (size_t i = b0; i < b1; i++) {
                    size_t j = i * 2;
                    if (j + 1 < sz) nxt[i] = mul(vals[j], vals[j + 1]);
                    else nxt[i] = std::move(vals[j]);
                }
                noParFlag() = old;
            });
        } else {
            for (size_t i = 0; i < pairs; i++) {
                size_t j = i * 2;
                if (j + 1 < sz) nxt[i] = mul(vals[j], vals[j + 1]);
                else nxt[i] = std::move(vals[j]);
            }
        }
        vals.swap(nxt);
    }
    return std::move(vals[0]);
}
inline BigInt combPrime(long long n, long long k) {
    using namespace GJ_;
    if (k > n - k) k = n - k;
    if (k <= 0) return one();
    if (n < 1000) {
        BigInt num = prodRangeFast(n - k + 1, n);
        BigInt den = prodRangeFast(1, k);
        return div(num, den);
    }
    auto tcb0 = std::chrono::steady_clock::now();
    std::vector<unsigned char> comp((size_t)n + 1, 0);
    for (long long i = 2; i * i <= n; i++) if (!comp[(size_t)i])
        for (long long j = i * i; j <= n; j += i) comp[(size_t)j] = 1;
    std::vector<BigInt> vals;
    vals.reserve((size_t)(n / 10 + 16));
    long long nk = n - k;
    const u64 LIM64 = 1000000000000000000ULL;
    auto tcb1 = std::chrono::steady_clock::now();
    int LEAF_LIMBS = 32;
    std::vector<u32> lf(1, 1);
    auto flushLeaf = [&]() {
        BigInt b; GJ_::ensure(BigInt::Priv::D(b), lf.size() + 4);
        for (size_t i = 0; i < lf.size(); i++) BigInt::Priv::D(b)[1 + i] = lf[i];
        BigInt::Priv::L(b) = (int)lf.size();
        GJ_::trim(b);
        vals.push_back(std::move(b));
        lf.assign(1, 1);
    };
    auto mulLeaf1 = [&](u64 pe) {
        u64 carry = 0;
        for (size_t i = 0; i < lf.size(); i++) {
            u64 v = (u64)lf[i] * pe + carry;
            lf[i] = (u32)(v % 1000000000ULL);
            carry = v / 1000000000ULL;
        }
        while (carry) { lf.push_back((u32)(carry % 1000000000ULL)); carry /= 1000000000ULL; }
    };
    auto mulLeaf = [&](u64 pe) {
        if (pe >= 1000000000ULL) { mulLeaf1(pe % 1000000000ULL); mulLeaf1(pe / 1000000000ULL); }
        else mulLeaf1(pe);
    };
    for (long long p = 2; p <= n; p++) {
        if (comp[(size_t)p]) continue;
        long long e = 0;
        for (long long t = n; t; t /= p) e += t / p;
        for (long long t = k; t; t /= p) e -= t / p;
        for (long long t = nk; t; t /= p) e -= t / p;
        if (e <= 0) continue;
        u64 pe = 1; bool fits = true;
        for (long long z = 0; z < e; z++) {
            if (pe > LIM64 / (u64)p) { fits = false; break; }
            pe *= (u64)p;
        }
        if (fits) {
            mulLeaf(pe);
            if ((int)lf.size() >= LEAF_LIMBS) flushLeaf();
        } else {
            BigInt pw((long long)p), res(1);
            long long ee = e;
            while (ee) { if (ee & 1) res = mul(res, pw); ee >>= 1; if (ee) pw = mulSqr(pw); }
            vals.push_back(std::move(res));
        }
    }
    if (!(lf.size() == 1 && lf[0] == 1)) flushLeaf();
    auto tcb2 = std::chrono::steady_clock::now();
    BigInt cbR = productTreeVec(vals);
    auto tcb3 = std::chrono::steady_clock::now();
    if (getenv("GJ_CP")) fprintf(stderr, "COMB sieve=%.2f loop=%.2f tree=%.2f vals=%zu\n",
        std::chrono::duration<double,std::milli>(tcb1-tcb0).count(),
        std::chrono::duration<double,std::milli>(tcb2-tcb1).count(),
        std::chrono::duration<double,std::milli>(tcb3-tcb2).count(), vals.size());
    return cbR;
}

inline std::string Comb(const std::string &ns, const std::string &ms) {
    using namespace GJ_;
    try {
        BigInt n(ns), m(ms);
        if (BigInt::Priv::N(n) || BigInt::Priv::N(m)) return std::string("ERR: arguments must not be negative");
        long long k = 0, nn = 0;
        if (!toLongLong(m, 4000000LL, k)) return std::string("ERR: m too large");
        if (!toLongLong(n, 4000000LL, nn)) {
             
            if (k > 100000) return std::string("ERR: n too large");
            BigInt r = BigInt(1);
            for (long long i = 0; i < k; i++) {
                r = mul(r, sub(n, BigInt((long long)i)));
                r = div(r, BigInt((long long)(i + 1)));
            }
            return r.str();
        }
        if (k > nn) return std::string("0");
        if (k > nn - k) k = nn - k;
        if (nn <= 4000000LL) return combPrime(nn, k).str();
        BigInt num = prodRangeFast(nn - k + 1, nn);
        BigInt den = prodRangeFast(1, k);
        return div(num, den).str();
    } catch (const std::exception &ex) { return std::string("ERR: ") + ex.what(); }
}

namespace GJ_ {

 
inline BigInt truncHigh(const BigInt &x, int t) {
    if (t >= BigInt::Priv::L(x)) return x;
    if (t <= 0) return BigInt();
    BigInt r;
    ensure(BigInt::Priv::D(r), t + 2);
    int sh = BigInt::Priv::L(x) - t;
    BigInt::Priv::L(r) = t;
    for (int i = 1; i <= t; i++) BigInt::Priv::D(r)[i] = BigInt::Priv::D(x)[i + sh];
    trim(r);
    BigInt::Priv::N(r) = false;
    return r;
}

}  

 
inline BigInt isqrtClassic(const BigInt &n) {
    using namespace GJ_;
    if (BigInt::Priv::L(n) <= 2) {
        u64 v = 0;
        for (int i = BigInt::Priv::L(n); i >= 1; i--) v = v * (u64)BASE + (u64)BigInt::Priv::D(n)[i];
        u64 x = (u64)sqrtl((long double)v);
        while (x > 0 && x > v / x) x--;
        while ((x + 1) <= v / (x + 1)) x++;
        return BigInt((long long)x);
    }
    int target = (BigInt::Priv::L(n) + 1) / 2;
    u64 topv = BigInt::Priv::D(n)[BigInt::Priv::L(n)];
    u64 seed = (u64)sqrtl((long double)topv);
    if (seed == 0) seed = 1;
    int shift = target - 1;
    BigInt x = (shift > 0) ? shiftL10(BigInt((i64)seed), shift * BASEDIG)
                           : BigInt((i64)seed);
    for (int iter = 0; iter < 200; iter++) {
        BigInt nx = div(add(x, div(n, x)), two());
        if (cmpAbs(nx, x) == 0) break;
        x = nx;
    }
    while (cmpAbs(mulSqr(x), n) > 0) x = sub(x, one());
    { BigInt x1 = add(x, one()); if (cmpAbs(mulSqr(x1), n) <= 0) x = x1; }
    return x;
}

 
inline BigInt mulHighShift(const BigInt &a, const BigInt &b, int drop, bool square = false) {
    if (drop <= 0) return square ? mulSqr(a) : mul(a, b);
    using namespace GJ_;
    int la = BigInt::Priv::L(a), lb = BigInt::Priv::L(b);
    if (la > 0 && lb > 0 && drop < la + lb) {
#if GJ_ENABLE_CUDA
        int need = la + lb, n = 1;
        while (n < need) n <<= 1;
        if (n >= 1024) {
            BigInt g;
            if (cudaMulLimbsHigh(a, b, square, drop, g)) return g;
        }
#endif
    }
    BigInt t = square ? mulSqr(a) : mul(a, b);
    if (drop >= BigInt::Priv::L(t)) return BigInt();
    highLimbsInPlace(t, drop);
    return t;
}
inline BigInt Isqrt(const BigInt &n) {
    using namespace GJ_;
    if (BigInt::Priv::N(n)) throw std::invalid_argument("GJDJF: sqrt of negative number");
    if (n.isZero()) return BigInt();
    const int m = BigInt::Priv::L(n);
    if (m <= 2) return isqrtClassic(n);

    const int L = (m + 1) / 2;             
    const int H = (m - 1) / 2;
    const int needp = L + 8;               

     
    int p = (needp < 12) ? needp : 12;
    int P = p + H + 2;
    int T0 = 2 * p + 6;
    if (T0 > m) T0 = m;
    BigInt V = div(powBaseLimb(2 * P - m + T0), topLimbs(n, T0));
    BigInt Y = isqrtClassic(V);
    if (Y.isZero()) Y = one();

     
    BigInt ntReuse;
    int lastT = 0;
    while (p < needp) {
        int pn;
        if (2 * p >= needp) {
            pn = needp;
        } else if (4LL * p >= needp) {
             
            auto np2log = [](long long v, int &lg) -> long long {
                long long nn = 1; lg = 0;
                while (nn < v) { nn <<= 1; lg++; }
                return nn;
            };
            auto stepCost = [&](int cur, int target) -> double {
                int Tc = target + 4; if (Tc > m) Tc = m;
                if (((m - Tc) & 1) != 0) Tc--;
                if (Tc < 4) return 1e30;
                int lg;
                long long nSq = np2log(2LL * (cur + 2), lg);
                double c = 0.7 * (double)nSq * (double)lg;
                long long nProd = np2log((long long)Tc + 2LL * (cur + 2), lg);
                c += (double)nProd * (double)lg;
                int Lhc = (Tc - 1) / 2;
                int Plc = cur + Lhc + 2;
                long long nRaw = np2log((long long)(cur + 2) + (long long)(Plc + 1), lg);
                c += (double)nRaw * (double)lg;
                return c;
            };
            int qlo = (needp + 1) / 2 + 8;
            int qhi = 2 * p;
            if (qlo > qhi) {
                pn = qhi;
            } else {
                double bestC = 1e300; int bestq = qhi;
                double baseC = stepCost(p, 0);  
                (void)baseC;
                for (int q = qlo; q <= qhi; q += 2) {
                    double c = stepCost(p, q) + stepCost(q, needp);
                    if (c <= bestC) { bestC = c; bestq = q; }
                }
                pn = bestq;
            }
        } else {
            pn = 2 * p;
        }
        int T  = pn + 4;
        if (T > m) T = m;
        if (((m - T) & 1) != 0) T--;       
        if (T < 4) return isqrtClassic(n);
        highLimbsInto(n, m - T, ntReuse);
        lastT = T;
        const BigInt &nt = ntReuse;
        int Lh = (T - 1) / 2;
        int Pl = p + Lh + 2;               
        int Pn = pn + Lh + 2;
        BigInt prod = mulHighShift(nt, mulSqr(Y), Pl);
        BigInt W;
        int Lz = BigInt::Priv::L(prod);    
        int nW = Pl + 1;
        if (Lz > nW) nW = Lz;
        ensure(BigInt::Priv::D(W), (std::size_t)nW + 2);
        {
            const u32vec &dp = BigInt::Priv::D(prod);
            u32vec &dw = BigInt::Priv::D(W);
            i64 borrow = 0;
            for (int i = 1; i <= nW; i++) {
                i64 ai = (i == Pl + 1) ? 3 : 0;
                i64 zi = (i <= Lz) ? (i64)dp[(std::size_t)i] : 0;
                i64 vv = ai - zi - borrow;
                if (vv < 0) { vv += BASE; borrow = 1; } else borrow = 0;
                dw[(std::size_t)i] = (u32)vv;
            }
            if (borrow) return isqrtClassic(n);
        }
        BigInt::Priv::L(W) = nW;
        trim(W);
        if (BigInt::Priv::N(W) || W.isZero()) return isqrtClassic(n);
        int drop = 2 * Pl - Pn;
        if (drop < 0) return isqrtClassic(n);
        BigInt raw = mulHighShift(Y, W, drop);
        {
            int ly = BigInt::Priv::L(raw);
            if (ly <= 0) return isqrtClassic(n);
            ensure(BigInt::Priv::D(Y), (std::size_t)ly + 2);
            const u32vec &dr = BigInt::Priv::D(raw);
            u32vec &dw = BigInt::Priv::D(Y);
            u32 remv = 0;
            for (int i = ly; i >= 1; i--) {
                u32 dv = dr[(std::size_t)i];
                dw[(std::size_t)i] = (dv >> 1) + (remv ? 500000000u : 0u);
                remv = dv & 1u;
            }
            BigInt::Priv::L(Y) = ly;
            trim(Y);
            BigInt::Priv::N(Y) = BigInt::Priv::N(raw);
        }
        if (Y.isZero()) return isqrtClassic(n);
        p = pn;
    }
    P = p + H + 2;
 
    int T2 = (L + 8 < m) ? L + 8 : m;
    BigInt nt2;
    if (lastT >= T2 && !ntReuse.isZero()) {
        highLimbsInPlace(ntReuse, lastT - T2);
        nt2 = std::move(ntReuse);
    } else {
        nt2 = topLimbs(n, T2);
    }
    BigInt tmpS = mulHighShift(nt2, Y, P - (m - T2));
    BigInt s = std::move(tmpS);
    if (s.isZero()) s = one();

     
    BigInt rem = sub(n, mulSqr(s));
    int guard = 0;
    while (BigInt::Priv::N(rem)) {               
        if (++guard > 64) return isqrtClassic(n);
        rem = add(rem, sub(add(s, s), one()));
        s = sub(s, one());
        if (s.isZero()) return isqrtClassic(n);
    }
    while (true) {                               
        BigInt lim = add(add(s, s), one());
        if (cmpAbs(rem, lim) < 0) break;
        if (++guard > 128) return isqrtClassic(n);
        rem = sub(rem, lim);
        s = add(s, one());
    }
    if (BigInt::Priv::N(rem) || cmpAbs(rem, add(add(s, s), one())) >= 0) return isqrtClassic(n);
    return s;

}

inline long long Isqrt(long long v) {
    if (v < 0) throw std::invalid_argument("GJDJF: sqrt of negative number");
    if (v == 0) return 0;
    long long x = (long long)std::sqrt((double)v);
    while (x > 0 && x > v / x) x--;
    while ((x + 1) <= v / (x + 1)) x++;
    return x;
}

inline std::string Sqrt(const std::string &s) {
    try { return Isqrt(BigInt(s)).str(); }
    catch (const std::exception &e) { return std::string("ERR: ") + e.what(); }
}

struct Rat {
    BigInt num, den;
    Rat() : num(0), den(1) {}
    Rat(long long v) : num(v), den(1) {}
    Rat(int v) : num((long long)v), den(1) {}
    Rat(const BigInt &v) : num(v), den(1) {}
    Rat(const BigInt &n, const BigInt &d) { num = BigInt(); den = BigInt(1); set(n, d); }
    explicit Rat(const std::string &s) { num = BigInt(); den = BigInt(1); parse(s); }

    void set(const BigInt &n, const BigInt &d);
    void parse(const std::string &s);
    std::string str() const;
    double toDouble() const;
    bool isZero() const { return num.isZero(); }
};

inline void Rat::set(const BigInt &n, const BigInt &d) {
    using namespace GJ_;
    if (d.isZero()) throw std::runtime_error("GJDJF: Rat: zero denominator");
    BigInt nn = absVal(n), dd = absVal(d);
    bool negv = (BigInt::Priv::N(n) != BigInt::Priv::N(d));
    if (nn.isZero()) { num = BigInt(); den = BigInt(1); return; }
    BigInt g = Gcd(nn, dd);
    if (!g.isOne()) { nn = div(nn, g); dd = div(dd, g); }
    BigInt::Priv::N(nn) = negv && !nn.isZero();
    num = nn; den = dd;
}

inline void Rat::parse(const std::string &s) {
    std::string t;
    for (std::size_t i = 0; i < s.size(); i++) if (s[i] != ' ') t += s[i];
    std::size_t p = t.find('/');
    if (p == std::string::npos) { num = BigInt(t); den = BigInt(1); return; }
    set(BigInt(t.substr(0, p)), BigInt(t.substr(p + 1)));
}

inline std::string Rat::str() const {
    if (den.isOne()) return num.str();
    return num.str() + "/" + den.str();
}

inline double Rat::toDouble() const {
    std::string a = num.str(), b = den.str();
    long double x = 0, y = 0;
    std::size_t i = 0; bool neg = false;
    if (a[0] == '-') { neg = true; i = 1; }
    for (; i < a.size(); i++) x = x * 10 + (a[i] - '0');
    if (neg) x = -x;
    for (i = 0; i < b.size(); i++) y = y * 10 + (b[i] - '0');
    return (double)(x / y);
}

inline Rat ratAdd(const Rat &a, const Rat &b) {
    using namespace GJ_;
    return Rat(add(mul(a.num, b.den), mul(b.num, a.den)), mul(a.den, b.den));
}
inline Rat ratSub(const Rat &a, const Rat &b) {
    using namespace GJ_;
    return Rat(sub(mul(a.num, b.den), mul(b.num, a.den)), mul(a.den, b.den));
}
inline Rat ratMul(const Rat &a, const Rat &b) {
    using namespace GJ_;
    return Rat(mul(a.num, b.num), mul(a.den, b.den));
}
inline Rat ratDiv(const Rat &a, const Rat &b) {
    using namespace GJ_;
    if (b.num.isZero()) throw std::runtime_error("GJDJF: Rat: division by zero");
    return Rat(mul(a.num, b.den), mul(a.den, b.num));
}
inline int ratCmp(const Rat &a, const Rat &b) {
    using namespace GJ_;
    BigInt t = sub(mul(a.num, b.den), mul(b.num, a.den));
    if (t.isZero()) return 0;
    return BigInt::Priv::N(t) ? -1 : 1;
}
inline Rat ratNeg(const Rat &a) { using namespace GJ_; return Rat(sub(BigInt(), a.num), a.den); }
inline Rat ratInv(const Rat &a) {
    using namespace GJ_;
    if (a.num.isZero()) throw std::runtime_error("GJDJF: Rat: inverse of zero");
    return Rat(a.den, a.num);
}
inline Rat operator+(const Rat &a, const Rat &b) { return ratAdd(a, b); }
inline Rat operator-(const Rat &a, const Rat &b) { return ratSub(a, b); }
inline Rat operator*(const Rat &a, const Rat &b) { return ratMul(a, b); }
inline Rat operator/(const Rat &a, const Rat &b) { return ratDiv(a, b); }
inline bool operator==(const Rat &a, const Rat &b) { return ratCmp(a, b) == 0; }
inline bool operator<(const Rat &a, const Rat &b)  { return ratCmp(a, b) < 0; }

struct Dec {
    BigInt sig;
    int scale;
    Dec() : sig(0), scale(0) {}
    Dec(long long v) : sig(v), scale(0) {}
    Dec(int v) : sig((long long)v), scale(0) {}
    Dec(const BigInt &v) : sig(v), scale(0) {}
    Dec(const BigInt &v, int sc) : sig(v), scale(sc) {}
    explicit Dec(const std::string &s) { sig = BigInt(); scale = 0; parse(s); }

    void parse(const std::string &s);
    std::string str() const;
    double toDouble() const;
    void norm();
    bool isZero() const { return sig.isZero(); }
};

inline void Dec::parse(const std::string &s) {
    std::string t; bool neg = false;
    for (std::size_t i = 0; i < s.size(); i++) {
        if (s[i] == ' ') continue;
        if ((s[i] == '-' || s[i] == '+') && t.empty() && i + 1 < s.size()) { neg = (s[i] == '-'); continue; }
        t += s[i];
    }
    std::size_t p = t.find('.');
    std::string ip = (p == std::string::npos) ? t : t.substr(0, p);
    std::string fp = (p == std::string::npos) ? std::string() : t.substr(p + 1);
    if (ip.empty()) ip = "0";
    std::string all = ip + fp;
    bool z = true;
    for (std::size_t i = 0; i < all.size(); i++) if (all[i] != '0') { z = false; break; }
    scale = (int)fp.size();
    if (z) { sig = BigInt(); scale = 0; return; }
    sig = BigInt(all);
    if (neg) { using namespace GJ_; sig = sub(BigInt(), sig); }
    norm();
}

inline void Dec::norm() {
    using namespace GJ_;
    while (scale > 0) {
        BigInt q; u32 rem = 0;
        divmodSmall(sig, 10u, q, rem);
        if (rem) break;
        sig = q; scale--;
    }
    if (sig.isZero()) scale = 0;
}

inline std::string Dec::str() const {
    std::string s = sig.str();
    if (scale <= 0) return s;
    bool neg = (!s.empty() && s[0] == '-');
    std::string digits = neg ? s.substr(1) : s;
    std::string out;
    if ((int)digits.size() <= scale) {
        out = "0." + std::string((std::size_t)(scale - (int)digits.size()), '0') + digits;
    } else {
        out = digits.substr(0, digits.size() - (std::size_t)scale) + "." +
              digits.substr(digits.size() - (std::size_t)scale);
    }
    return neg ? "-" + out : out;
}

inline double Dec::toDouble() const {
    std::string s = sig.str();
    long double v = 0; std::size_t i = 0; bool neg = false;
    if (!s.empty() && s[0] == '-') { neg = true; i = 1; }
    for (; i < s.size(); i++) v = v * 10 + (s[i] - '0');
    if (neg) v = -v;
    for (int k = 0; k < scale; k++) v /= 10;
    return (double)v;
}

inline Dec decAdd(const Dec &a, const Dec &b) {
    using namespace GJ_;
    if (a.scale == b.scale) return Dec(add(a.sig, b.sig), a.scale);
    if (a.scale < b.scale) {
        int d = b.scale - a.scale;
        return Dec(add(shiftL10(a.sig, d), b.sig), b.scale);
    }
    int d = a.scale - b.scale;
    return Dec(add(a.sig, shiftL10(b.sig, d)), a.scale);
}
inline Dec decSub(const Dec &a, const Dec &b) { using namespace GJ_; return decAdd(a, Dec(sub(BigInt(), b.sig), b.scale)); }
inline Dec decMul(const Dec &a, const Dec &b) {
    using namespace GJ_;
    Dec r(mul(a.sig, b.sig), a.scale + b.scale);
    r.norm();
    return r;
}
inline Dec decDiv(const Dec &a, const Dec &b, int prec) {
    using namespace GJ_;
    if (b.sig.isZero()) throw std::runtime_error("GJDJF: Dec: division by zero");
    bool negv = (BigInt::Priv::N(a.sig) != BigInt::Priv::N(b.sig));
    BigInt N = shiftL10(absVal(a.sig), b.scale + prec);
    BigInt D = shiftL10(absVal(b.sig), a.scale);
    BigInt q = div(N, D);
    BigInt::Priv::N(q) = negv && !q.isZero();
    Dec r(q, prec);
    r.norm();
    return r;
}
inline Dec decSqrt(const Dec &a, int prec) {
    using namespace GJ_;
    if (BigInt::Priv::N(a.sig)) throw std::runtime_error("GJDJF: Dec: sqrt of negative");
    if (a.sig.isZero()) { Dec z; z.scale = 0; return z; }
    int p2 = prec;
    while (2 * p2 < a.scale) p2++;
    int e = 2 * p2 - a.scale;
    BigInt X = shiftL10(absVal(a.sig), e);
    BigInt S = Isqrt(X);
    if (p2 > prec) { S = shiftR10(S, p2 - prec); p2 = prec; }
    Dec r(S, p2);
    r.norm();
    return r;
}
inline int decCmp(const Dec &a, const Dec &b) {
    using namespace GJ_;
    Dec d = decSub(a, b);
    if (d.sig.isZero()) return 0;
    return BigInt::Priv::N(d.sig) ? -1 : 1;
}
inline Dec operator+(const Dec &a, const Dec &b) { return decAdd(a, b); }
inline Dec operator-(const Dec &a, const Dec &b) { return decSub(a, b); }
inline Dec operator*(const Dec &a, const Dec &b) { return decMul(a, b); }
inline bool operator==(const Dec &a, const Dec &b) { return decCmp(a, b) == 0; }
inline bool operator<(const Dec &a, const Dec &b)  { return decCmp(a, b) < 0; }

namespace GJ_ {
inline const char *digitChars() {
    return "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
}

 
inline BigInt powSmallBase(int base, int e) {
    BigInt r((long long)1), b((long long)base);
    while (e > 0) {
        if (e & 1) r = mul(r, b);
        e >>= 1;
        if (e) b = mulSqr(b);
    }
    return r;
}
inline BigInt parseBaseLeaf(const std::string &t, size_t lo, size_t hi, int base) {
    u32vec d;
    d.reserve(64); d.push_back(0);
    for (size_t i = lo; i < hi; i++) {
        u64 carry = (u64)((unsigned char)t[i] - (unsigned char)'0');
        for (size_t j = 0; j < d.size(); j++) {
            u64 cur = (u64)d[j] * (u64)base + carry;
            d[j] = (u32)(cur % (u64)BASE);
            carry = cur / (u64)BASE;
        }
        while (carry) { d.push_back((u32)(carry % (u64)BASE)); carry /= (u64)BASE; }
    }
    BigInt r;
    ensure(BigInt::Priv::D(r), (int)d.size() + 2);
    for (size_t i = 0; i < d.size(); i++) BigInt::Priv::D(r)[i + 1] = d[i];
    BigInt::Priv::L(r) = (int)d.size();
    trim(r);
    return r;
}
inline BigInt fromBaseTree(const std::string &t, int base) {
    const size_t len = t.size();
    size_t unit = 512;
    if (len > unit) {
        size_t nl0 = (len + unit - 1) / unit;
        size_t pp = 1; while (pp < nl0) pp <<= 1;
        unit = (len + pp - 1) / pp;
    }
    size_t nl = (len + unit - 1) / unit;
    size_t P = 1; int levels = 0;
    while (P < nl) { P <<= 1; levels++; }
    size_t total = P * unit;
    size_t lead = total - len;
    std::vector<BigInt> vals(P);
    for (size_t k = 0; k < P; k++) {
        size_t a = k * unit, b = a + unit;
         
        size_t plo = a > lead ? a - lead : 0;
        size_t phi = b > lead ? b - lead : 0;
        if (phi > len) phi = len;
        if (plo >= phi) vals[k] = BigInt();
        else vals[k] = parseBaseLeaf(t, plo, phi, base);
    }
    if (levels == 0) return vals[0];
    std::vector<BigInt> pows((size_t)levels);
    pows[0] = powSmallBase(base, (int)unit);
    for (int k = 1; k < levels; k++) pows[(size_t)k] = mulSqr(pows[(size_t)k - 1]);
    size_t curN = P;
    for (int k = 0; k < levels; k++) {
        size_t half = curN >> 1;
        std::vector<BigInt> nxt(half);
        if (half >= 16) {
            GJ_NTT::cpuParForForce((int)half, [&](int tid, int nt) {
                bool old = GJ_NTT::noParFlag(); GJ_NTT::noParFlag() = true;
                size_t b0 = half * (size_t)tid / (size_t)nt;
                size_t b1 = half * (size_t)(tid + 1) / (size_t)nt;
                for (size_t i = b0; i < b1; i++) {
                    BigInt left = mul(vals[2 * i], pows[(size_t)k]);
                    nxt[i] = add(left, vals[2 * i + 1]);
                }
                GJ_NTT::noParFlag() = old;
            });
        } else {
            for (size_t i = 0; i < half; i++) {
                BigInt left = mul(vals[2 * i], pows[(size_t)k]);
                nxt[i] = add(left, vals[2 * i + 1]);
            }
        }
        vals.swap(nxt);
        curN = half;
    }
    return vals[0];
}

inline void fromBaseRec(const std::string &s, size_t lo, size_t hi, int base, BigInt &out) {
    size_t n = hi - lo;
    if (n == 0) { out = BigInt(); return; }
    if (n <= 9) {                     
        u64 v = 0;
        for (size_t i = lo; i < hi; i++) v = v * (u64)base + (u64)(s[i] - '0');
        out = BigInt((long long)v);
        return;
    }
    size_t mid = lo + n / 2;
    BigInt A, B;
    fromBaseRec(s, lo, mid, base, A);
    fromBaseRec(s, mid, hi, base, B);
    BigInt pw = one();
    {    
        size_t e = hi - mid;
        BigInt bb((long long)base);
        while (e) {
            if (e & 1) pw = mul(pw, bb);
            e >>= 1;
            if (e) bb = mulSqr(bb);
        }
    }
    out = add(mul(A, pw), B);
}

 
inline void toBaseDivMod(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    using namespace GJ_;
    if (cmpAbs(a, b) < 0) { q = BigInt(); r = a; return; }
    int nb = BigInt::Priv::L(b), na = BigInt::Priv::L(a);
    if (nb >= GJ_BZ_THRESHOLD && nb < GJ_DIVNEWTON_MIN && na >= nb + 8) divmodBZraw(a, b, q, r);
    else divmodFast(a, b, q, r);
}
inline void toBaseDirect(const BigInt &x, int base, std::string &out) {
    if (x.isZero()) { out += '0'; return; }
    int c = 0; u64 dv = 1;
    while (dv * (u64)base <= (u64)BASE) { dv *= (u64)base; c++; }
    u32 div = (u32)dv;
    BigInt cur = x;
    std::string rev;
    while (!cur.isZero()) {
        BigInt q; u32 rem = 0;
        divmodSmall(cur, div, q, rem);
        for (int j = 0; j < c; j++) { rev.push_back((char)('0' + rem % (u32)base)); rem /= (u32)base; }
        cur = q;
    }
    while (rev.size() > 1 && rev.back() == '0') rev.pop_back();
    for (size_t i = rev.size(); i > 0; i--) {
        int d = (unsigned char)rev[i - 1] - '0';
        out.push_back(digitChars()[d]);
    }
}

inline void toBaseRec(const BigInt &x, int base,
                      const std::vector<BigInt> &powers,
                      const std::vector<int> &widths,
                      int L, std::string &out) {
    if (L <= 12) { toBaseDirect(x, base, out); return; }
    if (L <= 0) {
        u64 v = 0;
        for (int i = BigInt::Priv::L(x); i >= 1; i--) v = v * (u64)BASE + (u64)BigInt::Priv::D(x)[i];
        if (v == 0) { out += '0'; return; }
        char buf[8]; int bp = 0;
        while (v) { buf[bp++] = digitChars()[v % (u64)base]; v /= (u64)base; }
        while (bp) out += buf[--bp];
        return;
    }
    const BigInt &P = powers[(std::size_t)L];
    BigInt hi, lo;
    toBaseDivMod(x, P, hi, lo);
    toBaseRec(hi, base, powers, widths, L - 1, out);
    size_t before = out.size();
    toBaseRec(lo, base, powers, widths, L - 1, out);
    int got = (int)(out.size() - before);
    if (got < widths[(std::size_t)L])
        out.insert(before, (std::size_t)(widths[(std::size_t)L] - got), '0');
}
inline bool divmodWithRecip(const BigInt &a, const BigInt &b, const BigInt &R, int m,
                            BigInt &q, BigInt &r) {
    const int n = BigInt::Priv::L(b), la = BigInt::Priv::L(a);
    const int need = la - n + 1;
    if (need <= 0) { q = BigInt(); r = a; return true; }
    if (m <= 0) return false;
    int K = need + 30;
    if (K > la) K = la;
    BigInt ah = topLimbs(a, K);
    BigInt prod = mul(ah, R);
    int D = n + m - 1 - (la - K);
    if (D < 0) return false;
    BigInt q0 = highLimbs(prod, D);
    if (q0.isZero()) return false;
    BigInt pb = mul(q0, b);
    int g = 0;
    while (cmpAbs(pb, a) > 0 && g < 8) { q0 = sub(q0, one()); pb = subAbs(pb, b); g++; }
    while (g < 32) {
        BigInt pb1 = add(pb, b);
        if (cmpAbs(pb1, a) > 0) break;
        q0 = add(q0, one()); pb = pb1; g++;
    }
    if (cmpAbs(pb, a) > 0) return false;
    BigInt rem = subAbs(a, pb);
    if (cmpAbs(rem, b) >= 0) return false;
    q = q0; r = rem;
    return true;
}

inline std::string toBaseParallel(const BigInt &root, int base,
                                  const std::vector<BigInt> &powers,
                                  const std::vector<int> &widths, int K, int TH) {
    using namespace GJ_NTT;
    if (K <= TH) { std::string o; toBaseDirect(root, base, o); return o; }
    int minN = 2;
    auto tstart = std::chrono::steady_clock::now();
    std::vector<BigInt> recR((size_t)K + 1);
    std::vector<int> recM((size_t)K + 1, 0);
    for (int L = TH; L <= K; ++L) {
        int nb = BigInt::Priv::L(powers[(size_t)L]);
        int estN = 1 << (K - L);
        if (minN < 100000 && nb >= 96 && estN >= minN) {
            int m = nb + 20;
            BigInt R;
            if (recipApprox(powers[(size_t)L], nb, m, R)) {
                recR[(size_t)L] = std::move(R);
                recM[(size_t)L] = m;
            }
        }
    }
    auto tcache = std::chrono::steady_clock::now();
    std::vector<BigInt> xs(1); xs[0] = root;
    long long dbgOk = 0, dbgFail = 0;
    double lvlMs[40] = {0};
    for (int L = K; L >= TH; --L) {
        auto tl0 = std::chrono::steady_clock::now();
        int N = (int)xs.size();
        std::vector<BigInt> nx((size_t)N * 2);
        if (N >= 2) {
            cpuParForForce(N, [&](int tid, int nt) {
                bool old = noParFlag(); noParFlag() = true;
                int b0 = N * tid / nt, b1 = N * (tid + 1) / nt;
                for (int i = b0; i < b1; i++) {
                    if (recM[(size_t)L] > 0) {
                        if (divmodWithRecip(xs[(size_t)i], powers[(size_t)L], recR[(size_t)L], recM[(size_t)L], nx[(size_t)i * 2], nx[(size_t)i * 2 + 1])) dbgOk++;
                        else { dbgFail++; toBaseDivMod(xs[(size_t)i], powers[(size_t)L], nx[(size_t)i * 2], nx[(size_t)i * 2 + 1]); }
                    } else toBaseDivMod(xs[(size_t)i], powers[(size_t)L], nx[(size_t)i * 2], nx[(size_t)i * 2 + 1]);
                }
                noParFlag() = old;
            });
        } else {
            for (int i = 0; i < N; i++) {
                if (recM[(size_t)L] > 0) {
                    if (divmodWithRecip(xs[(size_t)i], powers[(size_t)L], recR[(size_t)L], recM[(size_t)L], nx[(size_t)i * 2], nx[(size_t)i * 2 + 1])) dbgOk++;
                    else { dbgFail++; toBaseDivMod(xs[(size_t)i], powers[(size_t)L], nx[(size_t)i * 2], nx[(size_t)i * 2 + 1]); }
                } else toBaseDivMod(xs[(size_t)i], powers[(size_t)L], nx[(size_t)i * 2], nx[(size_t)i * 2 + 1]);
            }
        }
        xs.swap(nx);
        lvlMs[L] = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tl0).count();
    }
    auto tdiv = std::chrono::steady_clock::now();
    int N = (int)xs.size();
    int W = widths[(size_t)TH];
    std::vector<std::string> parts((size_t)N);
    if (N >= 2) {
        cpuParForForce(N, [&](int tid, int nt) {
            bool old = noParFlag(); noParFlag() = true;
            int b0 = N * tid / nt, b1 = N * (tid + 1) / nt;
            for (int i = b0; i < b1; i++) toBaseDirect(xs[(size_t)i], base, parts[(size_t)i]);
            noParFlag() = old;
        });
    } else {
        for (int i = 0; i < N; i++) toBaseDirect(xs[(size_t)i], base, parts[(size_t)i]);
    }
    std::string out;
    out.reserve((size_t)N * (size_t)W);
    for (int i = 0; i < N; i++) {
        int got = (int)parts[(size_t)i].size();
        if (got < W) out.append((size_t)(W - got), '0');
        out += parts[(size_t)i];
    }
    auto tend = std::chrono::steady_clock::now();
    if (getenv("GJ_BT")) fprintf(stderr, "BT ok=%lld fail=%lld cache=%.2f div=%.2f leaf=%.2f\n", dbgOk, dbgFail,
        std::chrono::duration<double,std::milli>(tcache-tstart).count(),
        std::chrono::duration<double,std::milli>(tdiv-tcache).count(),
        std::chrono::duration<double,std::milli>(tend-tdiv).count());
    if (getenv("GJ_BT")) { fprintf(stderr, "LVL"); for (int L = K; L >= TH; --L) fprintf(stderr, " %d=%.2f", L, lvlMs[L]); fprintf(stderr, "\n"); }
    return out;
}

}  

inline std::string ToBase(BigInt n, int base) {
    using namespace GJ_;
    if (base < 2 || base > 36) return std::string("ERR: base must be in 2..36");
    bool neg = BigInt::Priv::N(n) && !n.isZero();
    BigInt::Priv::N(n) = false;
    if (n.isZero()) return "0";
    if (base == 10) return neg ? ("-" + n.str()) : n.str();

    std::vector<BigInt> powers;
    std::vector<int>    widths;
    powers.push_back(BigInt(base));
    widths.push_back(1);
    while (cmpAbs(powers.back(), n) <= 0 && powers.size() < 40) {
        powers.push_back(mulSqr(powers.back()));
        widths.push_back(widths.back() * 2);
    }
    int K = (int)powers.size() - 1;
    if (cmpAbs(powers[(std::size_t)K], n) > 0) K--;
    if (K < 0) {
        u64 v = 0;
        for (int i = BigInt::Priv::L(n); i >= 1; i--) v = v * (u64)BASE + (u64)BigInt::Priv::D(n)[i];
        std::string out(1, digitChars()[v % (u64)base]);
        return neg ? ("-" + out) : out;
    }
    std::string out;
    out.reserve((std::size_t)BigInt::Priv::L(n) * 10);
    if (K > 12) out = toBaseParallel(n, base, powers, widths, K, 8);
    else toBaseRec(n, base, powers, widths, K, out);
    size_t pos = out.find_first_not_of('0');
    if (pos == std::string::npos) out = "0";
    else if (pos > 0) out = out.substr(pos);
    if (neg) out.insert(out.begin(), '-');
    return out;
}

inline BigInt FromBase(const std::string &s, int base) {
    using namespace GJ_;
    if (base < 2 || base > 36) throw std::invalid_argument("GJDJF: base must be in 2..36");
    bool neg = false; size_t i = 0;
    if (!s.empty() && (s[0] == '-' || s[0] == '+')) { neg = (s[0] == '-'); i = 1; }
    std::string t;
    t.reserve(s.size());
    for (; i < s.size(); i++) {
        char c = s[i]; int v;
        if (c >= '0' && c <= '9')      v = c - '0';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 10;
        else if (c >= 'A' && c <= 'Z') v = c - 'A' + 10;
        else throw std::invalid_argument(std::string("GJDJF: illegal char '") + c + "'");
        if (v >= base) throw std::invalid_argument("GJDJF: digit out of range for base");
        t += (char)('0' + v);
    }
    while (t.size() > 1 && t[0] == '0') t.erase(t.begin());
     
    if (t.empty()) throw std::invalid_argument("GJDJF: empty number");
    if (t == "0") return BigInt();
    if (base == 10) return BigInt(neg ? ("-" + t) : t);
    BigInt out;
    out = fromBaseTree(t, base);
    BigInt::Priv::N(out) = neg && !out.isZero();
    return out;
}

inline std::string dec_to_base(const std::string &dec, int base) {
    try { return ToBase(BigInt(dec), base); }
    catch (const std::exception &e) { return std::string("ERR: ") + e.what(); }
}
inline std::string base_to_dec(const std::string &s, int base) {
    try { return FromBase(s, base).str(); }
    catch (const std::exception &e) { return std::string("ERR: ") + e.what(); }
}

inline std::vector<std::string> SortNum(std::vector<std::string> v) {
    std::vector<BigInt> t; t.reserve(v.size());
    for (size_t i = 0; i < v.size(); i++) t.push_back(BigInt(v[i]));
    std::sort(t.begin(), t.end(), [](const BigInt &a, const BigInt &b) { return cmp(a, b) < 0; });
    std::vector<std::string> r; r.reserve(t.size());
    for (size_t i = 0; i < t.size(); i++) r.push_back(t[i].str());
    return r;
}
 
 
inline int FindNum(const std::vector<std::string> &sortedV, const std::string &key) {
    BigInt k(key);
    int lo = 0, hi = (int)sortedV.size() - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        int c = cmp(k, BigInt(sortedV[(std::size_t)mid]));
        if (c == 0) return mid;
        if (c < 0) hi = mid - 1; else lo = mid + 1;
    }
    return -1;
}
inline std::string KthNum(std::vector<std::string> v, int k) {
    if (k < 1 || k > (int)v.size()) return std::string("ERR: k out of range");
    std::vector<BigInt> t; t.reserve(v.size());
    for (size_t i = 0; i < v.size(); i++) t.push_back(BigInt(v[i]));
    std::nth_element(t.begin(), t.begin() + (k - 1), t.end(),
                     [](const BigInt &a, const BigInt &b) { return cmp(a, b) < 0; });
    return t[(std::size_t)(k - 1)].str();
}

#endif    

inline bool IsSpace(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}
inline std::string TrimLeft(const std::string &s) {
    size_t i = 0;
    while (i < s.size() && IsSpace(s[i])) i++;
    return s.substr(i);
}
inline std::string TrimRight(const std::string &s) {
    size_t n = s.size();
    while (n > 0 && IsSpace(s[n - 1])) n--;
    return s.substr(0, n);
}
inline std::string Trim(const std::string &s) { return TrimRight(TrimLeft(s)); }

inline std::string ToUpper(std::string s) {
    for (size_t i = 0; i < s.size(); i++) s[i] = (char)std::toupper((unsigned char)s[i]);
    return s;
}
inline std::string ToLower(std::string s) {
    for (size_t i = 0; i < s.size(); i++) s[i] = (char)std::tolower((unsigned char)s[i]);
    return s;
}
inline bool StartsWith(const std::string &s, const std::string &p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}
inline bool EndsWith(const std::string &s, const std::string &p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}
inline bool Contains(const std::string &s, const std::string &p) {
    return s.find(p) != std::string::npos;
}
inline std::string ReplaceAll(std::string s, const std::string &from, const std::string &to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}
inline std::vector<std::string> Split(const std::string &s, char sep) {
    std::vector<std::string> r;
    std::string cur;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == sep) { r.push_back(cur); cur.clear(); }
        else cur += s[i];
    }
    r.push_back(cur);
    return r;
}
inline std::string Join(const std::vector<std::string> &v, const std::string &sep) {
    std::string r;
    for (size_t i = 0; i < v.size(); i++) { if (i) r += sep; r += v[i]; }
    return r;
}
inline int ToInt(const std::string &s, int def = 0) {
    std::string t = TrimLeft(s);
    if (t.empty()) return def;
    char *end = 0;
    long v = std::strtol(t.c_str(), &end, 10);
    if (end == t.c_str()) return def;
    return (int)v;
}
inline char string_to_char(const std::string &s) { return s.empty() ? '\0' : s[0]; }
inline bool string_to_bool(const std::string &s) {
    std::string t = ToLower(TrimLeft(s));
    if (t.empty() || t == "0" || t == "false" || t == "no") return false;
    return true;
}

inline BigInt double_to_bigint(double v) {
    if (!(v == v) || v == std::numeric_limits<double>::infinity()
                  || v == -std::numeric_limits<double>::infinity())
        throw std::invalid_argument("GJDJF: cannot convert non-finite double");
    std::vector<char> buf(64);
    for (;;) {
        int n = std::snprintf(&buf[0], buf.size(), "%.0f", v);
        if (n < 0) throw std::invalid_argument("GJDJF: cannot convert double");
        if ((std::size_t)n < buf.size()) break;
        buf.resize((std::size_t)n + 1);           
    }
    return BigInt(std::string(&buf[0]));
}
inline BigInt ldouble_to_bigint(long double v) {
    if (!(v == v) || v == std::numeric_limits<long double>::infinity()
                  || v == -std::numeric_limits<long double>::infinity())
        throw std::invalid_argument("GJDJF: cannot convert non-finite long double");
    std::vector<char> buf(64);
    for (;;) {
        int n = std::snprintf(&buf[0], buf.size(), "%.0Lf", v);
        if (n < 0) throw std::invalid_argument("GJDJF: cannot convert long double");
        if ((std::size_t)n < buf.size()) break;
        buf.resize((std::size_t)n + 1);
    }
    return BigInt(std::string(&buf[0]));
}

#if GJ_ENABLE_CUDA
namespace Gpu {

 
inline bool Available() { return gjcuda_probe() == 0; }
 
inline bool Enabled() { return GJ_::cudaSwitchOn(); }
 
inline void SetEnabled(bool on) { GJ_::cudaSetSwitch(on); }
inline void Disable() { GJ_::cudaSetSwitch(false); }
 
inline void Release() { gjcuda_release(); }

 
inline std::string Info() {
    char name[160] = {0};
    int sm = 0, ccM = 0, ccM2 = 0, thr = 0;
    long long memMB = 0;
    if (gjcuda_info(name, 160, &sm, &memMB, &ccM, &ccM2, &thr) != 0)
        return std::string("GPU: none");
    char buf[768];
    std::snprintf(buf, sizeof(buf), "%s | SM %d | %lld MB | sm_%d%d | %d threads/SM",
                  name, sm, memMB, ccM, ccM2, thr);
    return std::string(buf);
}

inline int MulBatch(const std::vector<BigInt> &A, const std::vector<BigInt> &B,
                    std::vector<BigInt> &out, int maxJobs = 0) {
    int m = (int)(A.size() < B.size() ? A.size() : B.size());
    if (m <= 0) return -1;
    out.resize((size_t)m);
    int chunk = (maxJobs > 0) ? maxJobs : GJ_CUDA_BATCH_MAX;
    if (chunk < 1) chunk = 1;
    if (chunk > 64) chunk = 64;

    const bool gpu = GJ_::cudaUsable();
    std::vector<char> got((size_t)m, 0);
    int okCount = 0;
    for (int i = 0; i < m; i++) {
        if (A[i].isZero() || B[i].isZero()) { out[i] = BigInt(); got[(size_t)i] = 1; okCount++; }
    }

     
    std::vector<int> ns, ids, uniq;
    for (int i = 0; i < m; i++) {
        if (got[(size_t)i]) continue;
        int need = BigInt::Priv::L(A[i]) + BigInt::Priv::L(B[i]);
        int n = 1; while (n < need) n <<= 1;
        if (n > (1 << GJ_NTT::MAX_NTT_LOG)) continue;       
        ns.push_back(n); ids.push_back(i);
        bool seen = false;
        for (size_t j = 0; j < uniq.size(); j++) if (uniq[j] == n) { seen = true; break; }
        if (!seen) uniq.push_back(n);
    }

    for (size_t g = 0; g < uniq.size(); g++) {
        const int n = uniq[g];
        std::vector<int> pick;
        for (size_t t = 0; t < ns.size(); t++) if (ns[t] == n) pick.push_back(ids[t]);

        for (size_t base = 0; base < pick.size(); base += (size_t)chunk) {
            size_t end = base + (size_t)chunk;
            if (end > pick.size()) end = pick.size();
            int jobs = (int)(end - base);
            int lda = 1, ldb = 1;
            for (size_t t = base; t < end; t++) {
                int la = BigInt::Priv::L(A[pick[t]]), lb = BigInt::Priv::L(B[pick[t]]);
                if (la > lda) lda = la;
                if (lb > ldb) ldb = lb;
            }
            u32vec pa((size_t)lda * jobs, 0), pb((size_t)ldb * jobs, 0);
            std::vector<int> las(jobs, 0), lbs(jobs, 0);
            for (int j = 0; j < jobs; j++) {
                int i2 = pick[(size_t)(base + (size_t)j)];
                int la = BigInt::Priv::L(A[i2]), lb = BigInt::Priv::L(B[i2]);
                las[(size_t)j] = la; lbs[(size_t)j] = lb;
                const u32vec &da = BigInt::Priv::D(A[i2]);
                const u32vec &db = BigInt::Priv::D(B[i2]);
                for (int t = 0; t < la; t++) pa[(size_t)j * lda + (size_t)t] = da[(size_t)(t + 1)];
                for (int t = 0; t < lb; t++) pb[(size_t)j * ldb + (size_t)t] = db[(size_t)(t + 1)];
            }
            const int ldo = n + 4;
            u32vec po((size_t)ldo * jobs, 0);
            std::vector<int> olens((size_t)jobs, 0);
            int rc = -1;
            if (gpu) {
                rc = gjcuda_batch_mul(pa.data(), las.data(), pb.data(), lbs.data(),
                                      jobs, lda, ldb, n, 0, po.data(), ldo, olens.data());
            }
            for (int j = 0; j < jobs; j++) {
                int i2 = pick[(size_t)(base + (size_t)j)];
                if (rc != 0 || olens[(size_t)j] <= 0) continue;       
                BigInt r;
                GJ_::ensure(BigInt::Priv::D(r), (size_t)olens[(size_t)j] + 2);
                for (int t = 0; t < olens[(size_t)j]; t++)
                    BigInt::Priv::D(r)[(size_t)(t + 1)] = po[(size_t)j * ldo + (size_t)t];
                BigInt::Priv::L(r) = olens[(size_t)j];
                GJ_::trim(r);
                BigInt::Priv::N(r) = (BigInt::Priv::N(A[i2]) != BigInt::Priv::N(B[i2])) && !r.isZero();
                out[i2] = r;
                got[(size_t)i2] = 1;
                okCount++;
            }
        }
    }

     
    for (int i = 0; i < m; i++) {
        if (got[(size_t)i]) continue;
        out[i] = mul(A[i], B[i]);
        okCount++;
    }
    return okCount;
}

}    
#endif

namespace GJ_EXPR {

inline std::string normalizeAscii(const std::string &in) {
    std::string out;
    out.reserve(in.size());
    std::size_t i = 0;
    while (i < in.size()) {
        unsigned char c = (unsigned char)in[i];
        std::size_t len = 1;
        if (c >= 0xF0) len = 4;
        else if (c >= 0xE0) len = 3;
        else if (c >= 0xC0) len = 2;
        if (len > 1 && i + len <= in.size()) {
            unsigned cp = (unsigned)(c & (0xFF >> (len + 1)));
            for (std::size_t k = 1; k < len; k++) cp = (cp << 6) | (unsigned)((unsigned char)in[i + k] & 0x3F);
            int map = 0;
            if (cp >= 0xFF01u && cp <= 0xFF5Eu) map = (int)cp - 0xFEE0;
            else if (cp == 0x3000u || cp == 0x00A0u) map = (int)0x20;
            else if (cp == 0x00D7u) map = (int)0x2A;
            else if (cp == 0x00F7u) map = (int)0x2F;
            else if (cp == 0x2212u || cp == 0x2013u || cp == 0x2014u) map = (int)0x2D;
            if (map) {
                out.push_back((char)map);
                i += len;
                continue;
            }
            out.append(in, i, len);
            i += len;
            continue;
        }

        if (c >= 0x81 && c <= 0xFE && i + 1 < in.size()) {
            unsigned char c2 = (unsigned char)in[i + 1];
            if (c == 0xA3 && c2 >= 0xA1 && c2 <= 0xFE) {
                out.push_back((char)(c2 - 0x80));        
                i += 2;
                continue;
            }
            if (c == 0xA1 && c2 >= 0xA1 && c2 <= 0xFE) {
                if (c2 == 0xA1) { out.push_back((char)32); i += 2; continue; }    
                if (c2 == 0xC1) { out.push_back((char)42); i += 2; continue; }    
                if (c2 == 0xC2) { out.push_back((char)47); i += 2; continue; }    
                if (c2 == 0xAA) { out.push_back((char)45); i += 2; continue; }    
            }
        }
        out.push_back((char)c);
        i++;
    }
    return out;
}

struct Rat {
    BigInt n;
    BigInt d;
    Rat() : n(0), d(1) {}
};

inline BigInt exprNeg(const BigInt &v) {
    BigInt r = v;
    BigInt::Priv::N(r) = (!BigInt::Priv::N(v)) && !v.isZero();
    return r;
}

inline Rat ratMake(const BigInt &n0, const BigInt &d0) {
    if (d0.isZero()) throw std::runtime_error("GJDJF Eval: division by zero");
    BigInt n = n0, d = d0;
    if (BigInt::Priv::N(d)) { n = exprNeg(n); d = exprNeg(d); }
    Rat r;
    if (n.isZero()) return r;
    if (!d.isOne()) {
        BigInt g = Gcd(abs(n), d);
        if (!g.isOne()) { n = div(n, g); d = div(d, g); }
    }
    r.n = n;
    r.d = d;
    return r;
}

inline Rat ratFromInt(const BigInt &v) { return ratMake(v, BigInt(1)); }
inline Rat ratFromInt(long long v) { return ratMake(BigInt(v), BigInt(1)); }

inline bool ratIsZero(const Rat &a) { return a.n.isZero(); }
inline int  ratSign(const Rat &a) {
    return a.n.isZero() ? 0 : (BigInt::Priv::N(a.n) ? -1 : 1);
}

inline Rat ratAdd(const Rat &a, const Rat &b) {
    if (a.d.isOne() && b.d.isOne()) return ratMake(add(a.n, b.n), BigInt(1));
    return ratMake(add(mul(a.n, b.d), mul(b.n, a.d)), mul(a.d, b.d));
}
inline Rat ratSub(const Rat &a, const Rat &b) {
    if (a.d.isOne() && b.d.isOne()) return ratMake(sub(a.n, b.n), BigInt(1));
    return ratMake(sub(mul(a.n, b.d), mul(b.n, a.d)), mul(a.d, b.d));
}
inline Rat ratMul(const Rat &a, const Rat &b) {
    if (a.n.isZero() || b.n.isZero()) return Rat();
    return ratMake(mul(a.n, b.n), mul(a.d, b.d));
}
inline Rat ratDiv(const Rat &a, const Rat &b) {
    if (b.n.isZero()) throw std::runtime_error("GJDJF Eval: division by zero");
    if (a.n.isZero()) return Rat();
    return ratMake(mul(a.n, b.d), mul(a.d, b.n));
}
inline Rat ratNeg(const Rat &a) {
    Rat r;
    r.n = exprNeg(a.n);
    r.d = a.d;
    return r;
}
 
inline Rat ratPow(const Rat &a, const BigInt &e) {
    if (e.isZero()) return ratFromInt(1);
    bool neg = (cmp(e, BigInt(0)) < 0);
    BigInt eabs = neg ? sub(BigInt(0), e) : e;
     
    if (a.d.isOne()) {
        if (a.n.isZero()) {
            if (neg) throw std::runtime_error("GJDJF Eval: division by zero");
            return ratFromInt(0);
        }
        if (a.n.isOne()) {                        
            bool bneg = BigInt::Priv::N(a.n);
            return ratFromInt((bneg && eabs.isOdd()) ? -1 : 1);
        }
    }
    long long k = 0;
    if (!GJ_::toLongLong(eabs, 1000000000LL, k))
        throw std::runtime_error("GJDJF: exponent too large");
    Rat b = a;
    if (neg) {
        if (a.n.isZero()) throw std::runtime_error("GJDJF Eval: division by zero");
        b = ratMake(a.d, a.n);
    }
    return ratMake(pow(b.n, BigInt(k)), pow(b.d, BigInt(k)));
}
inline int ratCmp(const Rat &a, const Rat &b) {
    if (a.d.isOne() && b.d.isOne()) return cmp(a.n, b.n);
    return cmp(mul(a.n, b.d), mul(b.n, a.d));
}
inline bool ratIsInt(const Rat &a) { return a.d.isOne(); }

 
inline std::string pow10str(int k) {
    std::string s(1, '1');
    s.append((std::size_t)k, '0');
    return s;
}

 
inline std::string insertPoint(const BigInt &scaled, int k, bool neg) {
    std::string ds = scaled.str();
    if (neg) ds.insert(ds.begin(), '-');
    bool minus = neg;
    std::string body = minus ? ds.substr(1) : ds;
    if ((int)body.size() <= k) body = std::string((std::size_t)k + 1 - body.size(), '0') + body;
    body.insert(body.size() - (std::size_t)k, 1, '.');
    while (!body.empty() && body[body.size() - 1] == '0') body.erase(body.size() - 1);
    if (!body.empty() && body[body.size() - 1] == '.') body.erase(body.size() - 1);
    return (minus ? std::string("-") : std::string()) + body;
}

 
inline std::string ratFormat(const Rat &a, int maxDec) {
    if (a.d.isOne()) return a.n.str();
    if (maxDec < 0) maxDec = 0;
    bool neg = BigInt::Priv::N(a.n);
    BigInt an = abs(a.n);
     
    BigInt d2 = a.d;
    int c2 = 0, c5 = 0;
    BigInt two(2), five(5);
    while (d2.isOne() == false && mod(d2, two).isZero()) { d2 = div(d2, two); c2++; }
    while (d2.isOne() == false && mod(d2, five).isZero()) { d2 = div(d2, five); c5++; }
    if (d2.isOne()) {
        int need = c2 > c5 ? c2 : c5;
        if (need <= maxDec) {
            BigInt scaled = div(mul(an, BigInt(pow10str(need))), a.d);
            return insertPoint(scaled, need, neg);
        }
    }
     
    BigInt s10(pow10str(maxDec));
    BigInt t = mul(an, s10);
    BigInt q = div(t, a.d);
    BigInt r = sub(t, mul(q, a.d));
    if (cmp(mul(r, two), a.d) >= 0) q = add(q, BigInt(1));
    if (q.isZero()) return std::string("0");
    return insertPoint(q, maxDec, neg);
}

 
inline std::string ratFormatExact(const Rat &a) {
    if (a.d.isOne()) return a.n.str();
    return a.n.str() + "/" + a.d.str();
}

struct Poly {
    std::vector<std::pair<std::string, Rat> > t;

    void addTerm(const std::string &mono, const Rat &c) {
        if (ratIsZero(c)) return;
        for (std::size_t i = 0; i < t.size(); i++) {
            if (t[i].first == mono) {
                t[i].second = ratAdd(t[i].second, c);
                if (ratIsZero(t[i].second)) {
                    t.erase(t.begin() + (long)i);
                }
                return;
            }
        }
        t.push_back(std::make_pair(mono, c));
    }
};

inline std::vector<std::pair<std::string, int> > monoParse(const std::string &s) {
    std::vector<std::pair<std::string, int> > f;
    std::size_t i = 0;
    while (i < s.size()) {
        std::string name;
        while (i < s.size() && s[i] != '*' && s[i] != '^') { name.push_back(s[i]); i++; }
        int e = 1;
        if (i < s.size() && s[i] == '^') {
            i++;
            int v = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); i++; }
            e = v;
        }
        if (!name.empty() && e > 0) f.push_back(std::make_pair(name, e));
        if (i < s.size() && s[i] == '*') i++;
    }
    return f;
}

inline std::string monoBuild(const std::vector<std::pair<std::string, int> > &f) {
    std::vector<std::pair<std::string, int> > v = f;
    for (std::size_t i = 0; i + 1 < v.size(); i++)
        for (std::size_t j = 0; j + 1 < v.size() - i; j++)
            if (v[j].first > v[j + 1].first) std::swap(v[j], v[j + 1]);
    std::string s;
    for (std::size_t i = 0; i < v.size(); i++) {
        if (v[i].second <= 0) continue;
        if (!s.empty()) s.push_back('*');
        s += v[i].first;
        if (v[i].second != 1) {
            char buf[24];
            std::snprintf(buf, sizeof(buf), "^%d", v[i].second);
            s += buf;
        }
    }
    return s;
}

inline std::string monoMulText(const std::string &a, const std::string &b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    std::vector<std::pair<std::string, int> > fa = monoParse(a), fb = monoParse(b);
    for (std::size_t i = 0; i < fb.size(); i++) {
        bool hit = false;
        for (std::size_t j = 0; j < fa.size(); j++)
            if (fa[j].first == fb[i].first) { fa[j].second += fb[i].second; hit = true; break; }
        if (!hit) fa.push_back(fb[i]);
    }
    return monoBuild(fa);
}

inline int monoDegree(const std::string &m) {
    if (m.empty()) return 0;
    std::vector<std::pair<std::string, int> > f = monoParse(m);
    int d = 0;
    for (std::size_t i = 0; i < f.size(); i++) d += f[i].second;
    return d;
}

inline bool monoHasVar(const std::string &m) { return !m.empty(); }

inline Poly polyConst(const Rat &c) {
    Poly p;
    p.addTerm(std::string(), c);
    return p;
}
inline Poly polyVar(const std::string &name) {
    Poly p;
    p.addTerm(name, ratFromInt(1));
    return p;
}
inline Poly polyAdd(const Poly &a, const Poly &b) {
    Poly r = a;
    for (std::size_t i = 0; i < b.t.size(); i++) r.addTerm(b.t[i].first, b.t[i].second);
    return r;
}
inline Poly polyNeg(const Poly &a) {
    Poly r;
    for (std::size_t i = 0; i < a.t.size(); i++) r.addTerm(a.t[i].first, ratNeg(a.t[i].second));
    return r;
}
inline Poly polySub(const Poly &a, const Poly &b) { return polyAdd(a, polyNeg(b)); }
inline Poly polyScale(const Poly &a, const Rat &k) {
    Poly r;
    for (std::size_t i = 0; i < a.t.size(); i++) r.addTerm(a.t[i].first, ratMul(a.t[i].second, k));
    return r;
}
inline Poly polyMul(const Poly &a, const Poly &b) {
    Poly r;
    for (std::size_t i = 0; i < a.t.size(); i++)
        for (std::size_t j = 0; j < b.t.size(); j++)
            r.addTerm(monoMulText(a.t[i].first, b.t[j].first), ratMul(a.t[i].second, b.t[j].second));
    return r;
}
inline Poly polyPow(const Poly &a, const BigInt &e) {
     
    bool isConst = true;
    for (std::size_t i = 0; i < a.t.size(); i++)
        if (monoHasVar(a.t[i].first)) { isConst = false; break; }
    if (isConst) {
        Rat c;
        if (!a.t.empty()) c = a.t[0].second;
        return polyConst(ratPow(c, e));
    }
    long long k = 0;
    if (!GJ_::toLongLong(e, 100000LL, k))
        throw std::runtime_error("GJDJF Eval: ����ʽ��ָ��̫��");
    if (k < 0) throw std::runtime_error("GJDJF Eval: ����ʽ��֧�ָ�ָ��");
    Poly r = polyConst(ratFromInt(1));
    Poly base = a;
    while (k > 0) {
        if (k & 1) r = polyMul(r, base);
        k >>= 1;
        if (k) base = polyMul(base, base);
    }
    return r;
}
inline bool polyHasVar(const Poly &a) {
    for (std::size_t i = 0; i < a.t.size(); i++) if (monoHasVar(a.t[i].first)) return true;
    return false;
}

inline std::string polyFormat(const Poly &p) {
    if (p.t.empty()) return std::string("0");
    std::vector<std::pair<std::string, Rat> > v = p.t;
    for (std::size_t i = 0; i + 1 < v.size(); i++)
        for (std::size_t j = 0; j + 1 < v.size() - i; j++) {
            int da = monoDegree(v[j].first), db = monoDegree(v[j + 1].first);
            bool swapIt = (da < db) || (da == db && v[j].first > v[j + 1].first);
            if (swapIt) std::swap(v[j], v[j + 1]);
        }
    std::string out;
    for (std::size_t i = 0; i < v.size(); i++) {
        const std::string &mono = v[i].first;
        int sg = ratSign(v[i].second);
        Rat mag = v[i].second;
        if (sg < 0) mag = ratNeg(mag);
        bool isOne = (ratCmp(mag, ratFromInt(1)) == 0);
        if (out.empty()) { if (sg < 0) out += '-'; }
        else out += (sg < 0 ? '-' : '+');
        if (!(isOne && !mono.empty())) {
            std::string cs = ratFormatExact(mag);
            bool frac = (cs.find('/') != std::string::npos);
            if (frac && !mono.empty()) { out += '('; out += cs; out += ')'; }
            else out += cs;
            if (!mono.empty()) out += '*';
        }
        out += mono;
    }
    return out;
}

 
inline Poly polySubst(const Poly &p, const std::string &var, const Rat &val) {
    Poly r;
    for (std::size_t i = 0; i < p.t.size(); i++) {
        std::vector<std::pair<std::string, int> > f = monoParse(p.t[i].first);
        Rat c = p.t[i].second;
        std::vector<std::pair<std::string, int> > keep;
        for (std::size_t j = 0; j < f.size(); j++) {
            if (f[j].first == var) c = ratMul(c, ratPow(val, BigInt((long long)f[j].second)));
            else keep.push_back(f[j]);
        }
        r.addTerm(monoBuild(keep), c);
    }
    return r;
}

 
inline void skipWs(const std::string &s, std::size_t &i) {
    while (i < s.size()) {
        char c = s[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '_') { i++; continue; }
        break;
    }
}

[[noreturn]] inline void needPos(const std::string &s, std::size_t i, const char *msg) {
    std::size_t pos = 0;
    for (std::size_t k = 0; k < i && k < s.size(); k++)
        if (((unsigned char)s[k] & 0xC0) != 0x80) pos++;
    char buf[96];
    std::snprintf(buf, sizeof(buf), " (�� %d ���ַ���)", (int)pos + 1);
    throw std::runtime_error(std::string("GJDJF Eval: ") + msg + buf);
}

 
inline bool scanNumber(const std::string &s, std::size_t &i, Rat &out) {
    const std::size_t st = i;
    int base = 10;
    if (s[i] == '0' && i + 1 < s.size()) {
        char c1 = (char)std::tolower((unsigned char)s[i + 1]);
        if (c1 == 'x') { base = 16; i += 2; }
        else if (c1 == 'b') { base = 2; i += 2; }
        else if (c1 == 'o') { base = 8; i += 2; }
    }
    std::string ipart, fpart;
    bool dot = false;
    while (i < s.size()) {
        char ch = s[i];
        if (ch == '_') { i++; continue; }
        int d = -1;
        if (ch >= '0' && ch <= '9') d = ch - '0';
        else if (ch >= 'a' && ch <= 'f') d = ch - 'a' + 10;
        else if (ch >= 'A' && ch <= 'F') d = ch - 'A' + 10;
        if (!dot) {
            if (ch == '.' && base == 10) { dot = true; i++; continue; }
            if (d < 0 || d >= base) break;
            ipart.push_back(ch);
            i++;
        } else {
            if (d < 0 || d >= base) break;
            fpart.push_back(ch);
            i++;
        }
    }
    if (ipart.empty() && fpart.empty()) { i = st; return false; }
    BigInt iv(0);
    if (!ipart.empty()) {
        if (base == 10) {
            iv = BigInt(ipart);
        } else {
            BigInt bb((long long)base);
            for (std::size_t k = 0; k < ipart.size(); k++) {
                char ch = ipart[k];
                int d = (ch >= '0' && ch <= '9') ? (ch - '0')
                      : ((ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) : (ch - 'A' + 10));
                iv = add(mul(iv, bb), BigInt((long long)d));
            }
        }
    }
    if (fpart.empty()) { out = ratFromInt(iv); return true; }
    BigInt fv(0), sc(1);
    BigInt ten(10);
    for (std::size_t k = 0; k < fpart.size(); k++) {
        fv = add(mul(fv, ten), BigInt((long long)(fpart[k] - '0')));
        sc = mul(sc, ten);
    }
    out = ratMake(add(mul(iv, sc), fv), sc);
    return true;
}

 
inline bool exprHasVar(const std::string &s) {
    std::size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        if (std::isdigit(c)) {    
            std::size_t st = i;
            while (i < s.size() && (std::isdigit((unsigned char)s[i]) || s[i] == '_' || s[i] == '.')) i++;
            if (i == st + 1 && s[st] == '0' && i < s.size() &&
                (s[i] == 'x' || s[i] == 'X' || s[i] == 'b' || s[i] == 'B' || s[i] == 'o' || s[i] == 'O')) {
                i++;
                while (i < s.size() && (std::isalnum((unsigned char)s[i]) || s[i] == '_')) i++;
            }
            continue;
        }
        if (std::isalpha(c) || c == '_') {
            while (i < s.size() && (std::isalnum((unsigned char)s[i]) || s[i] == '_')) i++;
            std::size_t j = i;
            skipWs(s, j);
            if (j >= s.size() || s[j] != '(') return true;
            continue;
        }
        i++;
    }
    return false;
}

inline std::string topLevelCancel(const std::string &s) {
    std::vector<int> sign;
    std::vector<std::string> term;
    std::string cur;
    int curSign = 1;
    int depth = 0;
    char prev = 0;
    bool started = false;
    for (std::size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (c == '(' || c == '[' || c == '{') depth++;
        else if (c == ')' || c == ']' || c == '}') depth--;
        bool sep = false;
        if (depth == 0 && (c == '+' || c == '-')) {
            bool prevValue = (prev && (std::isdigit((unsigned char)prev) || std::isalpha((unsigned char)prev)
                                       || prev == ')' || prev == ']' || prev == '}' || prev == '!' || prev == '.'));
            if (prevValue) sep = true;
        }
        if (sep) {
            if (!cur.empty()) { sign.push_back(curSign); term.push_back(cur); cur.clear(); }
            curSign = (c == '-') ? -1 : 1;
            prev = c;
            started = true;
            continue;
        }
        cur.push_back(c);
        prev = c;
    }
    if (!cur.empty()) { sign.push_back(curSign); term.push_back(cur); }
    if (!started || term.size() < 2) return s;
    std::vector<std::string> key(term.size());
    for (std::size_t i = 0; i < term.size(); i++) {
        if (term[i].find('/') != std::string::npos) return s;
        if (term[i].find('%') != std::string::npos) return s;
        for (std::size_t j = 0; j < term[i].size(); j++)
            if (!std::isspace((unsigned char)term[i][j])) key[i].push_back(term[i][j]);
    }
    std::vector<char> used(term.size(), 0);
    bool any = false;
    for (std::size_t i = 0; i < term.size(); i++) {
        if (used[i]) continue;
        for (std::size_t j = i + 1; j < term.size(); j++) {
            if (used[j] || sign[i] == sign[j] || key[i] != key[j]) continue;
            used[i] = used[j] = 1;
            any = true;
            break;
        }
    }
    if (!any) return s;
    std::string out;
    for (std::size_t i = 0; i < term.size(); i++) {
        if (used[i]) continue;
        if (out.empty()) { if (sign[i] < 0) out += '-'; }
        else out += (sign[i] < 0) ? '-' : '+';
        out += term[i];
    }
    return out;
}
 
class Parser {
public:
    explicit Parser(const std::string &src) : s_(src), i_(0), depth_(0) {}

    Rat run() {
        Rat v = parseAdd();
        skipWs(s_, i_);
        if (i_ < s_.size()) fail("ʽ�Ӻ��滹�ж��������");
        return v;
    }

private:
    const std::string &s_;
    std::size_t i_;
    int depth_;

    void skipSpace() { skipWs(s_, i_); }

    [[noreturn]] void fail(const std::string &msg) const { needPos(s_, i_, msg.c_str()); }

    BigInt asInt(const Rat &v, const char *what) {
        if (!ratIsInt(v)) fail(std::string("���� ") + what + " ֻ������, �յ�һ��С��/����");
        return v.n;
    }

     
    Rat parseAdd() {
        Rat v = parseMul();
        for (;;) {
            skipSpace();
            if (i_ >= s_.size()) return v;
            char c = s_[i_];
            if (c != '+' && c != '-') return v;
            i_++;
            Rat r = parseMul();
            v = (c == '+') ? ratAdd(v, r) : ratSub(v, r);
        }
    }

     
    Rat parseMul() {
        Rat v = parseUnary();
        for (;;) {
            skipSpace();
            if (i_ >= s_.size()) return v;
            char c = s_[i_];
            if (c == (char)40 || c == (char)91 || c == (char)123) {    
                v = ratMul(v, parseUnary());
                continue;
            }
            if (c == '*') {
                if (i_ + 1 < s_.size() && s_[i_ + 1] == '*') return v;
                i_++;
                v = ratMul(v, parseUnary());
            } else if (c == '/') {
                i_++;
                Rat r = parseUnary();
                if (ratIsZero(r)) fail("���� 0");
                v = ratDiv(v, r);
            } else if (c == '%') {
                i_++;
                Rat r = parseUnary();
                if (ratIsZero(r)) fail("�� 0 ȡģ");
                BigInt a = asInt(v, "mod"), b = asInt(r, "mod");
                v = ratFromInt(mod(a, b));
            } else {
                return v;
            }
        }
    }

     
    Rat parseUnary() {
        skipSpace();
        if (i_ < s_.size()) {
            char c = s_[i_];
            if (c == '+') { i_++; return parseUnary(); }
            if (c == '-') { i_++; return ratNeg(parseUnary()); }
        }
        return parsePower();
    }

     
    Rat parsePower() {
        Rat base = parsePostfix();
        skipSpace();
        if (i_ < s_.size() && s_[i_] == '^') { i_++; return powerOf(base, parseUnary()); }
        if (i_ + 1 < s_.size() && s_[i_] == '*' && s_[i_ + 1] == '*') {
            i_ += 2;
            return powerOf(base, parseUnary());
        }
        return base;
    }

     
    Rat parsePostfix() {
        Rat v = parsePrimary();
        for (;;) {
            skipSpace();
            if (i_ >= s_.size() || s_[i_] != '!') return v;
            if (i_ + 1 < s_.size() && s_[i_ + 1] == '=') return v;
            i_++;
            bool twice = false;
            if (i_ < s_.size() && s_[i_] == '!') { twice = true; i_++; }
            BigInt n = asInt(v, twice ? "!!" : "!");
            if (BigInt::Priv::N(n)) fail("�׳˵Ĳ�������Ϊ����");
            if (twice) {
                long long k = 0;
                if (!GJ_::toLongLong(n, 200000LL, k)) fail("˫�׳˵Ĳ���̫��");
                BigInt r(1);
                for (long long x = k; x > 0; x -= 2) r = mul(r, BigInt(x));
                v = ratFromInt(r);
            } else {
                try {
                    v = ratFromInt(Fac(n));
                } catch (const std::exception &ex) {
                    std::string m = "�׳��㲻��: ";
                    m += ex.what();
                    fail(m);
                }
            }
        }
    }

     
    Rat parsePrimary() {
        skipSpace();
        if (i_ >= s_.size()) fail("ʽ�Ӳ�����, ��һ��������");
        char c = s_[i_];
        if (c == '(' || c == '[' || c == '{') {
            char close = (c == '(') ? ')' : (c == '[' ? ']' : '}');
            if (++depth_ > 200) fail("����Ƕ��̫��");
            i_++;
            Rat v = parseAdd();
            skipSpace();
            if (i_ >= s_.size() || s_[i_] != close) fail(std::string("��һ�������� '") + close + "'");
            i_++;
            depth_--;
            return v;
        }
        if (std::isdigit((unsigned char)c) || c == '.') {
            Rat v;
            if (!scanNumber(s_, i_, v)) fail("����д����");
            return v;
        }
        if (std::isalpha((unsigned char)c)) return parseCall();
        fail("����ֻ��д���֡�����������");
    }

     
    Rat parseCall() {
        const std::size_t st = i_;
        std::string name;
        while (i_ < s_.size()) {
            char ch = s_[i_];
            if (std::isalnum((unsigned char)ch) || ch == '_') {
                name.push_back((char)std::tolower((unsigned char)ch));
                i_++;
            } else {
                break;
            }
        }
        skipSpace();
        if (i_ >= s_.size() || s_[i_] != '(') {
            i_ = st;
            fail("����ʶ������ '" + name + "' (����ֻ��д���ֻ�������)");
        }
        i_++;
        std::vector<Rat> args;
        skipSpace();
        if (i_ < s_.size() && s_[i_] == ')') {
            i_++;
        } else {
            for (;;) {
                args.push_back(parseAdd());
                skipSpace();
                if (i_ < s_.size() && s_[i_] == ',') { i_++; continue; }
                if (i_ < s_.size() && s_[i_] == ')') { i_++; break; }
                fail("����֮��Ҫ�� ',' ����, ĩβҪ�� ')'");
            }
        }
        return apply(name, args);
    }

    void need(const std::string &n, std::size_t got, std::size_t lo, std::size_t hi) {
        if (got >= lo && got <= hi) return;
        char buf[160];
        if (lo == hi) std::snprintf(buf, sizeof(buf), "���� %s Ҫ %d ������, �յ� %d ��", n.c_str(), (int)lo, (int)got);
        else std::snprintf(buf, sizeof(buf), "���� %s Ҫ %d~%d ������, �յ� %d ��", n.c_str(), (int)lo, (int)hi, (int)got);
        fail(buf);
    }

    Rat powerOf(const Rat &b, const Rat &e) {
        if (!ratIsInt(e)) fail("ָ������������ (��֧��С������)");
        bool negExp = (cmp(e.n, BigInt(0)) < 0);
        BigInt eabs = negExp ? sub(BigInt(0), e.n) : e.n;

         
        if (b.d.isOne() && b.n.isZero() && negExp) fail("���� 0 (0 �ĸ��η�)");

         
        bool trivialBase = (b.d.isOne() && (b.n.isZero() || abs(b.n).isOne()));

         
        long long babs = 0, kk = 0;
        bool baseSmall = (b.d.isOne() && GJ_::toLongLong(abs(b.n), 1000000000LL, babs) && babs > 1);
        if (!trivialBase && !GJ_::toLongLong(eabs, 1000000000LL, kk)) {
            std::string m = "ָ��̫��";
            if (baseSmall) {
                double est = std::atof(eabs.str().c_str()) * std::log10((double)babs);
                char buf[192];
                std::snprintf(buf, sizeof(buf), ": ���Լ�� %.1e λ����, ���� %d λ (GJ_CAP_DIGITS)",
                              est, (int)GJ_CAP_DIGITS);
                m += buf;
            } else {
                m += ": ���λ��Զ������ (GJ_CAP_DIGITS)";
            }
            fail(m);
        }
        if (baseSmall && kk > 0) {
            double est = (double)kk * std::log10((double)babs);
            if (est > (double)GJ_CAP_DIGITS) {
                char buf[224];
                std::snprintf(buf, sizeof(buf), "���Լ�� %.3g λ����, �������� %d λ (GJ_CAP_DIGITS)",
                              est, (int)GJ_CAP_DIGITS);
                fail(buf);
            }
        }

        std::string key;
        bool cacheable = (b.d.isOne() && b.n.digits() <= 64);
        if (cacheable) {
            key = b.n.str();
            key += (char)124;
            key += e.n.str();
            for (std::size_t k = 0; k < powKeys_.size(); k++)
                if (powKeys_[k] == key) return powVals_[k];
        }
        Rat r;
        try {
            r = ratPow(b, e.n);
        } catch (const std::exception &ex) {
            std::string w = ex.what();
            std::string m;
            if (w.find("CAP digits") != std::string::npos) m = "�������λ������ (GJ_CAP_DIGITS), �㲻��";
            else m = std::string("�˷��㲻��: ") + w;
            fail(m);
        }
        if (cacheable) {
            powKeys_.push_back(key);
            powVals_.push_back(r);
        }
        return r;
    }

    Rat combOf(const BigInt &n, const BigInt &k) {
        long long kk = 0, nn = 0;
        if (!GJ_::toLongLong(k, 4000000LL, kk)) fail("comb �� k ̫��");
        if (!GJ_::toLongLong(n, 4000000LL, nn)) {
            if (kk > 100000) fail("comb �� n ̫��");
            BigInt r(1);
            for (long long t = 0; t < kk; t++) {
                r = mul(r, sub(n, BigInt((long long)t)));
                r = div(r, BigInt((long long)(t + 1)));
            }
            return ratFromInt(r);
        }
        if (kk > nn) return ratFromInt(0);
        if (kk > nn - kk) kk = nn - kk;
        return ratFromInt(div(prodRange(nn - kk + 1, nn), prodRange(1, kk)));
    }

    Rat apply(const std::string &n, const std::vector<Rat> &a) {
        if (n == "gcd") {
            need(n, a.size(), 1, 64);
            BigInt r = asInt(a[0], "gcd");
            for (std::size_t k = 1; k < a.size(); k++) r = Gcd(r, asInt(a[k], "gcd"));
            return ratFromInt(abs(r));
        }
        if (n == "lcm") {
            need(n, a.size(), 1, 64);
            BigInt r = asInt(a[0], "lcm");
            for (std::size_t k = 1; k < a.size(); k++) r = Lcm(r, asInt(a[k], "lcm"));
            return ratFromInt(abs(r));
        }
        if (n == "pow" || n == "power") { need(n, a.size(), 2, 2); return powerOf(a[0], a[1]); }
        if (n == "fac" || n == "factorial") {
            need(n, a.size(), 1, 1);
            BigInt v = asInt(a[0], "fac");
            if (BigInt::Priv::N(v)) fail("�׳˵Ĳ�������Ϊ����");
            try {
                return ratFromInt(Fac(v));
            } catch (const std::exception &ex) {
                std::string m = "�׳��㲻��: ";
                m += ex.what();
                fail(m);
            }
        }
        if (n == "comb" || n == "choose" || n == "binomial") {
            need(n, a.size(), 2, 2);
            BigInt x = asInt(a[0], "comb"), y = asInt(a[1], "comb");
            if (BigInt::Priv::N(x) || BigInt::Priv::N(y)) fail("comb �Ĳ�������Ϊ����");
            return combOf(x, y);
        }
        if (n == "isqrt" || n == "sqrt") {
            need(n, a.size(), 1, 1);
            if (n == "isqrt") {
                BigInt v = asInt(a[0], "isqrt");
                if (BigInt::Priv::N(v)) fail("�����Ĳ�������Ϊ����");
                return ratFromInt(Isqrt(v));
            }
             
            Rat x = a[0];
            if (ratSign(x) < 0) fail("�����Ĳ�������Ϊ����");
            if (x.n.isZero()) return x;
            BigInt sq = mul(x.n, x.d);               
            BigInt r = Isqrt(sq);
            if (cmp(mul(r, r), sq) == 0) return ratMake(r, x.d);
            BigInt scale(1);
            for (int k = 0; k < 50; k++) scale = mul(scale, BigInt(10));
            BigInt sq2 = mul(sq, mul(scale, scale));
            BigInt r2 = Isqrt(sq2);
            return ratMake(r2, mul(x.d, scale));
        }
        if (n == "abs") {
            need(n, a.size(), 1, 1);
            return ratSign(a[0]) < 0 ? ratNeg(a[0]) : a[0];
        }
        if (n == "neg") { need(n, a.size(), 1, 1); return ratNeg(a[0]); }
        if (n == "min") {
            need(n, a.size(), 1, 64);
            Rat r = a[0];
            for (std::size_t k = 1; k < a.size(); k++) if (ratCmp(a[k], r) < 0) r = a[k];
            return r;
        }
        if (n == "max") {
            need(n, a.size(), 1, 64);
            Rat r = a[0];
            for (std::size_t k = 1; k < a.size(); k++) if (ratCmp(a[k], r) > 0) r = a[k];
            return r;
        }
        if (n == "mod") {
            need(n, a.size(), 2, 2);
            if (ratIsZero(a[1])) fail("�� 0 ȡģ");
            return ratFromInt(mod(asInt(a[0], "mod"), asInt(a[1], "mod")));
        }
        if (n == "div" || n == "idiv" || n == "quot") {
            need(n, a.size(), 2, 2);
            if (ratIsZero(a[1])) fail("���� 0");
            return ratFromInt(div(asInt(a[0], "div"), asInt(a[1], "div")));
        }
        if (n == "powmod" || n == "modpow") {
            need(n, a.size(), 3, 3);
            BigInt b = asInt(a[0], "powmod"), e = asInt(a[1], "powmod"), m = asInt(a[2], "powmod");
            if (m.isZero()) fail("powmod ��ģ������ 0");
            if (BigInt::Priv::N(e)) fail("powmod ��ָ������Ϊ����");
            return ratFromInt(PowMod(b, e, m));
        }
        if (n == "isprime" || n == "prime") {
            need(n, a.size(), 1, 1);
            return ratFromInt(IsPrime(abs(asInt(a[0], "isprime"))) ? 1 : 0);
        }
        if (n == "digits" || n == "len") {
            need(n, a.size(), 1, 1);
            return ratFromInt((long long)abs(asInt(a[0], "digits")).digits());
        }
        fail("����ʶ�ĺ��� '" + n + "'");
    }

    std::vector<std::string> powKeys_;
    std::vector<Rat>        powVals_;
};

 
class PolyParser {
public:
    explicit PolyParser(const std::string &src) : s_(src), i_(0), depth_(0) {}

    Poly run() {
        Poly v = parseAdd();
        skipWs(s_, i_);
        if (i_ < s_.size()) fail("ʽ�Ӻ��滹�ж��������");
        return v;
    }

private:
    const std::string &s_;
    std::size_t i_;
    int depth_;

    [[noreturn]] void fail(const std::string &msg) const { needPos(s_, i_, msg.c_str()); }

    Poly parseAdd() {
        Poly v = parseMul();
        for (;;) {
            skipWs(s_, i_);
            if (i_ >= s_.size()) return v;
            char c = s_[i_];
            if (c != '+' && c != '-') return v;
            i_++;
            Poly r = parseMul();
            v = (c == '+') ? polyAdd(v, r) : polySub(v, r);
        }
    }

    Poly parseMul() {
        Poly v = parseUnary();
        for (;;) {
            skipWs(s_, i_);
            if (i_ >= s_.size()) return v;
            char c = s_[i_];
            bool implicit = (c == (char)40 || c == (char)91 || c == (char)123 || std::isalpha((unsigned char)c));
            if (implicit) { v = polyMul(v, parseUnary()); continue; }    
            if (c == '*') {
                if (i_ + 1 < s_.size() && s_[i_ + 1] == '*') return v;
                i_++;
                v = polyMul(v, parseUnary());
            } else if (c == '/') {
                i_++;
                Poly r = parseUnary();
                if (r.t.empty()) fail("���� 0");
                if (r.t.size() > 1) fail("����ֻ֧�ֳ��Ե���ʽ����, ��֧�ֳ��Զ���ʽ");
                std::string divisor = r.t[0].first;
                Rat kk = r.t[0].second;
                if (divisor.empty()) {
                    v = polyScale(v, ratDiv(ratFromInt(1), kk));
                } else {
                    Poly out;
                    std::vector<std::pair<std::string, int> > fm = monoParse(divisor);
                    for (std::size_t q = 0; q < v.t.size(); q++) {
                        std::vector<std::pair<std::string, int> > fa = monoParse(v.t[q].first);
                        bool ok = true;
                        for (std::size_t x = 0; x < fm.size() && ok; x++) {
                            int got = 0;
                            for (std::size_t y = 0; y < fa.size(); y++)
                                if (fa[y].first == fm[x].first) got = fa[y].second;
                            if (got < fm[x].second) { ok = false; break; }
                            for (std::size_t y = 0; y < fa.size(); y++)
                                if (fa[y].first == fm[x].first) fa[y].second -= fm[x].second;
                        }
                        if (!ok) fail("��������ָ�����, ���򵵲�֧��");
                        out.addTerm(monoBuild(fa), ratDiv(v.t[q].second, kk));
                    }
                    v = out;
                }
            } else {
                return v;
            }
        }
    }

    Poly parseUnary() {
        skipWs(s_, i_);
        if (i_ < s_.size()) {
            char c = s_[i_];
            if (c == '+') { i_++; return parseUnary(); }
            if (c == '-') { i_++; return polyNeg(parseUnary()); }
        }
        return parsePower();
    }

    Poly parsePower() {
        Poly base = parsePrimary();
        skipWs(s_, i_);
        if (i_ < s_.size() && s_[i_] == '^') {
            i_++;
            skipWs(s_, i_);
            Rat e;
            const std::size_t st = i_;
            bool neg = false;
            if (i_ < s_.size() && s_[i_] == '-') { neg = true; i_++; }
            if (i_ >= s_.size() || !scanNumber(s_, i_, e) || !ratIsInt(e)) {
                i_ = st;
                fail("����ʽ��ָ������������");
            }
            if (neg) fail("���򵵲�֧�ָ�ָ�� (��õ���ʽ)");
            return polyPow(base, e.n);
        }
        return base;
    }

    Poly parsePrimary() {
        skipWs(s_, i_);
        if (i_ >= s_.size()) fail("ʽ�Ӳ�����, ��һ��������");
        char c = s_[i_];
        if (c == '(' || c == '[' || c == '{') {
            char close = (c == '(') ? ')' : (c == '[' ? ']' : '}');
            if (++depth_ > 200) fail("����Ƕ��̫��");
            i_++;
            Poly v = parseAdd();
            skipWs(s_, i_);
            if (i_ >= s_.size() || s_[i_] != close) fail(std::string("��һ�������� '") + close + "'");
            i_++;
            depth_--;
            return v;
        }
        if (std::isdigit((unsigned char)c) || c == '.') {
            Rat v;
            if (!scanNumber(s_, i_, v)) fail("����д����");
            return polyConst(v);
        }
        if (std::isalpha((unsigned char)c)) {
            const std::size_t st = i_;
            std::string name;
            while (i_ < s_.size() && (std::isalnum((unsigned char)s_[i_]) || s_[i_] == '_')) {
                name.push_back(s_[i_]);
                i_++;
            }
            std::size_t j = i_;
            skipWs(s_, j);
            if (j < s_.size() && s_[j] == '(') {
                i_ = st;
                fail("���򵵲�֧�ֺ������� ' " + name + " '");
            }
            return polyVar(name);
        }
        fail("����ֻ��д���֡�����������");
    }
};

}  

inline BigInt Eval(const std::string &expr) {
    std::string s = GJ_EXPR::normalizeAscii(expr);
    s = GJ_EXPR::topLevelCancel(s);
    if (s.empty()) return BigInt(0);
    if (GJ_EXPR::exprHasVar(s))
        throw std::runtime_error("GJDJF Eval: ʽ�����б���, ���ܵ���ֵ�� (�� Simplify / Subs)");
    GJ_EXPR::Parser p(s);
    GJ_EXPR::Rat v = p.run();
    if (!GJ_EXPR::ratIsInt(v))
        throw std::runtime_error("GJDJF Eval: �����������, �� EvalStr ȡС���� EvalFrac ȡ����");
    return v.n;
}
inline BigInt Eval(const char *expr) { return Eval(std::string(expr ? expr : "")); }

 
inline std::string EvalStr(const std::string &expr, int maxDec) {
    try {
        std::string s = GJ_EXPR::normalizeAscii(expr);
        s = GJ_EXPR::topLevelCancel(s);
        if (s.empty()) return std::string("0");
        if (GJ_EXPR::exprHasVar(s)) {
            GJ_EXPR::PolyParser pp(s);
            GJ_EXPR::Poly poly = pp.run();
            if (GJ_EXPR::polyHasVar(poly)) return GJ_EXPR::polyFormat(poly);
            GJ_EXPR::Rat v;
            for (std::size_t i = 0; i < poly.t.size(); i++) v = GJ_EXPR::ratAdd(v, poly.t[i].second);
            return GJ_EXPR::ratFormat(v, maxDec);
        }
        GJ_EXPR::Parser p(s);
        GJ_EXPR::Rat v = p.run();
        return GJ_EXPR::ratFormat(v, maxDec);
    } catch (const std::exception &ex) {
        return std::string("ERR: ") + ex.what();
    }
}
inline std::string EvalStr(const std::string &expr) { return EvalStr(expr, 50); }
inline std::string EvalStr(const char *expr) { return EvalStr(std::string(expr ? expr : ""), 50); }

 
inline std::string EvalFrac(const std::string &expr) {
    try {
        std::string s = GJ_EXPR::normalizeAscii(expr);
        s = GJ_EXPR::topLevelCancel(s);
        if (s.empty()) return std::string("0");
        if (GJ_EXPR::exprHasVar(s))
            throw std::runtime_error("GJDJF Eval: ʽ�����б���, ���ܵ���ֵ�� (�� Simplify / Subs)");
        GJ_EXPR::Parser p(s);
        return GJ_EXPR::ratFormatExact(p.run());
    } catch (const std::exception &ex) {
        return std::string("ERR: ") + ex.what();
    }
}
inline std::string EvalFrac(const char *expr) { return EvalFrac(std::string(expr ? expr : "")); }

 
inline std::string Simplify(const std::string &expr) {
    try {
        std::string s = GJ_EXPR::normalizeAscii(expr);
        GJ_EXPR::PolyParser pp(s);
        GJ_EXPR::Poly poly = pp.run();
        if (!GJ_EXPR::polyHasVar(poly)) {
            GJ_EXPR::Rat v;
            for (std::size_t i = 0; i < poly.t.size(); i++) v = GJ_EXPR::ratAdd(v, poly.t[i].second);
            return GJ_EXPR::ratFormat(v, 50);
        }
        return GJ_EXPR::polyFormat(poly);
    } catch (const std::exception &ex) {
        return std::string("ERR: ") + ex.what();
    }
}
inline std::string Simplify(const char *expr) { return Simplify(std::string(expr ? expr : "")); }

 
inline std::string Subs(const std::string &expr, const std::string &var, const std::string &value) {
    try {
        std::string s = GJ_EXPR::normalizeAscii(expr);
        std::string vs = GJ_EXPR::normalizeAscii(value);
        GJ_EXPR::Parser vp(vs);
        GJ_EXPR::Rat val = vp.run();
        GJ_EXPR::PolyParser pp(s);
        GJ_EXPR::Poly poly = GJ_EXPR::polySubst(pp.run(), var, val);
        if (GJ_EXPR::polyHasVar(poly)) return GJ_EXPR::polyFormat(poly);
        GJ_EXPR::Rat r;
        for (std::size_t i = 0; i < poly.t.size(); i++) r = GJ_EXPR::ratAdd(r, poly.t[i].second);
        return GJ_EXPR::ratFormat(r, 50);
    } catch (const std::exception &ex) {
        return std::string("ERR: ") + ex.what();
    }
}
inline std::string Subs(const char *expr, const char *var, const char *value) {
    return Subs(std::string(expr ? expr : ""), std::string(var ? var : ""), std::string(value ? value : ""));
}

inline BigInt::BigInt(unsigned long long v) : len(1), neg(false) {
    d.assign(2, 0);
    if (v) *this = BigInt(std::to_string(v));
}
inline std::string BigInt::toDec() const { return str(); }
inline bool BigInt::isNeg() const { return neg && !isZero(); }
inline bool BigInt::isEven() const { return isZero() || !isOdd(); }

inline BigInt negate(const BigInt &a) { return -a; }
inline BigInt addSmall(const BigInt &a, unsigned long long m) {
    BigInt b(std::to_string((unsigned long long)m));
    return add(a, b);
}
inline BigInt modPos(const BigInt &a, const BigInt &m) {
    BigInt r = mod(a, m);
    if (BigInt::Priv::N(r) && !r.isZero()) r = add(r, m);
    return r;
}
inline void divmod(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    q = div(a, b);
    r = mod(a, b);
}
inline BigInt gcd(const BigInt &a, const BigInt &b) { return Gcd(a, b); }
inline BigInt gcdBinary(const BigInt &a, const BigInt &b) { return Gcd(a, b); }
inline BigInt gcdLehmer(const BigInt &a, const BigInt &b) { return Gcd(a, b); }
inline BigInt egcd(const BigInt &a, const BigInt &b, BigInt &x, BigInt &y) {
    BigInt aa = GJ_::absVal(a), bb = GJ_::absVal(b);
    BigInt g = Egcd(aa, bb, x, y);
    if (BigInt::Priv::N(g)) {
        g = negate(g);
        if (!x.isZero()) x = negate(x);
        if (!y.isZero()) y = negate(y);
    }
    if (BigInt::Priv::N(a) && !x.isZero()) x = negate(x);
    if (BigInt::Priv::N(b) && !y.isZero()) y = negate(y);
    return g;
}
inline bool modInverse(const BigInt &a, const BigInt &m, BigInt &inv) { return ModInverse(a, m, inv); }
inline bool isProbablePrime(const BigInt &n, int = 25) { return IsPrime(n); }
inline bool isprime(const BigInt &n) { return IsPrime(n); }
inline BigInt nextPrime(const BigInt &n) { return NextPrime(n); }

inline BigInt decPow2(size_t s) {
    BigInt r(1), b(2);
    size_t k = s;
    while (k) {
        if (k & 1u) r = mul(r, b);
        k >>= 1;
        if (k) b = mul(b, b);
    }
    return r;
}
 
// ---------- ��λ��λ��ȡ����������ں˱���ͬ���� ----------
inline BigInt shlBits(const BigInt &a, size_t s) {
    if (a.isZero() || s == 0) return a;
    return mul(a, decPow2(s));
}
inline BigInt shrBits(const BigInt &a, size_t s) {
    if (a.isZero() || s == 0) return a;
    BigInt aa = abs(a), q, r;
    divmodAbs(aa, decPow2(s), q, r);
    if (BigInt::Priv::N(a) && !q.isZero()) BigInt::Priv::N(q) = true;
    return q;
}
inline size_t decApproxBits(const BigInt &a) {
    int dg = a.digits();
    if (dg <= 1) return 0;
    return (size_t)((double)(dg - 1) * 3.3219280948873623) + 1;
}
inline size_t decBitLengthImpl(const BigInt &a) {
    BigInt b = abs(a);
    if (b.isZero()) return 0;
    int L = BigInt::Priv::L(b);
    const u32vec &d = BigInt::Priv::D(b);
    long double lg;
    if (L >= 2) {
        long double hi = (long double)d[(size_t)L] * 1e9L + (long double)d[(size_t)(L - 1)];
        lg = log2l(hi) + (long double)(L - 2) * 29.897352853986263L;
    } else {
        lg = log2l((long double)d[1]);
    }
    long double fl = floorl(lg);
    long double frac = lg - fl;
    if (frac > 1e-6L && frac < 1.0L - 1e-6L) return (size_t)fl + 1;
    size_t g = (size_t)fl;
    BigInt p = decPow2(g);
    if (cmpAbs(b, p) < 0) {
        while (g > 0) { BigInt h = shrBits(p, 1); if (cmpAbs(b, h) >= 0) break; p = h; g--; }
        return g + 1;
    }
    while (true) { p = shlBits(p, 1); g++; if (cmpAbs(b, p) < 0) return g; }
}
inline unsigned long long decCtzImpl(const BigInt &a) {
    BigInt b = abs(a);
    if (b.isZero()) return 0;
    int L = BigInt::Priv::L(b);
    const u32vec &d = BigInt::Priv::D(b);
    int j = 1;
    while (j < L && d[(size_t)j] == 0) j++;
    unsigned long long low = 0, mul = 1;
    for (int i = j; i <= L && i <= j + 2; i++) {
        low += (unsigned long long)d[(size_t)i] * mul;
        mul *= 1000000000ULL;
    }
    if (low != 0) return (unsigned long long)(j - 1) * 9ULL + (unsigned long long)__builtin_ctzll(low);
    size_t lo = (size_t)(j - 1) * 9, hi = b.bitLength();
    while (lo + 1 < hi) {
        size_t mid = lo + (hi - lo) / 2;
        BigInt q, r; divmodAbs(b, decPow2(mid), q, r);
        if (r.isZero()) lo = mid; else hi = mid;
    }
    return lo;
}
inline bool BigInt::getBit(size_t i) const {
    if (i >= decBitLengthImpl(*this)) return false;
    BigInt q = shrBits(abs(*this), i);
    return q.isOdd();
}
inline size_t BigInt::bitLength() const { return decBitLengthImpl(*this); }
inline unsigned long long BigInt::ctz() const { return decCtzImpl(*this); }
inline void BigInt::shlBitsInPlace(size_t s) { *this = shlBits(*this, s); }
inline void BigInt::shrBitsInPlace(size_t s) { *this = shrBits(*this, s); }

}   
#else

// ============================================================
// �������ںˣ�base 2^64 little-endian limb + ����λ
// ============================================================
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
#include <memory>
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

// ---- GJ_PORT_P3: 跨平台线程/核/暂停/亲和性/对齐与 64x64->128 封装 ----
#include <cstddef>
#if defined(__linux__)
#include <sched.h>
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif
typedef uint64_t GjCpuMask;
inline unsigned gjHardwareThreads() {
    unsigned hc = std::thread::hardware_concurrency();
    return hc ? hc : 1u;
}
inline void gjCpuPause() {
#if (defined(__x86_64__) || defined(__i386__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
    __asm__ __volatile__("pause");
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ __volatile__("yield");
#else
    std::this_thread::yield();
#endif
}
inline bool gjPinCurrentThread(GjCpuMask mask) {
#if defined(_WIN32)
    if (!mask) return false;
    return SetThreadAffinityMask(GetCurrentThread(), (GjCpuMask)mask) != 0;
#elif defined(__linux__)
    if (!mask || sizeof(cpu_set_t) * 8 < 64) return false;
    cpu_set_t set; CPU_ZERO(&set);
    for (int b = 0; b < 64; b++) if (mask & (1ULL << b)) CPU_SET(b, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
    (void)mask; return false; // macOS/BSD 等无公开绑核接口：安全回退不绑核
#endif
}
namespace gjport {
typedef uint64_t u64;
inline u64 mul128(u64 a, u64 b, u64 &hi) {
#if defined(_MSC_VER) && defined(_M_X64)
    return _umul128(a, b, &hi);
#else
    unsigned __int128 p = (unsigned __int128)a * b;
    hi = (u64)(p >> 64);
    return (u64)p;
#endif
}
inline u64 addCarry(u64 a, u64 b, u64 cin, u64 &sum) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    return _addcarry_u64((unsigned char)cin, a, b, (unsigned __int64*)&sum);
#else
    unsigned __int128 s = (unsigned __int128)a + b + cin;
    sum = (u64)s;
    return (u64)(s >> 64);
#endif
}
inline void *alignedAlloc(size_t size, size_t align) {
    if (align < sizeof(void*)) align = sizeof(void*);
#if defined(_WIN32)
    return _aligned_malloc(size, align);
#else
    void *p = nullptr;
    if (posix_memalign(&p, align, size) != 0) return nullptr;
    return p;
#endif
}
inline void alignedFree(void *p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace gjport

// ---- GJ_PORT_P3: 线程本地块缓存；默认通用 thread_local，Windows TEB 仅可选加速 ----
// Windows x64 TEB gs:0x1480 直读需显式打开 GJBIN_USE_TEB_FASTPATH=1；关闭时所有平台走标准 thread_local。
struct GjAllocHdr { size_t bytes; size_t pad; };
#ifndef GJBIN_USE_TEB_FASTPATH
#define GJBIN_USE_TEB_FASTPATH 0
#endif
#if GJBIN_USE_TEB_FASTPATH && defined(_WIN64) && (defined(__x86_64__) || defined(__amd64__)) && defined(__GNUC__)
static inline DWORD gjallocTlsIndex() {
    static const DWORD idx = (DWORD)TlsAlloc();
    return idx;
}
static inline void *gjallocGet() {
    DWORD idx = gjallocTlsIndex();
    if (idx >= 64) return nullptr;
    void *r;
    __asm__("movq %%gs:0x1480(,%1,8), %0" : "=r"(r) : "r"((unsigned long long)idx));
    return r;
}
static inline void gjallocSet(void *p) {
    DWORD idx = gjallocTlsIndex();
    if (idx >= 64) return;
    __asm__("movq %0, %%gs:0x1480(,%1,8)" :: "r"(p), "r"((unsigned long long)idx) : "memory");
}
#else
static inline void *&gjallocSlotRef() { static thread_local void *slot = nullptr; return slot; }
static inline void *gjallocGet() { return gjallocSlotRef(); }
static inline void gjallocSet(void *p) { gjallocSlotRef() = p; }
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
            // TLS �����������������ȡ��һ�鲻��ֱ��ײ operator new
            GjAllocHdr *head = (GjAllocHdr*)gjallocGet();
            if (head && head->bytes == bytes) {
                gjallocSet((void*)head->pad);
                head->pad = 0;
                return (T*)(head + 1);
            }
            GjAllocHdr *prev = nullptr, *bestPrev = nullptr, *best = nullptr;
            GjAllocHdr *cur = head;
            int steps = 0;
            while (cur && steps < 4) {
                GjAllocHdr *nxt = (GjAllocHdr*)cur->pad;
                if (cur->bytes >= bytes && (!best || cur->bytes < best->bytes)) {
                    best = cur; bestPrev = prev;
                    if (cur->bytes == bytes) break; // ��ȷƥ��ֱ��ȡ������ɨ������������
                }
                prev = cur; cur = nxt; steps++;
            }
            if (best) {
                if (bestPrev) bestPrev->pad = (size_t)((GjAllocHdr*)best->pad);
                else gjallocSet((void*)(GjAllocHdr*)best->pad);
                best->pad = 0;
                return (T*)(best + 1);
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
            GjAllocHdr *head = (GjAllocHdr*)gjallocGet();
            GjAllocHdr *cur = head;
            int cnt = 0;
            // ���� 4 �飨ÿ�� <= 1 MiB������ <= 4 MiB������ʱ��̭��ɿ飬�Ѹ��ͷŵĿ�Ż����ף�
            // ��֤��������/�ͷ�ͬһ��Сʼ���������ף���ɨ������
            while (cur && cnt < 4) { cnt++; cur = (GjAllocHdr*)cur->pad; }
            if (cnt >= 4) {
                GjAllocHdr *prev = nullptr, *node = head;
                for (int i = 0; i < 3 && node; i++) { prev = node; node = (GjAllocHdr*)node->pad; }
                if (prev && node) {
                    prev->pad = 0;
                    ::operator delete((void*)node);
                }
            }
            h->pad = (size_t)head;
            gjallocSet(h);
            return;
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
#endif

// GJ_PORT_P0/P1: 基线不再全局抬到 AVX2；运行期按 CPUID/XGETBV 选特化核。
#if (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <cpuid.h>
#endif
#if defined(__x86_64__) && defined(__GNUC__) && defined(_WIN32) && !defined(GJ_DISABLE_WIN_ASM)
#define GJ_WIN64_GNU_ASM 1
#else
#define GJ_WIN64_GNU_ASM 0
#endif
namespace gjcpu {
// 能力位图（保留 r7/r8 位序，新增高位）:
// bit0 AVX1/OSXSAVE-YMM, bit1 AVX2, bit2 BMI2, bit3 ADX, bit4 SSE2, bit5 AVX512F+OS-ZMM
enum Cap : unsigned {
    CAP_AVX1 = 1u << 0, CAP_AVX2 = 1u << 1, CAP_BMI2 = 1u << 2, CAP_ADX = 1u << 3,
    CAP_SSE2 = 1u << 4, CAP_AVX512F = 1u << 5,
    CAP_ALL_SIMD = CAP_AVX1 | CAP_AVX2 | CAP_SSE2 | CAP_AVX512F
};
enum BackendId { BE_SCALAR = 0, BE_SSE2 = 1, BE_AVX1 = 2, BE_AVX2 = 3, BE_AVX512 = 4 };
struct BackendDesc { int id; const char *name; unsigned need; };
inline const BackendDesc *backendTable(size_t &count) {
    static const BackendDesc tab[] = {
        {BE_SCALAR, "scalar", 0},
        {BE_SSE2,   "sse2",   CAP_SSE2},
        {BE_AVX1,   "avx1",   CAP_AVX1 | CAP_SSE2},
        {BE_AVX2,   "avx2",   CAP_AVX2 | CAP_AVX1 | CAP_SSE2},
        {BE_AVX512, "avx512", CAP_AVX512F | CAP_AVX2 | CAP_AVX1 | CAP_SSE2}
    };
    count = sizeof(tab) / sizeof(tab[0]);
    return tab;
}
inline unsigned detectMask() {
    unsigned m = 0;
#if (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ __volatile__("cpuid" : "=a"(eax) : "a"(0) : "ebx", "ecx", "edx");
    const unsigned maxLeaf = eax;
    if (maxLeaf < 1) return m;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1), "c"(0));
    const bool osxsave = ((ecx >> 27) & 1u) != 0;
    const bool avxbit  = ((ecx >> 28) & 1u) != 0;
    const bool sse2bit = ((edx >> 26) & 1u) != 0;
    unsigned long long xcr0 = 0;
    if (osxsave) {
        unsigned lo = 0, hi = 0;
        __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        xcr0 = ((unsigned long long)hi << 32) | lo;
    }
    if (sse2bit) m |= CAP_SSE2;
    const bool avxOk = osxsave && avxbit && ((xcr0 & 0x6ULL) == 0x6ULL);
    const bool zmmOk = osxsave && ((xcr0 & 0xE6ULL) == 0xE6ULL);
    if (avxOk) m |= CAP_AVX1;
    if (maxLeaf >= 7) {
        __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7), "c"(0));
        if (((ebx >> 5) & 1u) && avxOk) m |= CAP_AVX2;
        if ((ebx >> 8) & 1u) m |= CAP_BMI2;
        if ((ebx >> 19) & 1u) m |= CAP_ADX;
        if (((ebx >> 16) & 1u) && zmmOk) m |= CAP_AVX512F;
    }
#endif
    return m;
}
inline const char *requestedEnv() {
    const char *f = std::getenv("GJ_FORCE_BACKEND");
    return f ? f : "";
}
inline unsigned caps() {
    static const unsigned m = []() {
        unsigned v = detectMask();
        const char *f = requestedEnv();
        if (f && *f && std::strcmp(f, "auto") != 0) {
            if (std::strcmp(f, "scalar") == 0) {
                v = 0;
            } else if (std::strcmp(f, "sse2") == 0) {
                v = (v & CAP_SSE2) ? CAP_SSE2 : 0;
            } else if (std::strcmp(f, "avx1") == 0) {
                unsigned keep = v & (CAP_SSE2 | CAP_AVX1);
                v = ((keep & CAP_AVX1) == CAP_AVX1 && (keep & CAP_SSE2)) ? keep : ((v & CAP_SSE2) ? CAP_SSE2 : 0);
            } else if (std::strcmp(f, "avx2") == 0) {
                unsigned keep = v & (CAP_SSE2 | CAP_AVX1 | CAP_AVX2 | CAP_BMI2 | CAP_ADX);
                if ((keep & (CAP_SSE2 | CAP_AVX1 | CAP_AVX2)) == (CAP_SSE2 | CAP_AVX1 | CAP_AVX2)) v = keep;
                else if ((keep & (CAP_SSE2 | CAP_AVX1)) == (CAP_SSE2 | CAP_AVX1)) v = keep & ~(CAP_AVX2 | CAP_BMI2 | CAP_ADX);
                else v = (keep & CAP_SSE2) ? CAP_SSE2 : 0;
            } else if (std::strcmp(f, "avx512") == 0) {
                // 不支持 AVX512 时保留已探测能力，安全回退到当前最高可用后端
                if (!(v & CAP_AVX512F)) v &= ~CAP_AVX512F;
            } else {
                // 非法值：按 auto 处理（保留探测结果）
            }
        }
        return v;
    }();
    return m;
}
inline bool hasSse2() { return (caps() & CAP_SSE2) != 0; }
inline bool hasAvx1() { return (caps() & CAP_AVX1) != 0; }
inline bool hasAvx2() { return (caps() & (CAP_AVX1 | CAP_AVX2)) == (CAP_AVX1 | CAP_AVX2); }
inline bool hasAvx512() { return (caps() & (CAP_AVX512F | CAP_AVX2 | CAP_AVX1 | CAP_SSE2)) == (CAP_AVX512F | CAP_AVX2 | CAP_AVX1 | CAP_SSE2); }
inline bool hasBmi2() { return (caps() & CAP_BMI2) != 0; }
inline bool hasAdx()  { return (caps() & CAP_ADX) != 0; }
inline int activeBackend() {
    const unsigned m = caps();
    if (hasAvx512()) return BE_AVX512;
    if (hasAvx2()) return BE_AVX2;
    if (hasAvx1() && hasSse2()) return BE_AVX1;
    if (hasSse2()) return BE_SSE2;
    return BE_SCALAR;
}
inline const char *backendName() {
    size_t n = 0; const BackendDesc *t = backendTable(n);
    int id = activeBackend();
    for (size_t i = 0; i < n; i++) if (t[i].id == id) return t[i].name;
    return "scalar";
}
inline const char *requestedBackend() {
    const char *f = requestedEnv();
    return (f && *f) ? f : "auto";
}
} // namespace gjcpu

// ------------------------------------------------------------
//  CUDA / GPU ���У������� limb �棬Ĭ�ϲ����ã�
// ------------------------------------------------------------
// GJBIN_ENABLE_CUDA : �� 1 �Ű� GPU �ӿڱ��ͷ�ļ�����ʱ�����
//                    dashu_bin_cuda.cu һ�������򣨻��������� obj����
//                    ���������ڻᱨ�Ҳ��� gjbin_cuda_* ���š�
//                    �� 0��Ĭ�ϣ�ʱͷ�ļ���ȫ�԰������� CUDA ������
// ����ʱ���� gjbin_cuda_g_enabled Ĭ�� 0���رգ���
//                    ����ͨ������* / sqr / powMod ...��ʱ������ GPU ������
//                    ��Ҫʱ�� gjbin::Gpu::Enable()���� SetEnabled(true)��
//                    ���Զ�������Disable() ��ʱ�ػ� CPU��
// GJBIN_CUDA_MIN_LIMBS : �Զ������ż����� NTT �任���� n��u32 �֣�2 ���ݣ�
//                    �ƣ�Ĭ�� 16384��Լ 5 ��λʮ���ƣ������� RTX 5060 ʵ�⣺
//                    2 ��λ CPU 0.18ms / GPU 0.42ms��5 ��λ 0.76/0.46��
//                    10 ��λ 2.32/0.62��20 ��λ 6.75/1.09�����ż�ȡ 16384
//                    ��n��16384 �� ��5 ��λ���Զ��� GPU������ CPU ���죩��
// GJBIN_CUDA_BATCH_MAX : �����ӿ�Ĭ�Ϸ����С��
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

#if GJ_WIN64_GNU_ASM
#include <immintrin.h>
#endif

// GJ-ASM v0.1 opt-in bridge (see asm/gj_asm.h): when defined, the low-level
// gjbin_* wrappers below route through the unified SysV-ABI GJ-ASM library
// (link asm/gj_asm_x86_64.S on x86-64, or use its scalar backend elsewhere).
// Undefined by default: r9 behaviour and single-header builds are unchanged.
#if defined(GJ_BIN_USE_GJ_ASM)
#include "asm/gj_asm.h"
#endif

namespace gjbin {

typedef uint64_t u64;
typedef uint32_t u32;
typedef unsigned __int128 u128;
typedef int64_t i64;
typedef __int128 i128;
#if GJ_WIN64_GNU_ASM
extern "C" {
u64 gjbin_add_n(u64 *r, const u64 *a, const u64 *b, size_t n);
u64 gjbin_sub_n(u64 *r, const u64 *a, const u64 *b, size_t n);
u64 gjbin_mul_1(u64 *r, const u64 *a, size_t n, u64 c);
}
#endif

extern "C" {
u64 gjbin_add_n(u64 *r, const u64 *a, const u64 *b, size_t n);
u64 gjbin_sub_n(u64 *r, const u64 *a, const u64 *b, size_t n);
u64 gjbin_add_nc(u64 *r, const u64 *a, const u64 *b, size_t n, u64 cin);
u64 gjbin_sub_nc(u64 *r, const u64 *a, const u64 *b, size_t n, u64 bin);
}
#if defined(GJ_BIN_USE_GJ_ASM)
extern "C" u64 gjbin_add_n(u64 *r, const u64 *a, const u64 *b, size_t n) {
    return ::gjasm::add_n(r, a, b, n);
}
extern "C" u64 gjbin_sub_n(u64 *r, const u64 *a, const u64 *b, size_t n) {
    return ::gjasm::sub_n(r, a, b, n);
}
extern "C" u64 gjbin_add_nc(u64 *r, const u64 *a, const u64 *b, size_t n, u64 cin) {
    return ::gjasm::add_nc(r, a, b, n, cin);
}
extern "C" u64 gjbin_sub_nc(u64 *r, const u64 *a, const u64 *b, size_t n, u64 bin) {
    return ::gjasm::sub_nc(r, a, b, n, bin);
}
#elif !GJ_WIN64_GNU_ASM
extern "C" u64 gjbin_add_n(u64 *r, const u64 *a, const u64 *b, size_t n) {
    u64 c = 0;
    for (size_t i = 0; i < n; i++) {
        u128 t = (u128)a[i] + b[i] + c;
        r[i] = (u64)t; c = (u64)(t >> 64);
    }
    return c;
}
extern "C" u64 gjbin_sub_n(u64 *r, const u64 *a, const u64 *b, size_t n) {
    u64 br = 0;
    for (size_t i = 0; i < n; i++) {
        u64 av = a[i], bv = b[i];
        u64 t = av - bv; u64 b1 = (av < bv);
        u64 t2 = t - br; u64 b2 = (t < br);
        r[i] = t2; br = b1 | b2;
    }
    return br;
}
extern "C" u64 gjbin_add_nc(u64 *r, const u64 *a, const u64 *b, size_t n, u64 cin) {
    u64 c = cin & 1u;
    for (size_t i = 0; i < n; i++) {
        u128 t = (u128)a[i] + b[i] + c;
        r[i] = (u64)t; c = (u64)(t >> 64);
    }
    return c;
}
extern "C" u64 gjbin_sub_nc(u64 *r, const u64 *a, const u64 *b, size_t n, u64 bin) {
    u64 br = bin & 1u;
    for (size_t i = 0; i < n; i++) {
        u64 av = a[i], bv = b[i];
        u64 t = av - bv; u64 b1 = (av < bv);
        u64 t2 = t - br; u64 b2 = (t < br);
        r[i] = t2; br = b1 | b2;
    }
    return br;
}
#endif

// GJ_PORT_P1: runtime BMI2+ADX gate for Win64 asm primitives.
#if 1
#if GJ_WIN64_GNU_ASM
extern "C" {
u64 gjasm_addmul1u(u64 *r, const u64 *a, size_t n, u64 b);
u64 gjasm_submul1u(u64 *un, const u64 *v, size_t n, u64 q);
u64 gjasm_submul_ret(u64 *un, const u64 *v, size_t n, u64 q);
u64 gjasm_mul_1(u64 *r, const u64 *a, size_t n, u64 c);
void gjasm_mul_basecase(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
void gjasm_kara_finish(u64 *p1, size_t p1len, const u64 *high, size_t highLen, u64 *out, size_t outLen);
u64 gjasm_lin_sub(u64 *r, const u64 *a, const u64 *b, size_t n, u64 ca, u64 cb);
void gjasm_lin_add(u64 *r, const u64 *a, const u64 *b, size_t n, u64 ca, u64 cb);
int gjasm_lehmer2_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, size_t n, u64 a00, u64 a01, u64 a10, u64 a11);
int gjasm_lehmer2_add_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, size_t n, u64 a00, u64 a01, u64 a10, u64 a11);
}
inline bool gj_fastMulAsm() { return gjcpu::hasBmi2() && gjcpu::hasAdx(); }
#else
inline bool gj_fastMulAsm() { return false; }
#endif

extern "C" u64 gjbin_addmul1u(u64 *r, const u64 *a, size_t n, u64 b) {
#if defined(GJ_BIN_USE_GJ_ASM)
    return ::gjasm::addmul_1(r, a, n, b);
#else
#if GJ_WIN64_GNU_ASM
    if (gj_fastMulAsm()) return gjasm_addmul1u(r, a, n, b);
#endif
    u128 c = 0;
    for (size_t i = 0; i < n; i++) {
        u128 t = (u128)a[i] * b + r[i] + c;
        r[i] = (u64)t;
        c = t >> 64;
    }
    return (u64)c;
#endif
}

extern "C" u64 gjbin_submul1u(u64 *un, const u64 *v, size_t n, u64 q) {
#if defined(GJ_BIN_USE_GJ_ASM)
    // n+1-limb form: subtract q*v from un[0..n], return 0/1 final borrow.
    return ::gjasm::submul1u(un, v, n, q);
#else
#if GJ_WIN64_GNU_ASM
    if (gj_fastMulAsm()) return gjasm_submul1u(un, v, n, q);
#endif
    u64 hi = 0, borrow = 0;
    for (size_t i = 0; i < n; i++) {
        u128 p = (u128)q * v[i] + hi;
        u64 plo = (u64)p;
        hi = (u64)(p >> 64);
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
#endif
}

extern "C" u64 gjbin_submul_ret(u64 *un, const u64 *v, size_t n, u64 q) {
#if defined(GJ_BIN_USE_GJ_ASM)
    return ::gjasm::submul_1(un, v, n, q);
#else
#if GJ_WIN64_GNU_ASM
    if (gj_fastMulAsm()) return gjasm_submul_ret(un, v, n, q);
#endif
    u64 hi = 0, borrow = 0;
    for (size_t i = 0; i < n; i++) {
        u128 p = (u128)q * v[i] + hi;
        u64 plo = (u64)p;
        hi = (u64)(p >> 64);
        u64 t = un[i];
        u64 d = t - plo;
        u64 b1 = (t < plo);
        u64 d2 = d - borrow;
        u64 b2 = (d < borrow);
        un[i] = d2;
        borrow = b1 | b2;
    }
    return hi + borrow;
#endif
}

extern "C" u64 gjbin_mul_1(u64 *r, const u64 *a, size_t n, u64 c) {
#if defined(GJ_BIN_USE_GJ_ASM)
    return ::gjasm::mul_1(r, a, n, c);
#else
#if GJ_WIN64_GNU_ASM
    if (gj_fastMulAsm()) return gjasm_mul_1(r, a, n, c);
#endif
    u64 carry = 0;
    for (size_t i = 0; i < n; i++) {
        u128 t = (u128)a[i] * c + carry;
        r[i] = (u64)t;
        carry = (u64)(t >> 64);
    }
    return carry;
#endif
}

extern "C" void gjbin_mul_basecase(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb) {
#if defined(GJ_BIN_USE_GJ_ASM)
    if (na == 0 || nb == 0) {
        if (na + nb) std::memset(r, 0, (na + nb) * sizeof(u64));
        return;
    }
    ::gjasm::mul_basecase(r, a, na, b, nb);
    return;
#else
#if GJ_WIN64_GNU_ASM
    if (na == 0 || nb == 0) {
        if (na + nb) std::memset(r, 0, (na + nb) * sizeof(u64));
        return;
    }
    if (gj_fastMulAsm()) { gjasm_mul_basecase(r, a, na, b, nb); return; }
#endif
    std::memset(r, 0, (na + nb) * sizeof(u64));
    for (size_t i = 0; i < na; i++) {
        u64 ai = a[i];
        u64 carry = 0;
        size_t j = 0;
        for (; j < nb; j++) {
            u128 cur = (u128)ai * b[j] + r[i + j] + carry;
            r[i + j] = (u64)cur;
            carry = (u64)(cur >> 64);
        }
        size_t k = i + j;
        while (carry && k < na + nb) {
            u128 cur = (u128)r[k] + carry;
            r[k] = (u64)cur;
            carry = (u64)(cur >> 64);
            k++;
        }
    }
#endif
}

extern "C" void gjbin_kara_finish(u64 *p1, size_t p1len, const u64 *high, size_t highLen, u64 *out, size_t outLen) {
#if defined(GJ_BIN_USE_GJ_ASM)
    ::gjasm::kara_finish(p1, p1len, high, highLen, out, outLen);
    return;
#else
#if GJ_WIN64_GNU_ASM
    if (gj_fastMulAsm()) { gjasm_kara_finish(p1, p1len, high, highLen, out, outLen); return; }
#endif
    size_t n1 = (highLen < p1len) ? highLen : p1len;
    u64 borrow = 0, carry = 0;
    for (size_t i = 0; i < n1; i++) {
        u64 pv = p1[i], hv = high[i];
        u64 d0 = pv - hv;
        u64 b0 = (pv < hv);
        u64 d = d0 - borrow;
        u64 b1 = (d0 < borrow);
        borrow = b0 | b1;
        u128 s = (u128)out[i] + d + carry;
        out[i] = (u64)s;
        carry = (u64)(s >> 64);
    }
    for (size_t i = n1; i < p1len; i++) {
        u64 d0 = p1[i];
        u64 b0 = (d0 < borrow);
        u64 d = d0 - borrow;
        borrow = b0;
        u128 s = (u128)out[i] + d + carry;
        out[i] = (u64)s;
        carry = (u64)(s >> 64);
    }
    for (size_t i = p1len; carry && i < outLen; i++) {
        u128 s = (u128)out[i] + carry;
        out[i] = (u64)s;
        carry = (u64)(s >> 64);
    }
#endif
}

extern "C" u64 gjbin_lin_sub(u64 *r, const u64 *a, const u64 *b, size_t n, u64 ca, u64 cb) {
#if defined(GJ_BIN_USE_GJ_ASM)
    return ::gjasm::lin_sub(r, a, b, n, ca, cb);
#else
#if GJ_WIN64_GNU_ASM
    if (gj_fastMulAsm()) return gjasm_lin_sub(r, a, b, n, ca, cb);
#endif
    u64 ca_hi = 0, cb_hi = 0, borrow = 0;
    for (size_t i = 0; i < n; i++) {
        u128 pa = (u128)a[i] * ca + ca_hi;
        u64 alo = (u64)pa;
        ca_hi = (u64)(pa >> 64);
        u128 pb = (u128)b[i] * cb + cb_hi;
        u64 blo = (u64)pb;
        cb_hi = (u64)(pb >> 64);
        u64 d0 = alo - blo;
        u64 b1 = (alo < blo);
        u64 d = d0 - borrow;
        u64 b2 = (d0 < borrow);
        r[i] = d;
        borrow = b1 | b2;
    }
    return ca_hi - cb_hi - borrow;
#endif
}

extern "C" void gjbin_lin_add(u64 *r, const u64 *a, const u64 *b, size_t n, u64 ca, u64 cb) {
#if defined(GJ_BIN_USE_GJ_ASM)
    ::gjasm::lin_add(r, a, b, n, ca, cb);
    return;
#else
    // r9 Win64 fast asm had a carry-propagation defect on multi-limb inputs
    // (verified against exact big-integer arithmetic); use the verified C++ path.
    u64 carry = 0, top = 0;
    for (size_t i = 0; i < n; i++) {
        u128 p1 = (u128)a[i] * ca;
        u128 p2 = (u128)b[i] * cb;
        u64 l1 = (u64)p1, h1 = (u64)(p1 >> 64);
        u64 l2 = (u64)p2, h2 = (u64)(p2 >> 64);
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
#endif
}

extern "C" int gjbin_lehmer2_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, size_t n,
                                u64 a00, u64 a01, u64 a10, u64 a11) {
    if (n == 0) { ox[0] = 0; oy[0] = 0; return 1; }
#if defined(GJ_BIN_USE_GJ_ASM)
    return ::gjasm::lehmer2_eq(ox, oy, x, y, n, a00, a01, a10, a11);
#else
#if GJ_WIN64_GNU_ASM
    if (gj_fastMulAsm()) return gjasm_lehmer2_eq(ox, oy, x, y, n, a00, a01, a10, a11);
#endif
    i64 cx = 0, cy = 0;
    for (size_t i = 0; i < n; i++) {
        u128 dx = (u128)a00 * x[i] - (u128)a01 * y[i] + (u128)(i128)cx;
        ox[i] = (u64)dx;
        cx = (i64)(u64)(dx >> 64);
        u128 dy = (u128)a11 * y[i] - (u128)a10 * x[i] + (u128)(i128)cy;
        oy[i] = (u64)dy;
        cy = (i64)(u64)(dy >> 64);
    }
    ox[n] = (u64)cx;
    oy[n] = (u64)cy;
    return (cx >= 0 && cy >= 0) ? 1 : 0;
#endif
}

extern "C" int gjbin_lehmer2_add_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, size_t n,
                                    u64 a00, u64 a01, u64 a10, u64 a11) {
    if (n == 0) { ox[0] = 0; oy[0] = 0; return 1; }
#if defined(GJ_BIN_USE_GJ_ASM)
    return ::gjasm::lehmer2_add_eq(ox, oy, x, y, n, a00, a01, a10, a11);
#else
#if GJ_WIN64_GNU_ASM
    if (gj_fastMulAsm()) return gjasm_lehmer2_add_eq(ox, oy, x, y, n, a00, a01, a10, a11);
#endif
    u64 cx = 0, cy = 0;
    for (size_t i = 0; i < n; i++) {
        u128 tx = (u128)a00 * x[i] + (u128)a01 * y[i] + cx;
        ox[i] = (u64)tx;
        cx = (u64)(tx >> 64);
        u128 ty = (u128)a11 * y[i] + (u128)a10 * x[i] + cy;
        oy[i] = (u64)ty;
        cy = (u64)(ty >> 64);
    }
    ox[n] = cx;
    oy[n] = cy;
    return 1;
#endif
}
#endif

#if 1
// ============================================================
// GJ_PORT_P1/P2: 多版本整数内核 + 运行期分派表
//   add/sub: scalar -> sse2 -> avx2 -> avx512f（AVX1 不硬套 256 位整数加）
//   xor:     scalar -> sse2 -> avx1(浮点域 vxorps) -> avx2 -> avx512f
//   shl/shr: scalar -> avx2 -> avx512f（SSE2/AVX1 无 64 位逐 lane 可变移位）
// 所有 SIMD 核以 __attribute__((target(...))) 单独编译，基线代码不抬 ISA。
// 返回值 ~0ULL 表示块内出现进位/借位传播候选，分派器回退到下一层（安全）。
// ============================================================
static const size_t GJBIN_SSE2_MIN = 64;        // 实测 SSE2 加/减慢于 Win64 asm 标量，仅强制 sse2 或通用标量路径启用
static const size_t GJBIN_AVX2_MIN = 1024;      // 实测 n<=512 与标量往返，n>=1024 起稳定胜出
static const size_t GJBIN_AVX512_MIN = 256;     // 未在真实 AVX512 机实测（待验），保守阈值
static const size_t GJBIN_XOR_SSE2_MIN = 32;
static const size_t GJBIN_XOR_AVX1_MIN = 32;
static const size_t GJBIN_XOR_AVX2_MIN = 64;
static const size_t GJBIN_XOR_AVX512_MIN = 64;
static const size_t GJBIN_SHIFT_SSE2_MIN = 64;
static const size_t GJBIN_SHIFT_AVX2_MIN = 1024;
static const size_t GJBIN_SHIFT_AVX512_MIN = 256;

static inline u64 gjbin_scalar_add_n(u64 *r, const u64 *a, const u64 *b, size_t n) {
#if GJ_WIN64_GNU_ASM
    return gjbin_add_n(r, a, b, n);
#else
    u64 c = 0;
    for (size_t i = 0; i < n; i++) {
        u128 t = (u128)a[i] + b[i] + c;
        r[i] = (u64)t; c = (u64)(t >> 64);
    }
    return c;
#endif
}
static inline u64 gjbin_scalar_sub_n(u64 *r, const u64 *a, const u64 *b, size_t n) {
#if GJ_WIN64_GNU_ASM
    return gjbin_sub_n(r, a, b, n);
#else
    u64 br = 0;
    for (size_t i = 0; i < n; i++) {
        u64 av = a[i], bv = b[i];
        u64 t = av - bv; u64 b1 = (av < bv);
        u64 t2 = t - br; u64 b2 = (t < br);
        r[i] = t2; br = b1 | b2;
    }
    return br;
#endif
}
static inline void gjbin_scalar_xor_bits(u64 *dst, const u64 *a, const u64 *b, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = a[i] ^ b[i];
}
static inline void gjbin_scalar_shl_bits(u64 *dst, const u64 *src, size_t n, int bs) {
    dst[0] = src[0] << bs;
    for (size_t i = 1; i < n; i++) dst[i] = (src[i] << bs) | (src[i - 1] >> (64 - bs));
    dst[n] = src[n - 1] >> (64 - bs);
}
static inline void gjbin_scalar_shr_bits(u64 *dst, const u64 *src, size_t n, int bs) {
    for (size_t i = 0; i + 1 < n; i++) dst[i] = (src[i] >> bs) | (src[i + 1] << (64 - bs));
    dst[n - 1] = src[n - 1] >> bs;
}

#if (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
alignas(16) static const u64 GJ_CV16[4][2] = {
    {0, 0}, {1, 0}, {0, 1}, {1, 1}
};
__attribute__((target("sse2"), noinline, unused))
static __m128i gj_sse2_lt64(__m128i x, __m128i y) {
    // SSE2 无 64 位有符号比较(pcmpgtq 属 SSE4.2)：拆成 32 位无符号比较
    const __m128i s = _mm_set1_epi32((int)0x80000000u);
    __m128i xh = _mm_xor_si128(_mm_shuffle_epi32(x, _MM_SHUFFLE(3, 3, 1, 1)), s);
    __m128i yh = _mm_xor_si128(_mm_shuffle_epi32(y, _MM_SHUFFLE(3, 3, 1, 1)), s);
    __m128i xl = _mm_xor_si128(_mm_shuffle_epi32(x, _MM_SHUFFLE(2, 2, 0, 0)), s);
    __m128i yl = _mm_xor_si128(_mm_shuffle_epi32(y, _MM_SHUFFLE(2, 2, 0, 0)), s);
    __m128i hiLt = _mm_cmpgt_epi32(yh, xh);
    __m128i hiEq = _mm_cmpeq_epi32(xh, yh);
    __m128i loLt = _mm_cmpgt_epi32(yl, xl);
    return _mm_or_si128(hiLt, _mm_and_si128(hiEq, loLt));
}
__attribute__((target("sse2"), noinline, unused))
static __m128i gj_sse2_eq64(__m128i x, __m128i y) {
    return _mm_and_si128(_mm_cmpeq_epi32(x, y),
        _mm_and_si128(_mm_cmpeq_epi32(_mm_shuffle_epi32(x, _MM_SHUFFLE(3, 2, 1, 0)),
                                      _mm_shuffle_epi32(y, _MM_SHUFFLE(3, 2, 1, 0))),
                      _mm_cmpeq_epi32(_mm_shuffle_epi32(x, _MM_SHUFFLE(2, 3, 0, 1)),
                                      _mm_shuffle_epi32(y, _MM_SHUFFLE(2, 3, 0, 1)))));
}
__attribute__((target("sse2"), noinline, unused))
static u64 gjbin_add_n_sse2_core(u64 *r, const u64 *a, const u64 *b, size_t n) {
    const __m128i ones = _mm_set1_epi64x(-1);
    __m128i pacc = _mm_setzero_si128();
    size_t i = 0;
    u64 cin = 0;
    for (; i + 2 <= n; i += 2) {
        __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
        __m128i sv = _mm_add_epi64(va, vb);
        __m128i gv = gj_sse2_lt64(sv, va);
        pacc = _mm_or_si128(pacc, gj_sse2_eq64(sv, ones));
        unsigned gm = (unsigned)_mm_movemask_pd(_mm_castsi128_pd(gv)) & 3u;
        unsigned cm = (gm << 1) | (unsigned)cin;
        sv = _mm_add_epi64(sv, _mm_load_si128((const __m128i *)(const void *)GJ_CV16[cm & 3u]));
        _mm_storeu_si128((__m128i *)(void *)(r + i), sv);
        cin = gm >> 1;
    }
    if (_mm_movemask_pd(_mm_castsi128_pd(pacc)) != 0) return ~0ULL;
    for (; i < n; i++) {
        u128 t = (u128)a[i] + b[i] + cin;
        r[i] = (u64)t; cin = (u64)(t >> 64);
    }
    return cin;
}
__attribute__((target("sse2"), noinline, unused))
static u64 gjbin_sub_n_sse2_core(u64 *r, const u64 *a, const u64 *b, size_t n) {
    const __m128i zero = _mm_setzero_si128();
    __m128i pacc = _mm_setzero_si128();
    size_t i = 0;
    u64 bin = 0;
    for (; i + 2 <= n; i += 2) {
        __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
        __m128i dv = _mm_sub_epi64(va, vb);
        __m128i gv = gj_sse2_lt64(va, vb);
        pacc = _mm_or_si128(pacc, gj_sse2_eq64(dv, zero));
        unsigned gm = (unsigned)_mm_movemask_pd(_mm_castsi128_pd(gv)) & 3u;
        unsigned cm = (gm << 1) | (unsigned)bin;
        dv = _mm_sub_epi64(dv, _mm_load_si128((const __m128i *)(const void *)GJ_CV16[cm & 3u]));
        _mm_storeu_si128((__m128i *)(void *)(r + i), dv);
        bin = gm >> 1;
    }
    if (_mm_movemask_pd(_mm_castsi128_pd(pacc)) != 0) return ~0ULL;
    for (; i < n; i++) {
        u64 av = a[i], bv = b[i];
        u64 t = av - bv; u64 b1 = (av < bv);
        u64 t2 = t - bin; u64 b2 = (t < bin);
        r[i] = t2; bin = b1 | b2;
    }
    return bin;
}
__attribute__((target("sse2"), noinline, unused))
static void gjbin_xor_sse2_core(u64 *dst, const u64 *a, const u64 *b, size_t n) {
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        __m128i x = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i y = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
        _mm_storeu_si128((__m128i *)(void *)(dst + i), _mm_xor_si128(x, y));
    }
    for (; i < n; i++) dst[i] = a[i] ^ b[i];
}

alignas(32) static const u64 GJ_CV32[32][4] = {
    {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0}, {1, 1, 0, 0},
    {0, 0, 1, 0}, {1, 0, 1, 0}, {0, 1, 1, 0}, {1, 1, 1, 0},
    {0, 0, 0, 1}, {1, 0, 0, 1}, {0, 1, 0, 1}, {1, 1, 0, 1},
    {0, 0, 1, 1}, {1, 0, 1, 1}, {0, 1, 1, 1}, {1, 1, 1, 1},
    {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0}, {1, 1, 0, 0},
    {0, 0, 1, 0}, {1, 0, 1, 0}, {0, 1, 1, 0}, {1, 1, 1, 0},
    {0, 0, 0, 1}, {1, 0, 0, 1}, {0, 1, 0, 1}, {1, 1, 0, 1},
    {0, 0, 1, 1}, {1, 0, 1, 1}, {0, 1, 1, 1}, {1, 1, 1, 1},
};
__attribute__((target("avx2"), noinline, unused))
static u64 gjbin_add_n_avx2_core(u64 *r, const u64 *a, const u64 *b, size_t n) {
    const __m256i sign = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    const __m256i ones = _mm256_set1_epi64x(-1);
    __m256i pacc = _mm256_setzero_si256();
    size_t i = 0;
    u64 cin = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        __m256i sv = _mm256_add_epi64(va, vb);
        __m256i gv = _mm256_cmpgt_epi64(_mm256_xor_si256(va, sign), _mm256_xor_si256(sv, sign));
        pacc = _mm256_or_si256(pacc, _mm256_cmpeq_epi64(sv, ones));
        unsigned gm = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(gv));
        unsigned cm = (gm << 1) | (unsigned)cin;
        sv = _mm256_add_epi64(sv, _mm256_load_si256((const __m256i *)(const void *)GJ_CV32[cm]));
        _mm256_storeu_si256((__m256i *)(void *)(r + i), sv);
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
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        __m256i dv = _mm256_sub_epi64(va, vb);
        __m256i gv = _mm256_cmpgt_epi64(_mm256_xor_si256(vb, sign), _mm256_xor_si256(va, sign));
        pacc = _mm256_or_si256(pacc, _mm256_cmpeq_epi64(dv, zero));
        unsigned gm = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(gv));
        unsigned cm = (gm << 1) | (unsigned)bin;
        dv = _mm256_sub_epi64(dv, _mm256_load_si256((const __m256i *)(const void *)GJ_CV32[cm]));
        _mm256_storeu_si256((__m256i *)(void *)(r + i), dv);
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
__attribute__((target("avx"), noinline, unused))
static void gjbin_xor_avx1_core(u64 *dst, const u64 *a, const u64 *b, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256 x = _mm256_loadu_ps((const float *)(const void *)(a + i));
        __m256 y = _mm256_loadu_ps((const float *)(const void *)(b + i));
        __m256 z = _mm256_xor_ps(x, y);
        _mm256_storeu_ps((float *)(void *)(dst + i), z);
    }
    for (; i < n; i++) dst[i] = a[i] ^ b[i];
}
__attribute__((target("avx2"), noinline, unused))
static void gjbin_xor_avx2_core(u64 *dst, const u64 *a, const u64 *b, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i y = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), _mm256_xor_si256(x, y));
    }
    for (; i < n; i++) dst[i] = a[i] ^ b[i];
}
__attribute__((target("avx512f"), noinline, unused))
static void gjbin_xor_avx512_core(u64 *dst, const u64 *a, const u64 *b, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i x = _mm512_loadu_si512((const void *)(a + i));
        __m512i y = _mm512_loadu_si512((const void *)(b + i));
        _mm512_storeu_si512((void *)(dst + i), _mm512_xor_si512(x, y));
    }
    for (; i < n; i++) dst[i] = a[i] ^ b[i];
}
__attribute__((target("avx512f"), noinline, unused))
static u64 gjbin_add_n_avx512_core(u64 *r, const u64 *a, const u64 *b, size_t n) {
    const __m512i ones = _mm512_set1_epi64(-1);
    const __m512i addOne = _mm512_set1_epi64(1);
    __mmask8 pacc = 0;
    size_t i = 0;
    u64 cin = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __m512i sv = _mm512_add_epi64(va, vb);
        __mmask8 gm = _mm512_cmp_epu64_mask(sv, va, _MM_CMPINT_LT);
        pacc |= _mm512_cmpeq_epi64_mask(sv, ones);
        __mmask8 cm = (__mmask8)((gm << 1) | (__mmask8)cin);
        sv = _mm512_mask_add_epi64(sv, cm, sv, addOne);
        _mm512_storeu_si512((void *)(r + i), sv);
        cin = (u64)(gm >> 7);
    }
    if (pacc) return ~0ULL;
    for (; i < n; i++) {
        u128 t = (u128)a[i] + b[i] + cin;
        r[i] = (u64)t; cin = (u64)(t >> 64);
    }
    return cin;
}
__attribute__((target("avx512f"), noinline, unused))
static u64 gjbin_sub_n_avx512_core(u64 *r, const u64 *a, const u64 *b, size_t n) {
    const __m512i one = _mm512_set1_epi64(1);
    __mmask8 pacc = 0;
    size_t i = 0;
    u64 bin = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __m512i dv = _mm512_sub_epi64(va, vb);
        __mmask8 gm = _mm512_cmp_epu64_mask(va, vb, _MM_CMPINT_LT);
        pacc |= _mm512_cmpeq_epi64_mask(dv, _mm512_setzero_si512());
        __mmask8 cm = (__mmask8)((gm << 1) | (__mmask8)bin);
        dv = _mm512_mask_sub_epi64(dv, cm, dv, one);
        _mm512_storeu_si512((void *)(r + i), dv);
        bin = (u64)(gm >> 7);
    }
    if (pacc) return ~0ULL;
    for (; i < n; i++) {
        u64 av = a[i], bv = b[i];
        u64 t = av - bv; u64 b1 = (av < bv);
        u64 t2 = t - bin; u64 b2 = (t < bin);
        r[i] = t2; bin = b1 | b2;
    }
    return bin;
}
__attribute__((target("avx2"), noinline, unused))
static void gjbin_shl_bits_avx2_core(u64 *dst, const u64 *src, size_t n, int bs) {
    __m256i vbs = _mm256_set1_epi64x((long long)bs);
    __m256i vrb = _mm256_set1_epi64x((long long)(64 - bs));
    dst[0] = src[0] << bs;
    size_t i = 1;
    for (; i + 4 <= n; i += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(src + i));
        __m256i p = _mm256_loadu_si256((const __m256i *)(const void *)(src + i - 1));
        __m256i o = _mm256_or_si256(_mm256_sllv_epi64(v, vbs), _mm256_srlv_epi64(p, vrb));
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), o);
    }
    for (; i < n; i++) dst[i] = (src[i] << bs) | (src[i - 1] >> (64 - bs));
    dst[n] = src[n - 1] >> (64 - bs);
}
__attribute__((target("avx2"), noinline, unused))
static void gjbin_shr_bits_avx2_core(u64 *dst, const u64 *src, size_t n, int bs) {
    __m256i vbs = _mm256_set1_epi64x((long long)bs);
    __m256i vrb = _mm256_set1_epi64x((long long)(64 - bs));
    size_t i = 0;
    for (; i + 4 < n; i += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(src + i));
        __m256i hi = _mm256_loadu_si256((const __m256i *)(const void *)(src + i + 1));
        __m256i o = _mm256_or_si256(_mm256_srlv_epi64(v, vbs), _mm256_sllv_epi64(hi, vrb));
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), o);
    }
    for (; i + 1 < n; i++) dst[i] = (src[i] >> bs) | (src[i + 1] << (64 - bs));
    dst[n - 1] = src[n - 1] >> bs;
}
__attribute__((target("avx512f"), noinline, unused))
static void gjbin_shl_bits_avx512_core(u64 *dst, const u64 *src, size_t n, int bs) {
    __m512i vbs = _mm512_set1_epi64((long long)bs);
    __m512i vrb = _mm512_set1_epi64((long long)(64 - bs));
    dst[0] = src[0] << bs;
    size_t i = 1;
    for (; i + 8 <= n; i += 8) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i p = _mm512_loadu_si512((const void *)(src + i - 1));
        __m512i o = _mm512_or_si512(_mm512_sllv_epi64(v, vbs), _mm512_srlv_epi64(p, vrb));
        _mm512_storeu_si512((void *)(dst + i), o);
    }
    for (; i < n; i++) dst[i] = (src[i] << bs) | (src[i - 1] >> (64 - bs));
    dst[n] = src[n - 1] >> (64 - bs);
}
__attribute__((target("avx512f"), noinline, unused))
static void gjbin_shr_bits_avx512_core(u64 *dst, const u64 *src, size_t n, int bs) {
    __m512i vbs = _mm512_set1_epi64((long long)bs);
    __m512i vrb = _mm512_set1_epi64((long long)(64 - bs));
    size_t i = 0;
    for (; i + 8 < n; i += 8) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i hi = _mm512_loadu_si512((const void *)(src + i + 1));
        __m512i o = _mm512_or_si512(_mm512_srlv_epi64(v, vbs), _mm512_sllv_epi64(hi, vrb));
        _mm512_storeu_si512((void *)(dst + i), o);
    }
    for (; i + 1 < n; i++) dst[i] = (src[i] >> bs) | (src[i + 1] << (64 - bs));
    dst[n - 1] = src[n - 1] >> bs;
}
#endif // x86_64 SIMD

typedef u64 (*GjBinAddSubFn)(u64 *, const u64 *, const u64 *, size_t);
typedef void (*GjBinXorFn)(u64 *, const u64 *, const u64 *, size_t);
typedef void (*GjBinShiftFn)(u64 *, const u64 *, size_t, int);
struct GjBinAddSubDesc { int backend; const char *name; size_t minLimbs; GjBinAddSubFn fn; };
struct GjBinXorDesc { int backend; const char *name; size_t minLimbs; GjBinXorFn fn; };
struct GjBinShiftDesc { int backend; const char *name; size_t minLimbs; GjBinShiftFn fn; };

static const GjBinAddSubDesc GJ_ADD_TABLE[] = {
#if (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
    {gjcpu::BE_AVX512, "avx512", GJBIN_AVX512_MIN, gjbin_add_n_avx512_core},
    {gjcpu::BE_AVX2,   "avx2",   GJBIN_AVX2_MIN,   gjbin_add_n_avx2_core},
    {gjcpu::BE_SSE2,   "sse2",   GJBIN_SSE2_MIN,   gjbin_add_n_sse2_core},
#endif
    {gjcpu::BE_SCALAR, "scalar", 0,                gjbin_scalar_add_n},
};
static const GjBinAddSubDesc GJ_SUB_TABLE[] = {
#if (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
    {gjcpu::BE_AVX512, "avx512", GJBIN_AVX512_MIN, gjbin_sub_n_avx512_core},
    {gjcpu::BE_AVX2,   "avx2",   GJBIN_AVX2_MIN,   gjbin_sub_n_avx2_core},
    {gjcpu::BE_SSE2,   "sse2",   GJBIN_SSE2_MIN,   gjbin_sub_n_sse2_core},
#endif
    {gjcpu::BE_SCALAR, "scalar", 0,                gjbin_scalar_sub_n},
};
static const GjBinXorDesc GJ_XOR_TABLE[] = {
#if (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
    {gjcpu::BE_AVX512, "avx512", GJBIN_XOR_AVX512_MIN, gjbin_xor_avx512_core},
    {gjcpu::BE_AVX2,   "avx2",   GJBIN_XOR_AVX2_MIN,   gjbin_xor_avx2_core},
    {gjcpu::BE_AVX1,   "avx1",   GJBIN_XOR_AVX1_MIN,   gjbin_xor_avx1_core},
    {gjcpu::BE_SSE2,   "sse2",   GJBIN_XOR_SSE2_MIN,   gjbin_xor_sse2_core},
#endif
    {gjcpu::BE_SCALAR, "scalar", 0,                    gjbin_scalar_xor_bits},
};
static const GjBinShiftDesc GJ_SHL_TABLE[] = {
#if (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
    {gjcpu::BE_AVX512, "avx512", GJBIN_SHIFT_AVX512_MIN, gjbin_shl_bits_avx512_core},
    {gjcpu::BE_AVX2,   "avx2",   GJBIN_SHIFT_AVX2_MIN,   gjbin_shl_bits_avx2_core},
#endif
    {gjcpu::BE_SCALAR, "scalar", 0,                      gjbin_scalar_shl_bits},
};
static const GjBinShiftDesc GJ_SHR_TABLE[] = {
#if (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
    {gjcpu::BE_AVX512, "avx512", GJBIN_SHIFT_AVX512_MIN, gjbin_shr_bits_avx512_core},
    {gjcpu::BE_AVX2,   "avx2",   GJBIN_SHIFT_AVX2_MIN,   gjbin_shr_bits_avx2_core},
#endif
    {gjcpu::BE_SCALAR, "scalar", 0,                      gjbin_scalar_shr_bits},
};

static inline u64 gjbin_add_n_fast(u64 *r, const u64 *a, const u64 *b, size_t n) {
#if GJ_WIN64_GNU_ASM
    // Win64 的 adc 标量汇编在所有尺寸都快于当前 AVX2 进位链核，直接走它避免表分发开销。
    return gjbin_add_n(r, a, b, n);
#else
    if (n <= GJBIN_SSE2_MIN) return gjbin_scalar_add_n(r, a, b, n);
    const int be = gjcpu::activeBackend();
    for (size_t k = 0; k < sizeof(GJ_ADD_TABLE) / sizeof(GJ_ADD_TABLE[0]); k++) {
        const GjBinAddSubDesc &e = GJ_ADD_TABLE[k];
        if (e.backend != be || n < e.minLimbs) continue;
        u64 c = e.fn(r, a, b, n);
        if (c != ~0ULL) return c;
    }
    return gjbin_scalar_add_n(r, a, b, n);
#endif
}
static inline u64 gjbin_sub_n_fast(u64 *r, const u64 *a, const u64 *b, size_t n) {
#if GJ_WIN64_GNU_ASM
    return gjbin_sub_n(r, a, b, n);
#else
    if (n <= GJBIN_SSE2_MIN) return gjbin_scalar_sub_n(r, a, b, n);
    const int be = gjcpu::activeBackend();
    for (size_t k = 0; k < sizeof(GJ_SUB_TABLE) / sizeof(GJ_SUB_TABLE[0]); k++) {
        const GjBinAddSubDesc &e = GJ_SUB_TABLE[k];
        if (e.backend != be || n < e.minLimbs) continue;
        u64 c = e.fn(r, a, b, n);
        if (c != ~0ULL) return c;
    }
    return gjbin_scalar_sub_n(r, a, b, n);
#endif
}
static inline void gjbin_xor_bits(u64 *dst, const u64 *a, const u64 *b, size_t n) {
    const int be = gjcpu::activeBackend();
    for (size_t k = 0; k < sizeof(GJ_XOR_TABLE) / sizeof(GJ_XOR_TABLE[0]); k++) {
        const GjBinXorDesc &e = GJ_XOR_TABLE[k];
        if (e.backend != be || n < e.minLimbs) continue;
        e.fn(dst, a, b, n); return;
    }
    gjbin_scalar_xor_bits(dst, a, b, n);
}
static inline void gjbin_shl_bits_fast(u64 *dst, const u64 *src, size_t n, int bs) {
    if (bs == 0) { for (size_t i = 0; i <= n; i++) dst[i] = src[i]; return; }
    const int be = gjcpu::activeBackend();
    for (size_t k = 0; k < sizeof(GJ_SHL_TABLE) / sizeof(GJ_SHL_TABLE[0]); k++) {
        const GjBinShiftDesc &e = GJ_SHL_TABLE[k];
        if (e.backend != be || n < e.minLimbs) continue;
        e.fn(dst, src, n, bs); return;
    }
    gjbin_scalar_shl_bits(dst, src, n, bs);
}
static inline void gjbin_shr_bits_fast(u64 *dst, const u64 *src, size_t n, int bs) {
    if (bs == 0) { for (size_t i = 0; i < n; i++) dst[i] = src[i]; return; }
    const int be = gjcpu::activeBackend();
    for (size_t k = 0; k < sizeof(GJ_SHR_TABLE) / sizeof(GJ_SHR_TABLE[0]); k++) {
        const GjBinShiftDesc &e = GJ_SHR_TABLE[k];
        if (e.backend != be || n < e.minLimbs) continue;
        e.fn(dst, src, n, bs); return;
    }
    gjbin_scalar_shr_bits(dst, src, n, bs);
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

// 128/64 �޷��ų�����hi < d������ divq �� #DE���������̣�rem ���������
inline u64 div128by64(u64 hi, u64 lo, u64 d, u64 &rem) {
#if (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
    u64 q;
    __asm__("divq %%rcx" : "=a"(q), "=d"(rem) : "a"(lo), "d"(hi), "c"(d) : "cc");
    return q;
#else
    u128 cur = ((u128)hi << 64) | (u128)lo;
    rem = (u64)(cur % d);
    return (u64)(cur / d);
#endif
}
// �ж� q * b <= a��q<2^64, b<2^128, a<2^128������ 64 λ�ֿ�˱��� 128 λ���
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
// 64 λС�̳�����ǰ�� n/d < 8����֧less 3 λ�ָ���
static inline u64 div1Small(u64 n, u64 d, u64 &rem) {
    u64 r = n, q = 0, m;
    m = 0 - (u64)((r >> 2) >= d); r -= (d << 2) & m; q |= 4 & m;
    m = 0 - (u64)((r >> 1) >= d); r -= (d << 1) & m; q |= 2 & m;
    m = 0 - (u64)(r >= d);        r -= d & m;        q |= 1 & m;
    rem = r; return q;
}
// GMP hgcd2 ��� 128/128 ��λ���ࣺ���� q=floor(n/d)��n ��Ϊ������
// ǰ�� n>=d��n��d �� 64 λ���� 0���� < 2^64��
static inline u64 div2_rem128(u128 &n, u128 d) {
    u64 n1 = (u64)(n >> 64), n0 = (u64)n;
    u64 d1 = (u64)(d >> 64), d0 = (u64)d;
    int dcnt = clz64(d1) - clz64(n1);
    u64 dd1, dd0;
    if (dcnt == 0) { dd1 = d1; dd0 = d0; }
    else {
        dd1 = (d1 << dcnt) | (d0 >> (64 - dcnt));
        dd0 = d0 << dcnt;
    }
    u64 q = 0;
    do {
        q <<= 1;
        u64 mask;
        if (n1 == dd1) mask = 0 - (u64)(n0 >= dd0);
        else           mask = 0 - (u64)(n1 > dd1);
        q -= mask;
        u64 s0 = dd0 & mask, s1 = dd1 & mask;
        u64 t0 = n0 - s0;
        u64 br = (n0 < s0) ? 1ULL : 0ULL;
        n0 = t0;
        n1 = n1 - s1 - br;
        dd0 = (dd1 << 63) | (dd0 >> 1);
        dd1 >>= 1;
    } while (dcnt--);
    n = ((u128)n1 << 64) | n0;
    return q;
}
// 64x64 -> �з��� 128��q �޷��š�m �з��ţ�
static inline i128 mul_q_i64(u64 q, i64 m) {
    u64 am = (m < 0) ? (0ULL - (u64)m) : (u64)m;
    u128 p = (u128)q * am;
    return (m < 0) ? -(i128)p : (i128)p;
}
// 128/128 ������������������ǰ����a / b < 2^64��
// ��Сʱ�ø� 64 λ��֧lessС�̹�����У�������̻��˹�һ��Ӳ�� divq��
inline u64 divmod128Fast(u128 a, u128 b, u128 &remOut) {
    u64 ah = (u64)(a >> 64), al = (u64)a;
    u64 bh = (u64)(b >> 64), bl = (u64)b;
    if (bh == 0) {
        u64 rem;
        u64 q = div128by64(ah, al, bl, rem);
        remOut = rem;
        return q;
    }
    if ((ah >> 3) < bh) {                         // �� 64 λ��ֵ�� <= 7
        u64 remH;
        u64 q = div1Small(ah, bh, remH);
        while (q && !mul64x128Le(q, b, a)) q--;
        u128 rem = a - (u128)q * b;
        while (rem >= b) { q++; rem -= b; }
        remOut = rem;
        return q;
    }
    int sh = clz64(bh);
    u64 a2, a1, b1;
    if (sh == 0) {
        a2 = 0; a1 = ah; b1 = bh;
    } else {
        a2 = ah >> (64 - sh);
        a1 = (ah << sh) | (al >> (64 - sh));
        b1 = (bh << sh) | (bl >> (64 - sh));
    }
    u64 q;
    if (a2 >= b1) {
        q = ~0ULL;
    } else {
        u64 rem;
        q = div128by64(a2, a1, b1, rem);
    }
    while (q && !mul64x128Le(q, b, a)) q--;
    u128 rem = a - (u128)q * b;
    while (rem >= b) { q++; rem -= b; }
    remOut = rem;
    return q;
}
inline u64 div128Fast(u128 a, u128 b) {
    u128 rem; return divmod128Fast(a, b, rem);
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
//  BigInt: �޷��ž���ֵ d (little-endian)
// ------------------------------------------------------------
class BigInt;
inline void parallelFor(int total, const std::function<void(int, int)> &f);

namespace gjdec { BigInt parseRecArr(const u64 *ch, int k, bool allowPar = false); }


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
#if defined(__LP64__) && !defined(_WIN64)
    BigInt(unsigned long long v) : neg(false) { u64 u = (u64)v; if (u) d.push_back(u); }
#endif
    explicit BigInt(const std::string &s) : neg(false) {
        size_t i = 0;
        if (!s.empty() && (s[0] == '-' || s[0] == '+')) { neg = (s[0] == '-'); i = 1; }
        if (i >= s.size()) throw std::invalid_argument("GJBIN: empty number");
        if (i + 1 < s.size() && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
            i += 2;
            // direct nibble -> limb packing, O(n)
            struct HexTab {
                unsigned char v[256];
                HexTab() {
                    for (int k = 0; k < 256; k++) v[k] = 0xff;
                    for (int k = 0; k < 10; k++) v['0' + k] = (unsigned char)k;
                    for (int k = 0; k < 6; k++) { v['a' + k] = (unsigned char)(10 + k); v['A' + k] = (unsigned char)(10 + k); }
                }
            };
            static const HexTab ht;
            size_t nd = s.size() - i;
            size_t nl = (nd + 15) >> 4;
            if (nl) {
                d.resize(nl);
                size_t p = s.size();
                size_t li = 0;
                while (p > i) {
                    size_t cnt = p - i; if (cnt > 16) cnt = 16;
                    u64 limb = 0;
                    for (size_t t = 0; t < cnt; t++) {
                        unsigned v = ht.v[(unsigned char)s[p - 1 - t]];
                        if (v > 15) throw std::invalid_argument("GJBIN: bad hex");
                        limb |= (u64)v << (t * 4);
                    }
                    d[li++] = limb;
                    p -= cnt;
                }
            }
            norm();
            if (isZero()) neg = false;
            return;
        }
        for (size_t k = i; k < s.size(); k++) {
            char c = s[k];
            if (c < '0' || c > '9') throw std::invalid_argument("GJBIN: bad decimal");
        }
        {   // 19 decimal digits per chunk: 10^19 < 2^64
            const u64 DECCH = 10000000000000000000ULL;
            size_t len = s.size() - i;
            size_t pos = i;
            if (len > 600) {
                // divide and conquer parse: split into 19-digit chunks and merge with pow18 cache
                size_t chunks = (len + 18) / 19;
                int k = 0; while (((size_t)1 << k) < chunks) k++;
                GjVec ch((size_t)1 << k, 0);
                size_t idx = 0;
                size_t p = s.size();
                while (p > i) {
                    size_t q2 = (p - i >= 19) ? p - 19 : i;
                    u64 v = 0;
                    for (size_t t = q2; t < p; t++) v = v * 10 + (u64)(s[t] - '0');
                    ch[idx++] = v;
                    p = q2;
                }
                BigInt tmp = gjdec::parseRecArr(ch.data(), k, true);
                d.swap(tmp.d);
                norm();
                if (isZero()) neg = false;
                return;
            }
            size_t first = len % 19; if (first == 0) first = 19;
            u64 c0 = 0;
            for (size_t k = 0; k < first; k++) c0 = c0 * 10 + (u64)(s[pos + k] - '0');
            pos += first;
            if (c0) d.push_back(c0);
            while (pos < s.size()) {
                u64 ch = 0;
                for (size_t k = 0; k < 19; k++) ch = ch * 10 + (u64)(s[pos + k] - '0');
                pos += 19;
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
        if (bs == 0) {
            d.resize(oldn + ws);
            if (ws) {
                std::memmove(d.data() + ws, d.data(), oldn * sizeof(u64));
                std::memset(d.data(), 0, ws * sizeof(u64));
            }
        } else {
            d.resize(oldn + ws + 1);
            u64 top = d[oldn - 1];
            d[oldn + ws] = top >> (64 - bs);
            for (size_t i = oldn - 1; i > 0; i--)
                d[i + ws] = (d[i] << bs) | (d[i - 1] >> (64 - bs));
            d[ws] = d[0] << bs;
            if (ws) std::memset(d.data(), 0, ws * sizeof(u64));
            if (d.back() == 0) d.pop_back();
        }
    }
    void shrBitsInPlace(size_t s) {
        if (d.empty() || s == 0) return;
        size_t ws = s >> 6; int bs = (int)(s & 63);
        if (ws >= d.size()) { d.clear(); neg = false; return; }
        size_t newn = d.size() - ws;
        if (bs == 0) {
            if (ws) std::memmove(d.data(), d.data() + ws, newn * sizeof(u64));
            d.resize(newn);
        } else {
            u64 *p = d.data();
            for (size_t i = 0; i + 1 < newn; i++)
                p[i] = (p[i + ws] >> bs) | (p[i + ws + 1] << (64 - bs));
            p[newn - 1] = p[ws + newn - 1] >> bs;
            d.resize(newn);
            if (d.back() == 0) d.pop_back();
            if (d.empty()) neg = false;
        }
    }    void shrOne() {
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
    // �����ڷǸ�����ֵ: *this += b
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
    // �����ڷǸ�����ֵ�� *this >= b: *this -= b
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
    void subSmallAbsInPlace(u64 v) {
        if (v == 0 || d.empty()) return;
        u64 x = d[0];
        if (x >= v) { d[0] = x - v; norm(); return; }
        d[0] = x - v;
        size_t i = 1, n = d.size();
        while (i + 4 <= n) {
            u64 a0 = d[i], a1 = d[i + 1], a2 = d[i + 2], a3 = d[i + 3];
            if ((a0 | a1 | a2 | a3) != 0) break;
            d[i] = ~0ULL; d[i + 1] = ~0ULL; d[i + 2] = ~0ULL; d[i + 3] = ~0ULL;
            i += 4;
        }
        while (i < n && d[i] == 0) { d[i] = ~0ULL; i++; }
        if (i < n) d[i]--;
        norm();
    }

    std::string toHex() const {
        if (d.empty()) return "0";
        static const char H[17] = "0123456789abcdef";
        u64 top = d.back();
        int nd = (int)((64 - clz64(top) + 3) >> 2);
        size_t total = (neg ? 1 : 0) + (size_t)nd + (d.size() - 1) * 16;
        std::string out;
        out.resize(total);
        char *p = &out[0];
        if (neg) *p++ = '-';
        for (int sh = (nd - 1) * 4; sh >= 0; sh -= 4) *p++ = H[(top >> sh) & 15];
        for (size_t k = d.size() - 1; k-- > 0;) {
            u64 v = d[k];
            for (int j = 0; j < 16; j++) { *p++ = H[(v >> 60) & 15]; v <<= 4; }
        }
        return out;
    }
    std::string toDec() const;      // ʵ�ּ� divmod ֮�� (���ν���ת��)
    std::string str() const { return toDec(); }
    friend std::ostream &operator<<(std::ostream &os, const BigInt &x) { return os << x.toDec(); }
    friend bool operator==(const BigInt &a, const BigInt &b) { return a.neg == b.neg && a.d == b.d; }
    friend bool operator!=(const BigInt &a, const BigInt &b) { return !(a == b); }
};

// ------------------------------------------------------------
//  ��������ֵ����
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

#if GJ_WIN64_GNU_ASM
extern "C" u64 gjbin_add_n(u64 *r, const u64 *a, const u64 *b, size_t n);
extern "C" u64 gjbin_sub_n(u64 *r, const u64 *a, const u64 *b, size_t n);
#endif

__attribute__((always_inline)) inline BigInt addAbs(const BigInt &a, const BigInt &b) {
    BigInt r;
    size_t na = a.d.size(), nb = b.d.size();
    if (na == nb) {
        if (na == 0) return r;
        r.d.resize(na);
#if GJ_WIN64_GNU_ASM
        u64 carry = gjbin_add_n_fast(r.d.data(), a.d.data(), b.d.data(), na);
#else
        u64 carry = 0;
        for (size_t i = 0; i < na; i++) {
            u128 cur = (u128)a.d[i] + b.d[i] + carry;
            r.d[i] = (u64)cur; carry = (u64)(cur >> 64);
        }
#endif
        if (carry) r.d.push_back(1);
        return r;   // �淶����ͬ����ӣ���� limb ���㣨���λ push 1�����ع淶
    }
    size_t n = na < nb ? na : nb, m = na < nb ? nb : na;
    r.d.resize(m);
    u64 carry = 0;
#if GJ_WIN64_GNU_ASM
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
    // �ӷ�����һ������֮�ͱع�һ������� limb ���㣩������ norm ���
    return r;
}
// require |a| >= |b|
__attribute__((always_inline)) inline BigInt subAbs(const BigInt &a, const BigInt &b) {
    BigInt r;
    size_t na = a.d.size(), nb = b.d.size();
    if (na == nb) {
        if (na == 0) return r;
        r.d.resize(na);
#if GJ_WIN64_GNU_ASM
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
#if GJ_WIN64_GNU_ASM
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
        r.neg = a.neg;   // ͬ���Ҷ��߽Թ淶����طǸ�������+�� neg=false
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
    if (a.isZero() || m == 0) return BigInt();
    if (m == 1) return a;
    size_t n = a.d.size();
    BigInt r;
    r.d.resize(n + 1);
    u64 carry = gjbin_mul_1(r.d.data(), a.d.data(), n, m);
    r.d[n] = carry;
    if (!carry) r.d.resize(n);
    r.neg = a.neg;
    return r;
}
inline BigInt shlBits(const BigInt &a, size_t s) {
    if (a.isZero() || s == 0) return a;
    size_t ws = s >> 6; int bs = (int)(s & 63);
    size_t oldn = a.d.size();
    BigInt r; r.neg = a.neg;
    r.d.resize(oldn + ws + (bs ? 1 : 0));
    if (ws) std::memset(r.d.data(), 0, ws * sizeof(u64));
    if (bs == 0) {
        if (oldn) std::memcpy(r.d.data() + ws, a.d.data(), oldn * sizeof(u64));
    } else {
#if GJ_WIN64_GNU_ASM
        if (oldn >= GJBIN_SSE2_MIN) gjbin_shl_bits_fast(r.d.data() + ws, a.d.data(), oldn, bs);
        else
#endif
        {
            u64 carry = 0;
            const u64 *src = a.d.data();
            u64 *dst = r.d.data() + ws;
            for (size_t i = 0; i < oldn; i++) {
                u64 v = src[i];
                dst[i] = (v << bs) | carry;
                carry = v >> (64 - bs);
            }
            dst[oldn] = carry;
        }
        if (r.d.back() == 0) r.d.pop_back();
    }
    return r;
}
inline BigInt shrBits(const BigInt &a, size_t s) {
    if (a.isZero() || s == 0) return a;
    size_t ws = s >> 6; int bs = (int)(s & 63);
    size_t oldn = a.d.size();
    if (ws >= oldn) return BigInt();
    size_t newn = oldn - ws;
    BigInt r; r.neg = a.neg;
    r.d.resize(newn);
    if (bs == 0) {
        if (newn) std::memcpy(r.d.data(), a.d.data() + ws, newn * sizeof(u64));
    } else {
#if GJ_WIN64_GNU_ASM
        if (newn >= GJBIN_SSE2_MIN) gjbin_shr_bits_fast(r.d.data(), a.d.data() + ws, newn, bs);
        else
#endif
        {
            const u64 *src = a.d.data() + ws;
            u64 *dst = r.d.data();
            for (size_t i = 0; i + 1 < newn; i++)
                dst[i] = (src[i] >> bs) | (src[i + 1] << (64 - bs));
            dst[newn - 1] = src[newn - 1] >> bs;
        }
        if (r.d.back() == 0) r.d.pop_back();
    }
    if (r.d.empty()) r.neg = false;
    return r;
}

// ------------------------------------------------------------
//  �˷�: <=32 limb �� schoolbook(mulRaw)��>32 limb �� Karatsuba(gjmul)��
//  ��ģ�󵽴���ģ��(gjntt::nttWins)�ж� NTT ��ʡ�ģ��������� NTT(gjntt)
// ------------------------------------------------------------
// ------------------------------------------------------------
//  ��д x86-64 ����ں� (Win64 ABI, mulx + adcx + adox)
//  ��Ҫ BMI2 + ADX (i5-12600KF �� Haswell �� CPU ����)
// ------------------------------------------------------------
#if GJ_WIN64_GNU_ASM
extern "C" u64 gjbin_addmul1u(u64 *r, const u64 *a, size_t n, u64 b);
extern "C" u64 gjbin_submul1u(u64 *un, const u64 *v, size_t n, u64 q);
extern "C" u64 gjbin_submul_ret(u64 *un, const u64 *v, size_t n, u64 q);
extern "C" void gjbin_mul_basecase(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_kara_finish(u64 *p1, size_t p1len, const u64 *high, size_t highLen, u64 *out, size_t outLen);
extern "C" void gjbin_mul_basecase_sq5(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq6(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq7(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq8(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq9(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq10(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq11(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq12(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq13(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq14(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq25(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq26(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq27(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_sq28(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_g1(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_g2(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_g3(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_g4(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);
extern "C" void gjbin_mul_basecase_g5(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb);

#if GJ_WIN64_GNU_ASM
__asm__(
".text\n"
".intel_syntax noprefix\n"
// u64 gjbin_addmul1u(u64 *r, const u64 *a, size_t n, u64 b)\n"
// Win64: rcx=r, rdx=a, r8=n, r9=b -> rax=carry ; r[0..n) += a[0..n)*b\n"
".weak gjasm_addmul1u\n"
"gjasm_addmul1u:\n"
"push rbx\n"
"push rdi\n"
"mov rbx, rcx\n"
"mov r10, rdx\n"
"mov rdx, r9\n"
"mov rdi, r8\n"
"and edi, 7\n"
"mov rcx, r8\n"
"shr rcx, 3\n"
"test rcx, rcx\n"
"jnz .Ladd1_go\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"jmp .Ladd1_dispatch\n"
".Ladd1_go:\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
".Ladd1_loop8:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+0]\n"
"mov qword ptr [rbx+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+8]\n"
"mov qword ptr [rbx+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+16]\n"
"mov qword ptr [rbx+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+24]\n"
"mov qword ptr [rbx+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+32]\n"
"mov qword ptr [rbx+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+40]\n"
"mov qword ptr [rbx+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+48]\n"
"mov qword ptr [rbx+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+56]\n"
"mov qword ptr [rbx+56], rax\n"
"lea rbx, [rbx+64]\n"
"lea r10, [r10+64]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Ladd1_after8\n"
"jmp .Ladd1_loop8\n"
".Ladd1_after8:\n"
"jmp .Ladd1_dispatch\n"
".Ladd1_dispatch:\n"
"lea rcx, [rip+.Ladd1_tab]\n"
"movsxd rax, dword ptr [rcx+rdi*4]\n"
"lea rax, [rcx+rax]\n"
"jmp rax\n"
".Ladd1_tc0:\n"
"mov rax, r9\n"
"jmp .Ladd1_done2\n"
".Ladd1_tc1:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+0]\n"
"mov qword ptr [rbx+0], rax\n"
"lea rbx, [rbx+8]\n"
"lea r10, [r10+8]\n"
"mov rax, r11\n"
"jmp .Ladd1_done2\n"
".Ladd1_tc2:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+0]\n"
"mov qword ptr [rbx+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+8]\n"
"mov qword ptr [rbx+8], rax\n"
"lea rbx, [rbx+16]\n"
"lea r10, [r10+16]\n"
"mov rax, r9\n"
"jmp .Ladd1_done2\n"
".Ladd1_tc3:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+0]\n"
"mov qword ptr [rbx+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+8]\n"
"mov qword ptr [rbx+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+16]\n"
"mov qword ptr [rbx+16], rax\n"
"lea rbx, [rbx+24]\n"
"lea r10, [r10+24]\n"
"mov rax, r11\n"
"jmp .Ladd1_done2\n"
".Ladd1_tc4:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+0]\n"
"mov qword ptr [rbx+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+8]\n"
"mov qword ptr [rbx+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+16]\n"
"mov qword ptr [rbx+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+24]\n"
"mov qword ptr [rbx+24], rax\n"
"lea rbx, [rbx+32]\n"
"lea r10, [r10+32]\n"
"mov rax, r9\n"
"jmp .Ladd1_done2\n"
".Ladd1_tc5:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+0]\n"
"mov qword ptr [rbx+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+8]\n"
"mov qword ptr [rbx+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+16]\n"
"mov qword ptr [rbx+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+24]\n"
"mov qword ptr [rbx+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+32]\n"
"mov qword ptr [rbx+32], rax\n"
"lea rbx, [rbx+40]\n"
"lea r10, [r10+40]\n"
"mov rax, r11\n"
"jmp .Ladd1_done2\n"
".Ladd1_tc6:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+0]\n"
"mov qword ptr [rbx+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+8]\n"
"mov qword ptr [rbx+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+16]\n"
"mov qword ptr [rbx+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+24]\n"
"mov qword ptr [rbx+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+32]\n"
"mov qword ptr [rbx+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+40]\n"
"mov qword ptr [rbx+40], rax\n"
"lea rbx, [rbx+48]\n"
"lea r10, [r10+48]\n"
"mov rax, r9\n"
"jmp .Ladd1_done2\n"
".Ladd1_tc7:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+0]\n"
"mov qword ptr [rbx+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+8]\n"
"mov qword ptr [rbx+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+16]\n"
"mov qword ptr [rbx+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+24]\n"
"mov qword ptr [rbx+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+32]\n"
"mov qword ptr [rbx+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rbx+40]\n"
"mov qword ptr [rbx+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rbx+48]\n"
"mov qword ptr [rbx+48], rax\n"
"lea rbx, [rbx+56]\n"
"lea r10, [r10+56]\n"
"mov rax, r11\n"
"jmp .Ladd1_done2\n"
".Ladd1_done2:\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"pop rdi\n"
"pop rbx\n"
"ret\n"
".Ladd1_tab:\n"
".long .Ladd1_tc0-.Ladd1_tab\n"
".long .Ladd1_tc1-.Ladd1_tab\n"
".long .Ladd1_tc2-.Ladd1_tab\n"
".long .Ladd1_tc3-.Ladd1_tab\n"
".long .Ladd1_tc4-.Ladd1_tab\n"
".long .Ladd1_tc5-.Ladd1_tab\n"
".long .Ladd1_tc6-.Ladd1_tab\n"
".long .Ladd1_tc7-.Ladd1_tab\n"
".globl gjbin_mul_basecase_g1\n"
".weak gjbin_mul_basecase_g1\n"
"gjbin_mul_basecase_g1:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r14, r8\n"
"mov r15, r9\n"
"mov rbp, qword ptr [rsp+96]\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"mov rdi, r12\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [rdi], rax\n"
"lea rcx, [rbp-1]\n"
"jrcxz .Lg1_row0_one\n"
"clc\n"
".Lg1_row0_loop:\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [rdi+8], rax\n"
"mov r11, r9\n"
"lea r10, [r10+8]\n"
"lea rdi, [rdi+8]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lg1_row0_end\n"
"jmp .Lg1_row0_loop\n"
".Lg1_row0_end:\n"
"adc r11, rcx\n"
"mov qword ptr [rdi+8], r11\n"
"jmp .Lg1_row0_store\n"
".Lg1_row0_one:\n"
"mov qword ptr [rdi+8], r11\n"
".Lg1_row0_store:\n"
"lea rdi, [rdi+16]\n"
"lea rcx, [r14-1]\n"
"xor eax, eax\n"
"mov rdx, rcx\n"
"shr rcx, 2\n"
"and edx, 3\n"
"test rcx, rcx\n"
"jz .Lg1_zremchk\n"
".Lg1_zloop:\n"
"mov qword ptr [rdi], rax\n"
"mov qword ptr [rdi+8], rax\n"
"mov qword ptr [rdi+16], rax\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"dec rcx\n"
"jnz .Lg1_zloop\n"
".Lg1_zremchk:\n"
"test edx, edx\n"
"jz .Lg1_zdone\n"
".Lg1_zrem:\n"
"mov qword ptr [rdi], rax\n"
"lea rdi, [rdi+8]\n"
"dec edx\n"
"jnz .Lg1_zrem\n"
".Lg1_zdone:\n"
"add r13, 8\n"
"lea r8, [r12+8]\n"
"mov rbx, rbp\n"
"and ebx, 7\n"
"lea r14, [r14-1]\n"
"test r14, r14\n"
"jz .Lg1_done\n"
".Lg1_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"lea rdi, [rdi+64]\n"
"lea r10, [r10+64]\n"
"lea rcx, [rip+.Lg1_tab]\n"
"movsxd rax, dword ptr [rcx+rbx*4]\n"
"lea rax, [rcx+rax]\n"
"jmp rax\n"
".Lg1_tc0:\n"
"mov rax, r9\n"
"jmp .Lg1_carry2\n"
".Lg1_tc1:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"lea rdi, [rdi+8]\n"
"lea r10, [r10+8]\n"
"mov rax, r11\n"
"jmp .Lg1_carry2\n"
".Lg1_tc2:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"lea rdi, [rdi+16]\n"
"lea r10, [r10+16]\n"
"mov rax, r9\n"
"jmp .Lg1_carry2\n"
".Lg1_tc3:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"lea rdi, [rdi+24]\n"
"lea r10, [r10+24]\n"
"mov rax, r11\n"
"jmp .Lg1_carry2\n"
".Lg1_tc4:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"lea r10, [r10+32]\n"
"mov rax, r9\n"
"jmp .Lg1_carry2\n"
".Lg1_tc5:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"lea rdi, [rdi+40]\n"
"lea r10, [r10+40]\n"
"mov rax, r11\n"
"jmp .Lg1_carry2\n"
".Lg1_tc6:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"lea rdi, [rdi+48]\n"
"lea r10, [r10+48]\n"
"mov rax, r9\n"
"jmp .Lg1_carry2\n"
".Lg1_tc7:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"lea rdi, [rdi+56]\n"
"lea r10, [r10+56]\n"
"mov rax, r11\n"
"jmp .Lg1_carry2\n"
".Lg1_carry2:\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"add qword ptr [rdi], rax\n"
"jnc .Lg1_next\n"
".Lg1_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lg1_prop\n"
".Lg1_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lg1_outer\n"
".Lg1_done:\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"pop rbp\n"
"pop rbx\n"
"ret\n"
".Lg1_tab:\n"
".long .Lg1_tc0-.Lg1_tab\n"
".long .Lg1_tc1-.Lg1_tab\n"
".long .Lg1_tc2-.Lg1_tab\n"
".long .Lg1_tc3-.Lg1_tab\n"
".long .Lg1_tc4-.Lg1_tab\n"
".long .Lg1_tc5-.Lg1_tab\n"
".long .Lg1_tc6-.Lg1_tab\n"
".long .Lg1_tc7-.Lg1_tab\n"
".globl gjbin_mul_basecase_g2\n"
".weak gjbin_mul_basecase_g2\n"
"gjbin_mul_basecase_g2:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r14, r8\n"
"mov r15, r9\n"
"mov rbp, qword ptr [rsp+96]\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"mov rdi, r12\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [rdi], rax\n"
"lea rcx, [rbp-1]\n"
"jrcxz .Lg2_row0_one\n"
"clc\n"
".Lg2_row0_loop:\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [rdi+8], rax\n"
"mov r11, r9\n"
"lea r10, [r10+8]\n"
"lea rdi, [rdi+8]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lg2_row0_end\n"
"jmp .Lg2_row0_loop\n"
".Lg2_row0_end:\n"
"adc r11, rcx\n"
"mov qword ptr [rdi+8], r11\n"
"jmp .Lg2_row0_store\n"
".Lg2_row0_one:\n"
"mov qword ptr [rdi+8], r11\n"
".Lg2_row0_store:\n"
"lea rdi, [rdi+16]\n"
"lea rcx, [r14-1]\n"
"xor eax, eax\n"
"mov rdx, rcx\n"
"shr rcx, 2\n"
"and edx, 3\n"
"test rcx, rcx\n"
"jz .Lg2_zremchk\n"
".Lg2_zloop:\n"
"mov qword ptr [rdi], rax\n"
"mov qword ptr [rdi+8], rax\n"
"mov qword ptr [rdi+16], rax\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"dec rcx\n"
"jnz .Lg2_zloop\n"
".Lg2_zremchk:\n"
"test edx, edx\n"
"jz .Lg2_zdone\n"
".Lg2_zrem:\n"
"mov qword ptr [rdi], rax\n"
"lea rdi, [rdi+8]\n"
"dec edx\n"
"jnz .Lg2_zrem\n"
".Lg2_zdone:\n"
"add r13, 8\n"
"lea r8, [r12+8]\n"
"mov rbx, rbp\n"
"and ebx, 7\n"
"lea r14, [r14-1]\n"
"test r14, r14\n"
"jz .Lg2_done\n"
".Lg2_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+88]\n"
"mov qword ptr [rdi+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+96]\n"
"mov qword ptr [rdi+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+104]\n"
"mov qword ptr [rdi+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+112]\n"
"mov qword ptr [rdi+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+120]\n"
"mov qword ptr [rdi+120], rax\n"
"lea rdi, [rdi+128]\n"
"lea r10, [r10+128]\n"
"lea rcx, [rip+.Lg2_tab]\n"
"movsxd rax, dword ptr [rcx+rbx*4]\n"
"lea rax, [rcx+rax]\n"
"jmp rax\n"
".Lg2_tc0:\n"
"mov rax, r9\n"
"jmp .Lg2_carry2\n"
".Lg2_tc1:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"lea rdi, [rdi+8]\n"
"lea r10, [r10+8]\n"
"mov rax, r11\n"
"jmp .Lg2_carry2\n"
".Lg2_tc2:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"lea rdi, [rdi+16]\n"
"lea r10, [r10+16]\n"
"mov rax, r9\n"
"jmp .Lg2_carry2\n"
".Lg2_tc3:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"lea rdi, [rdi+24]\n"
"lea r10, [r10+24]\n"
"mov rax, r11\n"
"jmp .Lg2_carry2\n"
".Lg2_tc4:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"lea r10, [r10+32]\n"
"mov rax, r9\n"
"jmp .Lg2_carry2\n"
".Lg2_tc5:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"lea rdi, [rdi+40]\n"
"lea r10, [r10+40]\n"
"mov rax, r11\n"
"jmp .Lg2_carry2\n"
".Lg2_tc6:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"lea rdi, [rdi+48]\n"
"lea r10, [r10+48]\n"
"mov rax, r9\n"
"jmp .Lg2_carry2\n"
".Lg2_tc7:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"lea rdi, [rdi+56]\n"
"lea r10, [r10+56]\n"
"mov rax, r11\n"
"jmp .Lg2_carry2\n"
".Lg2_carry2:\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"add qword ptr [rdi], rax\n"
"jnc .Lg2_next\n"
".Lg2_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lg2_prop\n"
".Lg2_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lg2_outer\n"
".Lg2_done:\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"pop rbp\n"
"pop rbx\n"
"ret\n"
".Lg2_tab:\n"
".long .Lg2_tc0-.Lg2_tab\n"
".long .Lg2_tc1-.Lg2_tab\n"
".long .Lg2_tc2-.Lg2_tab\n"
".long .Lg2_tc3-.Lg2_tab\n"
".long .Lg2_tc4-.Lg2_tab\n"
".long .Lg2_tc5-.Lg2_tab\n"
".long .Lg2_tc6-.Lg2_tab\n"
".long .Lg2_tc7-.Lg2_tab\n"
".globl gjbin_mul_basecase_g3\n"
".weak gjbin_mul_basecase_g3\n"
"gjbin_mul_basecase_g3:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r14, r8\n"
"mov r15, r9\n"
"mov rbp, qword ptr [rsp+96]\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"mov rdi, r12\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [rdi], rax\n"
"lea rcx, [rbp-1]\n"
"jrcxz .Lg3_row0_one\n"
"clc\n"
".Lg3_row0_loop:\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [rdi+8], rax\n"
"mov r11, r9\n"
"lea r10, [r10+8]\n"
"lea rdi, [rdi+8]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lg3_row0_end\n"
"jmp .Lg3_row0_loop\n"
".Lg3_row0_end:\n"
"adc r11, rcx\n"
"mov qword ptr [rdi+8], r11\n"
"jmp .Lg3_row0_store\n"
".Lg3_row0_one:\n"
"mov qword ptr [rdi+8], r11\n"
".Lg3_row0_store:\n"
"lea rdi, [rdi+16]\n"
"lea rcx, [r14-1]\n"
"xor eax, eax\n"
"mov rdx, rcx\n"
"shr rcx, 2\n"
"and edx, 3\n"
"test rcx, rcx\n"
"jz .Lg3_zremchk\n"
".Lg3_zloop:\n"
"mov qword ptr [rdi], rax\n"
"mov qword ptr [rdi+8], rax\n"
"mov qword ptr [rdi+16], rax\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"dec rcx\n"
"jnz .Lg3_zloop\n"
".Lg3_zremchk:\n"
"test edx, edx\n"
"jz .Lg3_zdone\n"
".Lg3_zrem:\n"
"mov qword ptr [rdi], rax\n"
"lea rdi, [rdi+8]\n"
"dec edx\n"
"jnz .Lg3_zrem\n"
".Lg3_zdone:\n"
"add r13, 8\n"
"lea r8, [r12+8]\n"
"mov rbx, rbp\n"
"and ebx, 7\n"
"lea r14, [r14-1]\n"
"test r14, r14\n"
"jz .Lg3_done\n"
".Lg3_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+88]\n"
"mov qword ptr [rdi+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+96]\n"
"mov qword ptr [rdi+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+104]\n"
"mov qword ptr [rdi+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+112]\n"
"mov qword ptr [rdi+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+120]\n"
"mov qword ptr [rdi+120], rax\n"
"mulx r11, rax, qword ptr [r10+128]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+128]\n"
"mov qword ptr [rdi+128], rax\n"
"mulx r9, rax, qword ptr [r10+136]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+136]\n"
"mov qword ptr [rdi+136], rax\n"
"mulx r11, rax, qword ptr [r10+144]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+144]\n"
"mov qword ptr [rdi+144], rax\n"
"mulx r9, rax, qword ptr [r10+152]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+152]\n"
"mov qword ptr [rdi+152], rax\n"
"mulx r11, rax, qword ptr [r10+160]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+160]\n"
"mov qword ptr [rdi+160], rax\n"
"mulx r9, rax, qword ptr [r10+168]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+168]\n"
"mov qword ptr [rdi+168], rax\n"
"mulx r11, rax, qword ptr [r10+176]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+176]\n"
"mov qword ptr [rdi+176], rax\n"
"mulx r9, rax, qword ptr [r10+184]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+184]\n"
"mov qword ptr [rdi+184], rax\n"
"lea rdi, [rdi+192]\n"
"lea r10, [r10+192]\n"
"lea rcx, [rip+.Lg3_tab]\n"
"movsxd rax, dword ptr [rcx+rbx*4]\n"
"lea rax, [rcx+rax]\n"
"jmp rax\n"
".Lg3_tc0:\n"
"mov rax, r9\n"
"jmp .Lg3_carry2\n"
".Lg3_tc1:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"lea rdi, [rdi+8]\n"
"lea r10, [r10+8]\n"
"mov rax, r11\n"
"jmp .Lg3_carry2\n"
".Lg3_tc2:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"lea rdi, [rdi+16]\n"
"lea r10, [r10+16]\n"
"mov rax, r9\n"
"jmp .Lg3_carry2\n"
".Lg3_tc3:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"lea rdi, [rdi+24]\n"
"lea r10, [r10+24]\n"
"mov rax, r11\n"
"jmp .Lg3_carry2\n"
".Lg3_tc4:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"lea r10, [r10+32]\n"
"mov rax, r9\n"
"jmp .Lg3_carry2\n"
".Lg3_tc5:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"lea rdi, [rdi+40]\n"
"lea r10, [r10+40]\n"
"mov rax, r11\n"
"jmp .Lg3_carry2\n"
".Lg3_tc6:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"lea rdi, [rdi+48]\n"
"lea r10, [r10+48]\n"
"mov rax, r9\n"
"jmp .Lg3_carry2\n"
".Lg3_tc7:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"lea rdi, [rdi+56]\n"
"lea r10, [r10+56]\n"
"mov rax, r11\n"
"jmp .Lg3_carry2\n"
".Lg3_carry2:\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"add qword ptr [rdi], rax\n"
"jnc .Lg3_next\n"
".Lg3_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lg3_prop\n"
".Lg3_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lg3_outer\n"
".Lg3_done:\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"pop rbp\n"
"pop rbx\n"
"ret\n"
".Lg3_tab:\n"
".long .Lg3_tc0-.Lg3_tab\n"
".long .Lg3_tc1-.Lg3_tab\n"
".long .Lg3_tc2-.Lg3_tab\n"
".long .Lg3_tc3-.Lg3_tab\n"
".long .Lg3_tc4-.Lg3_tab\n"
".long .Lg3_tc5-.Lg3_tab\n"
".long .Lg3_tc6-.Lg3_tab\n"
".long .Lg3_tc7-.Lg3_tab\n"
".globl gjbin_mul_basecase_g4\n"
".weak gjbin_mul_basecase_g4\n"
"gjbin_mul_basecase_g4:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r14, r8\n"
"mov r15, r9\n"
"mov rbp, qword ptr [rsp+96]\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"mov rdi, r12\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [rdi], rax\n"
"lea rcx, [rbp-1]\n"
"jrcxz .Lg4_row0_one\n"
"clc\n"
".Lg4_row0_loop:\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [rdi+8], rax\n"
"mov r11, r9\n"
"lea r10, [r10+8]\n"
"lea rdi, [rdi+8]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lg4_row0_end\n"
"jmp .Lg4_row0_loop\n"
".Lg4_row0_end:\n"
"adc r11, rcx\n"
"mov qword ptr [rdi+8], r11\n"
"jmp .Lg4_row0_store\n"
".Lg4_row0_one:\n"
"mov qword ptr [rdi+8], r11\n"
".Lg4_row0_store:\n"
"lea rdi, [rdi+16]\n"
"lea rcx, [r14-1]\n"
"xor eax, eax\n"
"mov rdx, rcx\n"
"shr rcx, 2\n"
"and edx, 3\n"
"test rcx, rcx\n"
"jz .Lg4_zremchk\n"
".Lg4_zloop:\n"
"mov qword ptr [rdi], rax\n"
"mov qword ptr [rdi+8], rax\n"
"mov qword ptr [rdi+16], rax\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"dec rcx\n"
"jnz .Lg4_zloop\n"
".Lg4_zremchk:\n"
"test edx, edx\n"
"jz .Lg4_zdone\n"
".Lg4_zrem:\n"
"mov qword ptr [rdi], rax\n"
"lea rdi, [rdi+8]\n"
"dec edx\n"
"jnz .Lg4_zrem\n"
".Lg4_zdone:\n"
"add r13, 8\n"
"lea r8, [r12+8]\n"
"mov rbx, rbp\n"
"and ebx, 7\n"
"lea r14, [r14-1]\n"
"test r14, r14\n"
"jz .Lg4_done\n"
".Lg4_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+88]\n"
"mov qword ptr [rdi+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+96]\n"
"mov qword ptr [rdi+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+104]\n"
"mov qword ptr [rdi+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+112]\n"
"mov qword ptr [rdi+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+120]\n"
"mov qword ptr [rdi+120], rax\n"
"mulx r11, rax, qword ptr [r10+128]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+128]\n"
"mov qword ptr [rdi+128], rax\n"
"mulx r9, rax, qword ptr [r10+136]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+136]\n"
"mov qword ptr [rdi+136], rax\n"
"mulx r11, rax, qword ptr [r10+144]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+144]\n"
"mov qword ptr [rdi+144], rax\n"
"mulx r9, rax, qword ptr [r10+152]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+152]\n"
"mov qword ptr [rdi+152], rax\n"
"mulx r11, rax, qword ptr [r10+160]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+160]\n"
"mov qword ptr [rdi+160], rax\n"
"mulx r9, rax, qword ptr [r10+168]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+168]\n"
"mov qword ptr [rdi+168], rax\n"
"mulx r11, rax, qword ptr [r10+176]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+176]\n"
"mov qword ptr [rdi+176], rax\n"
"mulx r9, rax, qword ptr [r10+184]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+184]\n"
"mov qword ptr [rdi+184], rax\n"
"mulx r11, rax, qword ptr [r10+192]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+192]\n"
"mov qword ptr [rdi+192], rax\n"
"mulx r9, rax, qword ptr [r10+200]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+200]\n"
"mov qword ptr [rdi+200], rax\n"
"mulx r11, rax, qword ptr [r10+208]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+208]\n"
"mov qword ptr [rdi+208], rax\n"
"mulx r9, rax, qword ptr [r10+216]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+216]\n"
"mov qword ptr [rdi+216], rax\n"
"mulx r11, rax, qword ptr [r10+224]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+224]\n"
"mov qword ptr [rdi+224], rax\n"
"mulx r9, rax, qword ptr [r10+232]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+232]\n"
"mov qword ptr [rdi+232], rax\n"
"mulx r11, rax, qword ptr [r10+240]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+240]\n"
"mov qword ptr [rdi+240], rax\n"
"mulx r9, rax, qword ptr [r10+248]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+248]\n"
"mov qword ptr [rdi+248], rax\n"
"lea rdi, [rdi+256]\n"
"lea r10, [r10+256]\n"
"lea rcx, [rip+.Lg4_tab]\n"
"movsxd rax, dword ptr [rcx+rbx*4]\n"
"lea rax, [rcx+rax]\n"
"jmp rax\n"
".Lg4_tc0:\n"
"mov rax, r9\n"
"jmp .Lg4_carry2\n"
".Lg4_tc1:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"lea rdi, [rdi+8]\n"
"lea r10, [r10+8]\n"
"mov rax, r11\n"
"jmp .Lg4_carry2\n"
".Lg4_tc2:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"lea rdi, [rdi+16]\n"
"lea r10, [r10+16]\n"
"mov rax, r9\n"
"jmp .Lg4_carry2\n"
".Lg4_tc3:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"lea rdi, [rdi+24]\n"
"lea r10, [r10+24]\n"
"mov rax, r11\n"
"jmp .Lg4_carry2\n"
".Lg4_tc4:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"lea r10, [r10+32]\n"
"mov rax, r9\n"
"jmp .Lg4_carry2\n"
".Lg4_tc5:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"lea rdi, [rdi+40]\n"
"lea r10, [r10+40]\n"
"mov rax, r11\n"
"jmp .Lg4_carry2\n"
".Lg4_tc6:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"lea rdi, [rdi+48]\n"
"lea r10, [r10+48]\n"
"mov rax, r9\n"
"jmp .Lg4_carry2\n"
".Lg4_tc7:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"lea rdi, [rdi+56]\n"
"lea r10, [r10+56]\n"
"mov rax, r11\n"
"jmp .Lg4_carry2\n"
".Lg4_carry2:\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"add qword ptr [rdi], rax\n"
"jnc .Lg4_next\n"
".Lg4_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lg4_prop\n"
".Lg4_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lg4_outer\n"
".Lg4_done:\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"pop rbp\n"
"pop rbx\n"
"ret\n"
".Lg4_tab:\n"
".long .Lg4_tc0-.Lg4_tab\n"
".long .Lg4_tc1-.Lg4_tab\n"
".long .Lg4_tc2-.Lg4_tab\n"
".long .Lg4_tc3-.Lg4_tab\n"
".long .Lg4_tc4-.Lg4_tab\n"
".long .Lg4_tc5-.Lg4_tab\n"
".long .Lg4_tc6-.Lg4_tab\n"
".long .Lg4_tc7-.Lg4_tab\n"
".globl gjbin_mul_basecase_g5\n"
".weak gjbin_mul_basecase_g5\n"
"gjbin_mul_basecase_g5:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r14, r8\n"
"mov r15, r9\n"
"mov rbp, qword ptr [rsp+96]\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"mov rdi, r12\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [rdi], rax\n"
"lea rcx, [rbp-1]\n"
"jrcxz .Lg5_row0_one\n"
"clc\n"
".Lg5_row0_loop:\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [rdi+8], rax\n"
"mov r11, r9\n"
"lea r10, [r10+8]\n"
"lea rdi, [rdi+8]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lg5_row0_end\n"
"jmp .Lg5_row0_loop\n"
".Lg5_row0_end:\n"
"adc r11, rcx\n"
"mov qword ptr [rdi+8], r11\n"
"jmp .Lg5_row0_store\n"
".Lg5_row0_one:\n"
"mov qword ptr [rdi+8], r11\n"
".Lg5_row0_store:\n"
"lea rdi, [rdi+16]\n"
"lea rcx, [r14-1]\n"
"xor eax, eax\n"
"mov rdx, rcx\n"
"shr rcx, 2\n"
"and edx, 3\n"
"test rcx, rcx\n"
"jz .Lg5_zremchk\n"
".Lg5_zloop:\n"
"mov qword ptr [rdi], rax\n"
"mov qword ptr [rdi+8], rax\n"
"mov qword ptr [rdi+16], rax\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"dec rcx\n"
"jnz .Lg5_zloop\n"
".Lg5_zremchk:\n"
"test edx, edx\n"
"jz .Lg5_zdone\n"
".Lg5_zrem:\n"
"mov qword ptr [rdi], rax\n"
"lea rdi, [rdi+8]\n"
"dec edx\n"
"jnz .Lg5_zrem\n"
".Lg5_zdone:\n"
"add r13, 8\n"
"lea r8, [r12+8]\n"
"mov rbx, rbp\n"
"and ebx, 7\n"
"lea r14, [r14-1]\n"
"test r14, r14\n"
"jz .Lg5_done\n"
".Lg5_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+88]\n"
"mov qword ptr [rdi+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+96]\n"
"mov qword ptr [rdi+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+104]\n"
"mov qword ptr [rdi+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+112]\n"
"mov qword ptr [rdi+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+120]\n"
"mov qword ptr [rdi+120], rax\n"
"mulx r11, rax, qword ptr [r10+128]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+128]\n"
"mov qword ptr [rdi+128], rax\n"
"mulx r9, rax, qword ptr [r10+136]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+136]\n"
"mov qword ptr [rdi+136], rax\n"
"mulx r11, rax, qword ptr [r10+144]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+144]\n"
"mov qword ptr [rdi+144], rax\n"
"mulx r9, rax, qword ptr [r10+152]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+152]\n"
"mov qword ptr [rdi+152], rax\n"
"mulx r11, rax, qword ptr [r10+160]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+160]\n"
"mov qword ptr [rdi+160], rax\n"
"mulx r9, rax, qword ptr [r10+168]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+168]\n"
"mov qword ptr [rdi+168], rax\n"
"mulx r11, rax, qword ptr [r10+176]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+176]\n"
"mov qword ptr [rdi+176], rax\n"
"mulx r9, rax, qword ptr [r10+184]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+184]\n"
"mov qword ptr [rdi+184], rax\n"
"mulx r11, rax, qword ptr [r10+192]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+192]\n"
"mov qword ptr [rdi+192], rax\n"
"mulx r9, rax, qword ptr [r10+200]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+200]\n"
"mov qword ptr [rdi+200], rax\n"
"mulx r11, rax, qword ptr [r10+208]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+208]\n"
"mov qword ptr [rdi+208], rax\n"
"mulx r9, rax, qword ptr [r10+216]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+216]\n"
"mov qword ptr [rdi+216], rax\n"
"mulx r11, rax, qword ptr [r10+224]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+224]\n"
"mov qword ptr [rdi+224], rax\n"
"mulx r9, rax, qword ptr [r10+232]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+232]\n"
"mov qword ptr [rdi+232], rax\n"
"mulx r11, rax, qword ptr [r10+240]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+240]\n"
"mov qword ptr [rdi+240], rax\n"
"mulx r9, rax, qword ptr [r10+248]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+248]\n"
"mov qword ptr [rdi+248], rax\n"
"mulx r11, rax, qword ptr [r10+256]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+256]\n"
"mov qword ptr [rdi+256], rax\n"
"mulx r9, rax, qword ptr [r10+264]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+264]\n"
"mov qword ptr [rdi+264], rax\n"
"mulx r11, rax, qword ptr [r10+272]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+272]\n"
"mov qword ptr [rdi+272], rax\n"
"mulx r9, rax, qword ptr [r10+280]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+280]\n"
"mov qword ptr [rdi+280], rax\n"
"mulx r11, rax, qword ptr [r10+288]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+288]\n"
"mov qword ptr [rdi+288], rax\n"
"mulx r9, rax, qword ptr [r10+296]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+296]\n"
"mov qword ptr [rdi+296], rax\n"
"mulx r11, rax, qword ptr [r10+304]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+304]\n"
"mov qword ptr [rdi+304], rax\n"
"mulx r9, rax, qword ptr [r10+312]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+312]\n"
"mov qword ptr [rdi+312], rax\n"
"lea rdi, [rdi+320]\n"
"lea r10, [r10+320]\n"
"lea rcx, [rip+.Lg5_tab]\n"
"movsxd rax, dword ptr [rcx+rbx*4]\n"
"lea rax, [rcx+rax]\n"
"jmp rax\n"
".Lg5_tc0:\n"
"mov rax, r9\n"
"jmp .Lg5_carry2\n"
".Lg5_tc1:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"lea rdi, [rdi+8]\n"
"lea r10, [r10+8]\n"
"mov rax, r11\n"
"jmp .Lg5_carry2\n"
".Lg5_tc2:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"lea rdi, [rdi+16]\n"
"lea r10, [r10+16]\n"
"mov rax, r9\n"
"jmp .Lg5_carry2\n"
".Lg5_tc3:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"lea rdi, [rdi+24]\n"
"lea r10, [r10+24]\n"
"mov rax, r11\n"
"jmp .Lg5_carry2\n"
".Lg5_tc4:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"lea r10, [r10+32]\n"
"mov rax, r9\n"
"jmp .Lg5_carry2\n"
".Lg5_tc5:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"lea rdi, [rdi+40]\n"
"lea r10, [r10+40]\n"
"mov rax, r11\n"
"jmp .Lg5_carry2\n"
".Lg5_tc6:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"lea rdi, [rdi+48]\n"
"lea r10, [r10+48]\n"
"mov rax, r9\n"
"jmp .Lg5_carry2\n"
".Lg5_tc7:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"lea rdi, [rdi+56]\n"
"lea r10, [r10+56]\n"
"mov rax, r11\n"
"jmp .Lg5_carry2\n"
".Lg5_carry2:\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"add qword ptr [rdi], rax\n"
"jnc .Lg5_next\n"
".Lg5_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lg5_prop\n"
".Lg5_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lg5_outer\n"
".Lg5_done:\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"pop rbp\n"
"pop rbx\n"
"ret\n"
".Lg5_tab:\n"
".long .Lg5_tc0-.Lg5_tab\n"
".long .Lg5_tc1-.Lg5_tab\n"
".long .Lg5_tc2-.Lg5_tab\n"
".long .Lg5_tc3-.Lg5_tab\n"
".long .Lg5_tc4-.Lg5_tab\n"
".long .Lg5_tc5-.Lg5_tab\n"
".long .Lg5_tc6-.Lg5_tab\n"
".long .Lg5_tc7-.Lg5_tab\n"
".globl gjbin_mul_basecase_sq5\n"
".weak gjbin_mul_basecase_sq5\n"
"gjbin_mul_basecase_sq5:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"adc r11, rcx\n"
"mov qword ptr [r12+40], r11\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+48], xmm0\n"
"movdqu xmmword ptr [r12+64], xmm0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 4\n"
".Lsq5_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mov rax, r11\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+40]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq5_next\n"
".Lsq5_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq5_prop\n"
".Lsq5_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq5_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq6\n"
".weak gjbin_mul_basecase_sq6\n"
"gjbin_mul_basecase_sq6:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"adc r9, rcx\n"
"mov qword ptr [r12+48], r9\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+56], xmm0\n"
"movdqu xmmword ptr [r12+72], xmm0\n"
"mov qword ptr [r12+88], 0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 5\n"
".Lsq6_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mov rax, r9\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+48]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq6_next\n"
".Lsq6_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq6_prop\n"
".Lsq6_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq6_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq7\n"
".weak gjbin_mul_basecase_sq7\n"
"gjbin_mul_basecase_sq7:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"adc r11, rcx\n"
"mov qword ptr [r12+56], r11\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+64], xmm0\n"
"movdqu xmmword ptr [r12+80], xmm0\n"
"movdqu xmmword ptr [r12+96], xmm0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 6\n"
".Lsq7_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mov rax, r11\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+56]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq7_next\n"
".Lsq7_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq7_prop\n"
".Lsq7_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq7_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq8\n"
".weak gjbin_mul_basecase_sq8\n"
"gjbin_mul_basecase_sq8:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adc rax, r11\n"
"mov qword ptr [r12+56], rax\n"
"adc r9, rcx\n"
"mov qword ptr [r12+64], r9\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+72], xmm0\n"
"movdqu xmmword ptr [r12+88], xmm0\n"
"movdqu xmmword ptr [r12+104], xmm0\n"
"mov qword ptr [r12+120], 0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 7\n"
".Lsq8_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mov rax, r9\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+64]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq8_next\n"
".Lsq8_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq8_prop\n"
".Lsq8_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq8_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq9\n"
".weak gjbin_mul_basecase_sq9\n"
"gjbin_mul_basecase_sq9:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adc rax, r11\n"
"mov qword ptr [r12+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adc rax, r9\n"
"mov qword ptr [r12+64], rax\n"
"adc r11, rcx\n"
"mov qword ptr [r12+72], r11\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+80], xmm0\n"
"movdqu xmmword ptr [r12+96], xmm0\n"
"movdqu xmmword ptr [r12+112], xmm0\n"
"movdqu xmmword ptr [r12+128], xmm0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 8\n"
".Lsq9_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mov rax, r11\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+72]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq9_next\n"
".Lsq9_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq9_prop\n"
".Lsq9_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq9_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq10\n"
".weak gjbin_mul_basecase_sq10\n"
"gjbin_mul_basecase_sq10:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adc rax, r11\n"
"mov qword ptr [r12+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adc rax, r9\n"
"mov qword ptr [r12+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adc rax, r11\n"
"mov qword ptr [r12+72], rax\n"
"adc r9, rcx\n"
"mov qword ptr [r12+80], r9\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+88], xmm0\n"
"movdqu xmmword ptr [r12+104], xmm0\n"
"movdqu xmmword ptr [r12+120], xmm0\n"
"movdqu xmmword ptr [r12+136], xmm0\n"
"mov qword ptr [r12+152], 0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 9\n"
".Lsq10_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mov rax, r9\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+80]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq10_next\n"
".Lsq10_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq10_prop\n"
".Lsq10_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq10_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq11\n"
".weak gjbin_mul_basecase_sq11\n"
"gjbin_mul_basecase_sq11:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adc rax, r11\n"
"mov qword ptr [r12+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adc rax, r9\n"
"mov qword ptr [r12+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adc rax, r11\n"
"mov qword ptr [r12+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adc rax, r9\n"
"mov qword ptr [r12+80], rax\n"
"adc r11, rcx\n"
"mov qword ptr [r12+88], r11\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+96], xmm0\n"
"movdqu xmmword ptr [r12+112], xmm0\n"
"movdqu xmmword ptr [r12+128], xmm0\n"
"movdqu xmmword ptr [r12+144], xmm0\n"
"movdqu xmmword ptr [r12+160], xmm0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 10\n"
".Lsq11_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mov rax, r11\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+88]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq11_next\n"
".Lsq11_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq11_prop\n"
".Lsq11_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq11_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq12\n"
".weak gjbin_mul_basecase_sq12\n"
"gjbin_mul_basecase_sq12:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adc rax, r11\n"
"mov qword ptr [r12+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adc rax, r9\n"
"mov qword ptr [r12+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adc rax, r11\n"
"mov qword ptr [r12+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adc rax, r9\n"
"mov qword ptr [r12+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adc rax, r11\n"
"mov qword ptr [r12+88], rax\n"
"adc r9, rcx\n"
"mov qword ptr [r12+96], r9\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+104], xmm0\n"
"movdqu xmmword ptr [r12+120], xmm0\n"
"movdqu xmmword ptr [r12+136], xmm0\n"
"movdqu xmmword ptr [r12+152], xmm0\n"
"movdqu xmmword ptr [r12+168], xmm0\n"
"mov qword ptr [r12+184], 0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 11\n"
".Lsq12_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+88]\n"
"mov qword ptr [rdi+88], rax\n"
"mov rax, r9\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+96]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq12_next\n"
".Lsq12_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq12_prop\n"
".Lsq12_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq12_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq13\n"
".weak gjbin_mul_basecase_sq13\n"
"gjbin_mul_basecase_sq13:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adc rax, r11\n"
"mov qword ptr [r12+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adc rax, r9\n"
"mov qword ptr [r12+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adc rax, r11\n"
"mov qword ptr [r12+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adc rax, r9\n"
"mov qword ptr [r12+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adc rax, r11\n"
"mov qword ptr [r12+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adc rax, r9\n"
"mov qword ptr [r12+96], rax\n"
"adc r11, rcx\n"
"mov qword ptr [r12+104], r11\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+112], xmm0\n"
"movdqu xmmword ptr [r12+128], xmm0\n"
"movdqu xmmword ptr [r12+144], xmm0\n"
"movdqu xmmword ptr [r12+160], xmm0\n"
"movdqu xmmword ptr [r12+176], xmm0\n"
"movdqu xmmword ptr [r12+192], xmm0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 12\n"
".Lsq13_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+88]\n"
"mov qword ptr [rdi+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+96]\n"
"mov qword ptr [rdi+96], rax\n"
"mov rax, r11\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+104]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq13_next\n"
".Lsq13_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq13_prop\n"
".Lsq13_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq13_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq14\n"
".weak gjbin_mul_basecase_sq14\n"
"gjbin_mul_basecase_sq14:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adc rax, r11\n"
"mov qword ptr [r12+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adc rax, r9\n"
"mov qword ptr [r12+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adc rax, r11\n"
"mov qword ptr [r12+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adc rax, r9\n"
"mov qword ptr [r12+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adc rax, r11\n"
"mov qword ptr [r12+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adc rax, r9\n"
"mov qword ptr [r12+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adc rax, r11\n"
"mov qword ptr [r12+104], rax\n"
"adc r9, rcx\n"
"mov qword ptr [r12+112], r9\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+120], xmm0\n"
"movdqu xmmword ptr [r12+136], xmm0\n"
"movdqu xmmword ptr [r12+152], xmm0\n"
"movdqu xmmword ptr [r12+168], xmm0\n"
"movdqu xmmword ptr [r12+184], xmm0\n"
"movdqu xmmword ptr [r12+200], xmm0\n"
"mov qword ptr [r12+216], 0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 13\n"
".Lsq14_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+88]\n"
"mov qword ptr [rdi+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+96]\n"
"mov qword ptr [rdi+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+104]\n"
"mov qword ptr [rdi+104], rax\n"
"mov rax, r9\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+112]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq14_next\n"
".Lsq14_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq14_prop\n"
".Lsq14_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq14_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq25\n"
".weak gjbin_mul_basecase_sq25\n"
"gjbin_mul_basecase_sq25:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adc rax, r11\n"
"mov qword ptr [r12+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adc rax, r9\n"
"mov qword ptr [r12+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adc rax, r11\n"
"mov qword ptr [r12+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adc rax, r9\n"
"mov qword ptr [r12+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adc rax, r11\n"
"mov qword ptr [r12+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adc rax, r9\n"
"mov qword ptr [r12+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adc rax, r11\n"
"mov qword ptr [r12+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adc rax, r9\n"
"mov qword ptr [r12+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adc rax, r11\n"
"mov qword ptr [r12+120], rax\n"
"mulx r11, rax, qword ptr [r10+128]\n"
"adc rax, r9\n"
"mov qword ptr [r12+128], rax\n"
"mulx r9, rax, qword ptr [r10+136]\n"
"adc rax, r11\n"
"mov qword ptr [r12+136], rax\n"
"mulx r11, rax, qword ptr [r10+144]\n"
"adc rax, r9\n"
"mov qword ptr [r12+144], rax\n"
"mulx r9, rax, qword ptr [r10+152]\n"
"adc rax, r11\n"
"mov qword ptr [r12+152], rax\n"
"mulx r11, rax, qword ptr [r10+160]\n"
"adc rax, r9\n"
"mov qword ptr [r12+160], rax\n"
"mulx r9, rax, qword ptr [r10+168]\n"
"adc rax, r11\n"
"mov qword ptr [r12+168], rax\n"
"mulx r11, rax, qword ptr [r10+176]\n"
"adc rax, r9\n"
"mov qword ptr [r12+176], rax\n"
"mulx r9, rax, qword ptr [r10+184]\n"
"adc rax, r11\n"
"mov qword ptr [r12+184], rax\n"
"mulx r11, rax, qword ptr [r10+192]\n"
"adc rax, r9\n"
"mov qword ptr [r12+192], rax\n"
"adc r11, rcx\n"
"mov qword ptr [r12+200], r11\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+208], xmm0\n"
"movdqu xmmword ptr [r12+224], xmm0\n"
"movdqu xmmword ptr [r12+240], xmm0\n"
"movdqu xmmword ptr [r12+256], xmm0\n"
"movdqu xmmword ptr [r12+272], xmm0\n"
"movdqu xmmword ptr [r12+288], xmm0\n"
"movdqu xmmword ptr [r12+304], xmm0\n"
"movdqu xmmword ptr [r12+320], xmm0\n"
"movdqu xmmword ptr [r12+336], xmm0\n"
"movdqu xmmword ptr [r12+352], xmm0\n"
"movdqu xmmword ptr [r12+368], xmm0\n"
"movdqu xmmword ptr [r12+384], xmm0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 24\n"
".Lsq25_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+88]\n"
"mov qword ptr [rdi+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+96]\n"
"mov qword ptr [rdi+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+104]\n"
"mov qword ptr [rdi+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+112]\n"
"mov qword ptr [rdi+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+120]\n"
"mov qword ptr [rdi+120], rax\n"
"mulx r11, rax, qword ptr [r10+128]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+128]\n"
"mov qword ptr [rdi+128], rax\n"
"mulx r9, rax, qword ptr [r10+136]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+136]\n"
"mov qword ptr [rdi+136], rax\n"
"mulx r11, rax, qword ptr [r10+144]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+144]\n"
"mov qword ptr [rdi+144], rax\n"
"mulx r9, rax, qword ptr [r10+152]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+152]\n"
"mov qword ptr [rdi+152], rax\n"
"mulx r11, rax, qword ptr [r10+160]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+160]\n"
"mov qword ptr [rdi+160], rax\n"
"mulx r9, rax, qword ptr [r10+168]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+168]\n"
"mov qword ptr [rdi+168], rax\n"
"mulx r11, rax, qword ptr [r10+176]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+176]\n"
"mov qword ptr [rdi+176], rax\n"
"mulx r9, rax, qword ptr [r10+184]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+184]\n"
"mov qword ptr [rdi+184], rax\n"
"mulx r11, rax, qword ptr [r10+192]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+192]\n"
"mov qword ptr [rdi+192], rax\n"
"mov rax, r11\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+200]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq25_next\n"
".Lsq25_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq25_prop\n"
".Lsq25_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq25_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq26\n"
".weak gjbin_mul_basecase_sq26\n"
"gjbin_mul_basecase_sq26:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adc rax, r11\n"
"mov qword ptr [r12+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adc rax, r9\n"
"mov qword ptr [r12+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adc rax, r11\n"
"mov qword ptr [r12+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adc rax, r9\n"
"mov qword ptr [r12+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adc rax, r11\n"
"mov qword ptr [r12+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adc rax, r9\n"
"mov qword ptr [r12+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adc rax, r11\n"
"mov qword ptr [r12+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adc rax, r9\n"
"mov qword ptr [r12+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adc rax, r11\n"
"mov qword ptr [r12+120], rax\n"
"mulx r11, rax, qword ptr [r10+128]\n"
"adc rax, r9\n"
"mov qword ptr [r12+128], rax\n"
"mulx r9, rax, qword ptr [r10+136]\n"
"adc rax, r11\n"
"mov qword ptr [r12+136], rax\n"
"mulx r11, rax, qword ptr [r10+144]\n"
"adc rax, r9\n"
"mov qword ptr [r12+144], rax\n"
"mulx r9, rax, qword ptr [r10+152]\n"
"adc rax, r11\n"
"mov qword ptr [r12+152], rax\n"
"mulx r11, rax, qword ptr [r10+160]\n"
"adc rax, r9\n"
"mov qword ptr [r12+160], rax\n"
"mulx r9, rax, qword ptr [r10+168]\n"
"adc rax, r11\n"
"mov qword ptr [r12+168], rax\n"
"mulx r11, rax, qword ptr [r10+176]\n"
"adc rax, r9\n"
"mov qword ptr [r12+176], rax\n"
"mulx r9, rax, qword ptr [r10+184]\n"
"adc rax, r11\n"
"mov qword ptr [r12+184], rax\n"
"mulx r11, rax, qword ptr [r10+192]\n"
"adc rax, r9\n"
"mov qword ptr [r12+192], rax\n"
"mulx r9, rax, qword ptr [r10+200]\n"
"adc rax, r11\n"
"mov qword ptr [r12+200], rax\n"
"adc r9, rcx\n"
"mov qword ptr [r12+208], r9\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+216], xmm0\n"
"movdqu xmmword ptr [r12+232], xmm0\n"
"movdqu xmmword ptr [r12+248], xmm0\n"
"movdqu xmmword ptr [r12+264], xmm0\n"
"movdqu xmmword ptr [r12+280], xmm0\n"
"movdqu xmmword ptr [r12+296], xmm0\n"
"movdqu xmmword ptr [r12+312], xmm0\n"
"movdqu xmmword ptr [r12+328], xmm0\n"
"movdqu xmmword ptr [r12+344], xmm0\n"
"movdqu xmmword ptr [r12+360], xmm0\n"
"movdqu xmmword ptr [r12+376], xmm0\n"
"movdqu xmmword ptr [r12+392], xmm0\n"
"mov qword ptr [r12+408], 0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 25\n"
".Lsq26_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+88]\n"
"mov qword ptr [rdi+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+96]\n"
"mov qword ptr [rdi+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+104]\n"
"mov qword ptr [rdi+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+112]\n"
"mov qword ptr [rdi+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+120]\n"
"mov qword ptr [rdi+120], rax\n"
"mulx r11, rax, qword ptr [r10+128]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+128]\n"
"mov qword ptr [rdi+128], rax\n"
"mulx r9, rax, qword ptr [r10+136]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+136]\n"
"mov qword ptr [rdi+136], rax\n"
"mulx r11, rax, qword ptr [r10+144]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+144]\n"
"mov qword ptr [rdi+144], rax\n"
"mulx r9, rax, qword ptr [r10+152]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+152]\n"
"mov qword ptr [rdi+152], rax\n"
"mulx r11, rax, qword ptr [r10+160]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+160]\n"
"mov qword ptr [rdi+160], rax\n"
"mulx r9, rax, qword ptr [r10+168]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+168]\n"
"mov qword ptr [rdi+168], rax\n"
"mulx r11, rax, qword ptr [r10+176]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+176]\n"
"mov qword ptr [rdi+176], rax\n"
"mulx r9, rax, qword ptr [r10+184]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+184]\n"
"mov qword ptr [rdi+184], rax\n"
"mulx r11, rax, qword ptr [r10+192]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+192]\n"
"mov qword ptr [rdi+192], rax\n"
"mulx r9, rax, qword ptr [r10+200]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+200]\n"
"mov qword ptr [rdi+200], rax\n"
"mov rax, r9\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+208]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq26_next\n"
".Lsq26_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq26_prop\n"
".Lsq26_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq26_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq27\n"
".weak gjbin_mul_basecase_sq27\n"
"gjbin_mul_basecase_sq27:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adc rax, r11\n"
"mov qword ptr [r12+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adc rax, r9\n"
"mov qword ptr [r12+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adc rax, r11\n"
"mov qword ptr [r12+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adc rax, r9\n"
"mov qword ptr [r12+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adc rax, r11\n"
"mov qword ptr [r12+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adc rax, r9\n"
"mov qword ptr [r12+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adc rax, r11\n"
"mov qword ptr [r12+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adc rax, r9\n"
"mov qword ptr [r12+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adc rax, r11\n"
"mov qword ptr [r12+120], rax\n"
"mulx r11, rax, qword ptr [r10+128]\n"
"adc rax, r9\n"
"mov qword ptr [r12+128], rax\n"
"mulx r9, rax, qword ptr [r10+136]\n"
"adc rax, r11\n"
"mov qword ptr [r12+136], rax\n"
"mulx r11, rax, qword ptr [r10+144]\n"
"adc rax, r9\n"
"mov qword ptr [r12+144], rax\n"
"mulx r9, rax, qword ptr [r10+152]\n"
"adc rax, r11\n"
"mov qword ptr [r12+152], rax\n"
"mulx r11, rax, qword ptr [r10+160]\n"
"adc rax, r9\n"
"mov qword ptr [r12+160], rax\n"
"mulx r9, rax, qword ptr [r10+168]\n"
"adc rax, r11\n"
"mov qword ptr [r12+168], rax\n"
"mulx r11, rax, qword ptr [r10+176]\n"
"adc rax, r9\n"
"mov qword ptr [r12+176], rax\n"
"mulx r9, rax, qword ptr [r10+184]\n"
"adc rax, r11\n"
"mov qword ptr [r12+184], rax\n"
"mulx r11, rax, qword ptr [r10+192]\n"
"adc rax, r9\n"
"mov qword ptr [r12+192], rax\n"
"mulx r9, rax, qword ptr [r10+200]\n"
"adc rax, r11\n"
"mov qword ptr [r12+200], rax\n"
"mulx r11, rax, qword ptr [r10+208]\n"
"adc rax, r9\n"
"mov qword ptr [r12+208], rax\n"
"adc r11, rcx\n"
"mov qword ptr [r12+216], r11\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+224], xmm0\n"
"movdqu xmmword ptr [r12+240], xmm0\n"
"movdqu xmmword ptr [r12+256], xmm0\n"
"movdqu xmmword ptr [r12+272], xmm0\n"
"movdqu xmmword ptr [r12+288], xmm0\n"
"movdqu xmmword ptr [r12+304], xmm0\n"
"movdqu xmmword ptr [r12+320], xmm0\n"
"movdqu xmmword ptr [r12+336], xmm0\n"
"movdqu xmmword ptr [r12+352], xmm0\n"
"movdqu xmmword ptr [r12+368], xmm0\n"
"movdqu xmmword ptr [r12+384], xmm0\n"
"movdqu xmmword ptr [r12+400], xmm0\n"
"movdqu xmmword ptr [r12+416], xmm0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 26\n"
".Lsq27_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+88]\n"
"mov qword ptr [rdi+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+96]\n"
"mov qword ptr [rdi+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+104]\n"
"mov qword ptr [rdi+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+112]\n"
"mov qword ptr [rdi+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+120]\n"
"mov qword ptr [rdi+120], rax\n"
"mulx r11, rax, qword ptr [r10+128]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+128]\n"
"mov qword ptr [rdi+128], rax\n"
"mulx r9, rax, qword ptr [r10+136]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+136]\n"
"mov qword ptr [rdi+136], rax\n"
"mulx r11, rax, qword ptr [r10+144]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+144]\n"
"mov qword ptr [rdi+144], rax\n"
"mulx r9, rax, qword ptr [r10+152]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+152]\n"
"mov qword ptr [rdi+152], rax\n"
"mulx r11, rax, qword ptr [r10+160]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+160]\n"
"mov qword ptr [rdi+160], rax\n"
"mulx r9, rax, qword ptr [r10+168]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+168]\n"
"mov qword ptr [rdi+168], rax\n"
"mulx r11, rax, qword ptr [r10+176]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+176]\n"
"mov qword ptr [rdi+176], rax\n"
"mulx r9, rax, qword ptr [r10+184]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+184]\n"
"mov qword ptr [rdi+184], rax\n"
"mulx r11, rax, qword ptr [r10+192]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+192]\n"
"mov qword ptr [rdi+192], rax\n"
"mulx r9, rax, qword ptr [r10+200]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+200]\n"
"mov qword ptr [rdi+200], rax\n"
"mulx r11, rax, qword ptr [r10+208]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+208]\n"
"mov qword ptr [rdi+208], rax\n"
"mov rax, r11\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+216]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq27_next\n"
".Lsq27_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq27_prop\n"
".Lsq27_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq27_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjbin_mul_basecase_sq28\n"
".weak gjbin_mul_basecase_sq28\n"
"gjbin_mul_basecase_sq28:\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r15, r9\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"xor ecx, ecx\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [r12], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [r12+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adc rax, r9\n"
"mov qword ptr [r12+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adc rax, r11\n"
"mov qword ptr [r12+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adc rax, r9\n"
"mov qword ptr [r12+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adc rax, r11\n"
"mov qword ptr [r12+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adc rax, r9\n"
"mov qword ptr [r12+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adc rax, r11\n"
"mov qword ptr [r12+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adc rax, r9\n"
"mov qword ptr [r12+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adc rax, r11\n"
"mov qword ptr [r12+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adc rax, r9\n"
"mov qword ptr [r12+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adc rax, r11\n"
"mov qword ptr [r12+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adc rax, r9\n"
"mov qword ptr [r12+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adc rax, r11\n"
"mov qword ptr [r12+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adc rax, r9\n"
"mov qword ptr [r12+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adc rax, r11\n"
"mov qword ptr [r12+120], rax\n"
"mulx r11, rax, qword ptr [r10+128]\n"
"adc rax, r9\n"
"mov qword ptr [r12+128], rax\n"
"mulx r9, rax, qword ptr [r10+136]\n"
"adc rax, r11\n"
"mov qword ptr [r12+136], rax\n"
"mulx r11, rax, qword ptr [r10+144]\n"
"adc rax, r9\n"
"mov qword ptr [r12+144], rax\n"
"mulx r9, rax, qword ptr [r10+152]\n"
"adc rax, r11\n"
"mov qword ptr [r12+152], rax\n"
"mulx r11, rax, qword ptr [r10+160]\n"
"adc rax, r9\n"
"mov qword ptr [r12+160], rax\n"
"mulx r9, rax, qword ptr [r10+168]\n"
"adc rax, r11\n"
"mov qword ptr [r12+168], rax\n"
"mulx r11, rax, qword ptr [r10+176]\n"
"adc rax, r9\n"
"mov qword ptr [r12+176], rax\n"
"mulx r9, rax, qword ptr [r10+184]\n"
"adc rax, r11\n"
"mov qword ptr [r12+184], rax\n"
"mulx r11, rax, qword ptr [r10+192]\n"
"adc rax, r9\n"
"mov qword ptr [r12+192], rax\n"
"mulx r9, rax, qword ptr [r10+200]\n"
"adc rax, r11\n"
"mov qword ptr [r12+200], rax\n"
"mulx r11, rax, qword ptr [r10+208]\n"
"adc rax, r9\n"
"mov qword ptr [r12+208], rax\n"
"mulx r9, rax, qword ptr [r10+216]\n"
"adc rax, r11\n"
"mov qword ptr [r12+216], rax\n"
"adc r9, rcx\n"
"mov qword ptr [r12+224], r9\n"
"pxor xmm0, xmm0\n"
"movdqu xmmword ptr [r12+232], xmm0\n"
"movdqu xmmword ptr [r12+248], xmm0\n"
"movdqu xmmword ptr [r12+264], xmm0\n"
"movdqu xmmword ptr [r12+280], xmm0\n"
"movdqu xmmword ptr [r12+296], xmm0\n"
"movdqu xmmword ptr [r12+312], xmm0\n"
"movdqu xmmword ptr [r12+328], xmm0\n"
"movdqu xmmword ptr [r12+344], xmm0\n"
"movdqu xmmword ptr [r12+360], xmm0\n"
"movdqu xmmword ptr [r12+376], xmm0\n"
"movdqu xmmword ptr [r12+392], xmm0\n"
"movdqu xmmword ptr [r12+408], xmm0\n"
"movdqu xmmword ptr [r12+424], xmm0\n"
"mov qword ptr [r12+440], 0\n"
"lea r8, [r12+8]\n"
"lea r13, [r13+8]\n"
"mov r14, 27\n"
".Lsq28_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"mulx r11, rax, qword ptr [r10+64]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+64]\n"
"mov qword ptr [rdi+64], rax\n"
"mulx r9, rax, qword ptr [r10+72]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+72]\n"
"mov qword ptr [rdi+72], rax\n"
"mulx r11, rax, qword ptr [r10+80]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+80]\n"
"mov qword ptr [rdi+80], rax\n"
"mulx r9, rax, qword ptr [r10+88]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+88]\n"
"mov qword ptr [rdi+88], rax\n"
"mulx r11, rax, qword ptr [r10+96]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+96]\n"
"mov qword ptr [rdi+96], rax\n"
"mulx r9, rax, qword ptr [r10+104]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+104]\n"
"mov qword ptr [rdi+104], rax\n"
"mulx r11, rax, qword ptr [r10+112]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+112]\n"
"mov qword ptr [rdi+112], rax\n"
"mulx r9, rax, qword ptr [r10+120]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+120]\n"
"mov qword ptr [rdi+120], rax\n"
"mulx r11, rax, qword ptr [r10+128]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+128]\n"
"mov qword ptr [rdi+128], rax\n"
"mulx r9, rax, qword ptr [r10+136]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+136]\n"
"mov qword ptr [rdi+136], rax\n"
"mulx r11, rax, qword ptr [r10+144]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+144]\n"
"mov qword ptr [rdi+144], rax\n"
"mulx r9, rax, qword ptr [r10+152]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+152]\n"
"mov qword ptr [rdi+152], rax\n"
"mulx r11, rax, qword ptr [r10+160]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+160]\n"
"mov qword ptr [rdi+160], rax\n"
"mulx r9, rax, qword ptr [r10+168]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+168]\n"
"mov qword ptr [rdi+168], rax\n"
"mulx r11, rax, qword ptr [r10+176]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+176]\n"
"mov qword ptr [rdi+176], rax\n"
"mulx r9, rax, qword ptr [r10+184]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+184]\n"
"mov qword ptr [rdi+184], rax\n"
"mulx r11, rax, qword ptr [r10+192]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+192]\n"
"mov qword ptr [rdi+192], rax\n"
"mulx r9, rax, qword ptr [r10+200]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+200]\n"
"mov qword ptr [rdi+200], rax\n"
"mulx r11, rax, qword ptr [r10+208]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+208]\n"
"mov qword ptr [rdi+208], rax\n"
"mulx r9, rax, qword ptr [r10+216]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+216]\n"
"mov qword ptr [rdi+216], rax\n"
"mov rax, r9\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"lea rdi, [rdi+224]\n"
"add qword ptr [rdi], rax\n"
"jnc .Lsq28_next\n"
".Lsq28_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lsq28_prop\n"
".Lsq28_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lsq28_outer\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"ret\n"
".globl gjasm_kara_finish\n"
".weak gjasm_kara_finish\n"
"gjasm_kara_finish:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push rsi\n"
"push r12\n"
"mov rdi, rcx\n"
"mov rsi, r8\n"
"mov r12, rdx\n"
"sub r12, r9\n"
"mov r10, qword ptr [rsp+80]\n"
"mov r11, qword ptr [rsp+88]\n"
"lea rbp, [r10 + r11*8]\n"
"mov rbx, -1\n"
"mov rcx, r9\n"
"xor eax, eax\n"
"stc\n"
"jrcxz .Lkf_p2pre\n"
".Lkf_p1:\n"
"mov rdx, qword ptr [rsi]\n"
"not rdx\n"
"mov rax, qword ptr [rdi]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [r10]\n"
"adox rdx, rax\n"
"mov qword ptr [r10], rdx\n"
"lea rdi, [rdi+8]\n"
"lea rsi, [rsi+8]\n"
"lea r10, [r10+8]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lkf_p2start\n"
"jmp .Lkf_p1\n"
".Lkf_p2pre:\n"
"mov rcx, r12\n"
"jrcxz .Lkf_done_loop\n"
"jmp .Lkf_p2\n"
".Lkf_p2start:\n"
"mov rcx, r12\n"
"jrcxz .Lkf_done_loop\n"
".Lkf_p2:\n"
"mov rax, qword ptr [rdi]\n"
"adcx rax, rbx\n"
"mov rdx, qword ptr [r10]\n"
"adox rdx, rax\n"
"mov qword ptr [r10], rdx\n"
"lea rdi, [rdi+8]\n"
"lea r10, [r10+8]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lkf_done_loop\n"
"jmp .Lkf_p2\n"
".Lkf_done_loop:\n"
"seto al\n"
"test al, al\n"
"jz .Lkf_done\n"
".Lkf_prop:\n"
"cmp r10, rbp\n"
"jae .Lkf_done\n"
"add qword ptr [r10], 1\n"
"jnc .Lkf_done\n"
"add r10, 8\n"
"jmp .Lkf_prop\n"
".Lkf_done:\n"
"pop r12\n"
"pop rsi\n"
"pop rdi\n"
"pop rbp\n"
"pop rbx\n"
"ret\n"
".globl gjbin_kara_a26\n"
".weak gjbin_kara_a26\n"
"gjbin_kara_a26:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push rsi\n"
"push r12\n"
"sub rsp, 48\n"
"mov rsi, rcx\n"
"mov rdi, rdx\n"
"mov rbx, r8\n"
"mov rbp, r9\n"
"lea r10, [rsi]\n"
"lea r11, [rbp+224]\n"
"xor ecx, ecx\n"
"mov rax, qword ptr [r10+0]\n"
"adc rax, qword ptr [r10+104]\n"
"mov qword ptr [r11+0], rax\n"
"mov rax, qword ptr [r10+8]\n"
"adc rax, qword ptr [r10+112]\n"
"mov qword ptr [r11+8], rax\n"
"mov rax, qword ptr [r10+16]\n"
"adc rax, qword ptr [r10+120]\n"
"mov qword ptr [r11+16], rax\n"
"mov rax, qword ptr [r10+24]\n"
"adc rax, qword ptr [r10+128]\n"
"mov qword ptr [r11+24], rax\n"
"mov rax, qword ptr [r10+32]\n"
"adc rax, qword ptr [r10+136]\n"
"mov qword ptr [r11+32], rax\n"
"mov rax, qword ptr [r10+40]\n"
"adc rax, qword ptr [r10+144]\n"
"mov qword ptr [r11+40], rax\n"
"mov rax, qword ptr [r10+48]\n"
"adc rax, qword ptr [r10+152]\n"
"mov qword ptr [r11+48], rax\n"
"mov rax, qword ptr [r10+56]\n"
"adc rax, qword ptr [r10+160]\n"
"mov qword ptr [r11+56], rax\n"
"mov rax, qword ptr [r10+64]\n"
"adc rax, qword ptr [r10+168]\n"
"mov qword ptr [r11+64], rax\n"
"mov rax, qword ptr [r10+72]\n"
"adc rax, qword ptr [r10+176]\n"
"mov qword ptr [r11+72], rax\n"
"mov rax, qword ptr [r10+80]\n"
"adc rax, qword ptr [r10+184]\n"
"mov qword ptr [r11+80], rax\n"
"mov rax, qword ptr [r10+88]\n"
"adc rax, qword ptr [r10+192]\n"
"mov qword ptr [r11+88], rax\n"
"mov rax, qword ptr [r10+96]\n"
"adc rax, qword ptr [r10+200]\n"
"mov qword ptr [r11+96], rax\n"
"adc rcx, 0\n"
"mov qword ptr [r11+104], rcx\n"
"lea r10, [rdi]\n"
"lea r11, [rbp+336]\n"
"xor ecx, ecx\n"
"mov rax, qword ptr [r10+0]\n"
"adc rax, qword ptr [r10+104]\n"
"mov qword ptr [r11+0], rax\n"
"mov rax, qword ptr [r10+8]\n"
"adc rax, qword ptr [r10+112]\n"
"mov qword ptr [r11+8], rax\n"
"mov rax, qword ptr [r10+16]\n"
"adc rax, qword ptr [r10+120]\n"
"mov qword ptr [r11+16], rax\n"
"mov rax, qword ptr [r10+24]\n"
"adc rax, qword ptr [r10+128]\n"
"mov qword ptr [r11+24], rax\n"
"mov rax, qword ptr [r10+32]\n"
"adc rax, qword ptr [r10+136]\n"
"mov qword ptr [r11+32], rax\n"
"mov rax, qword ptr [r10+40]\n"
"adc rax, qword ptr [r10+144]\n"
"mov qword ptr [r11+40], rax\n"
"mov rax, qword ptr [r10+48]\n"
"adc rax, qword ptr [r10+152]\n"
"mov qword ptr [r11+48], rax\n"
"mov rax, qword ptr [r10+56]\n"
"adc rax, qword ptr [r10+160]\n"
"mov qword ptr [r11+56], rax\n"
"mov rax, qword ptr [r10+64]\n"
"adc rax, qword ptr [r10+168]\n"
"mov qword ptr [r11+64], rax\n"
"mov rax, qword ptr [r10+72]\n"
"adc rax, qword ptr [r10+176]\n"
"mov qword ptr [r11+72], rax\n"
"mov rax, qword ptr [r10+80]\n"
"adc rax, qword ptr [r10+184]\n"
"mov qword ptr [r11+80], rax\n"
"mov rax, qword ptr [r10+88]\n"
"adc rax, qword ptr [r10+192]\n"
"mov qword ptr [r11+88], rax\n"
"mov rax, qword ptr [r10+96]\n"
"adc rax, qword ptr [r10+200]\n"
"mov qword ptr [r11+96], rax\n"
"adc rcx, 0\n"
"mov qword ptr [r11+104], rcx\n"
"lea rcx, [rbx]\n"
"lea rdx, [rsi]\n"
"mov r8, 13\n"
"lea r9, [rdi]\n"
"mov qword ptr [rsp+32], 13\n"
"call gjbin_mul_basecase_sq13\n"
"lea rcx, [rbx+208]\n"
"lea rdx, [rsi+104]\n"
"mov r8, 13\n"
"lea r9, [rdi+104]\n"
"mov qword ptr [rsp+32], 13\n"
"call gjbin_mul_basecase_sq13\n"
"lea rcx, [rbp]\n"
"lea rdx, [rbp+224]\n"
"mov r8, 13\n"
"lea r9, [rbp+336]\n"
"mov qword ptr [rsp+32], 13\n"
"call gjbin_mul_basecase_sq13\n"
"mov qword ptr [rbp+208], 0\n"
"mov qword ptr [rbp+216], 0\n"
"mov rax, qword ptr [rbp+328]\n"
"mov rdx, qword ptr [rbp+440]\n"
"mov rcx, rax\n"
"or rcx, rdx\n"
"jz .La26_nocorr\n"
"test rax, rax\n"
"jz .La26_cbonly\n"
"clc\n"
"mov rax, qword ptr [rbp+336]\n"
"adc qword ptr [rbp+104], rax\n"
"mov rax, qword ptr [rbp+344]\n"
"adc qword ptr [rbp+112], rax\n"
"mov rax, qword ptr [rbp+352]\n"
"adc qword ptr [rbp+120], rax\n"
"mov rax, qword ptr [rbp+360]\n"
"adc qword ptr [rbp+128], rax\n"
"mov rax, qword ptr [rbp+368]\n"
"adc qword ptr [rbp+136], rax\n"
"mov rax, qword ptr [rbp+376]\n"
"adc qword ptr [rbp+144], rax\n"
"mov rax, qword ptr [rbp+384]\n"
"adc qword ptr [rbp+152], rax\n"
"mov rax, qword ptr [rbp+392]\n"
"adc qword ptr [rbp+160], rax\n"
"mov rax, qword ptr [rbp+400]\n"
"adc qword ptr [rbp+168], rax\n"
"mov rax, qword ptr [rbp+408]\n"
"adc qword ptr [rbp+176], rax\n"
"mov rax, qword ptr [rbp+416]\n"
"adc qword ptr [rbp+184], rax\n"
"mov rax, qword ptr [rbp+424]\n"
"adc qword ptr [rbp+192], rax\n"
"mov rax, qword ptr [rbp+432]\n"
"adc qword ptr [rbp+200], rax\n"
"adc qword ptr [rbp+208], 0\n"
"adc qword ptr [rbp+216], 0\n"
"test rdx, rdx\n"
"jz .La26_corr_done\n"
"clc\n"
"mov rax, qword ptr [rbp+224]\n"
"adc qword ptr [rbp+104], rax\n"
"mov rax, qword ptr [rbp+232]\n"
"adc qword ptr [rbp+112], rax\n"
"mov rax, qword ptr [rbp+240]\n"
"adc qword ptr [rbp+120], rax\n"
"mov rax, qword ptr [rbp+248]\n"
"adc qword ptr [rbp+128], rax\n"
"mov rax, qword ptr [rbp+256]\n"
"adc qword ptr [rbp+136], rax\n"
"mov rax, qword ptr [rbp+264]\n"
"adc qword ptr [rbp+144], rax\n"
"mov rax, qword ptr [rbp+272]\n"
"adc qword ptr [rbp+152], rax\n"
"mov rax, qword ptr [rbp+280]\n"
"adc qword ptr [rbp+160], rax\n"
"mov rax, qword ptr [rbp+288]\n"
"adc qword ptr [rbp+168], rax\n"
"mov rax, qword ptr [rbp+296]\n"
"adc qword ptr [rbp+176], rax\n"
"mov rax, qword ptr [rbp+304]\n"
"adc qword ptr [rbp+184], rax\n"
"mov rax, qword ptr [rbp+312]\n"
"adc qword ptr [rbp+192], rax\n"
"mov rax, qword ptr [rbp+320]\n"
"adc qword ptr [rbp+200], rax\n"
"adc qword ptr [rbp+208], 0\n"
"adc qword ptr [rbp+216], 0\n"
"add qword ptr [rbp+208], 1\n"
"adc qword ptr [rbp+216], 0\n"
"jmp .La26_corr_done\n"
".La26_cbonly:\n"
"clc\n"
"mov rax, qword ptr [rbp+224]\n"
"adc qword ptr [rbp+104], rax\n"
"mov rax, qword ptr [rbp+232]\n"
"adc qword ptr [rbp+112], rax\n"
"mov rax, qword ptr [rbp+240]\n"
"adc qword ptr [rbp+120], rax\n"
"mov rax, qword ptr [rbp+248]\n"
"adc qword ptr [rbp+128], rax\n"
"mov rax, qword ptr [rbp+256]\n"
"adc qword ptr [rbp+136], rax\n"
"mov rax, qword ptr [rbp+264]\n"
"adc qword ptr [rbp+144], rax\n"
"mov rax, qword ptr [rbp+272]\n"
"adc qword ptr [rbp+152], rax\n"
"mov rax, qword ptr [rbp+280]\n"
"adc qword ptr [rbp+160], rax\n"
"mov rax, qword ptr [rbp+288]\n"
"adc qword ptr [rbp+168], rax\n"
"mov rax, qword ptr [rbp+296]\n"
"adc qword ptr [rbp+176], rax\n"
"mov rax, qword ptr [rbp+304]\n"
"adc qword ptr [rbp+184], rax\n"
"mov rax, qword ptr [rbp+312]\n"
"adc qword ptr [rbp+192], rax\n"
"mov rax, qword ptr [rbp+320]\n"
"adc qword ptr [rbp+200], rax\n"
"adc qword ptr [rbp+208], 0\n"
"adc qword ptr [rbp+216], 0\n"
".La26_corr_done:\n"
".La26_nocorr:\n"
"clc\n"
"mov rax, qword ptr [rbp+0]\n"
"sbb rax, qword ptr [rbx+0]\n"
"mov qword ptr [rbp+0], rax\n"
"mov rax, qword ptr [rbp+8]\n"
"sbb rax, qword ptr [rbx+8]\n"
"mov qword ptr [rbp+8], rax\n"
"mov rax, qword ptr [rbp+16]\n"
"sbb rax, qword ptr [rbx+16]\n"
"mov qword ptr [rbp+16], rax\n"
"mov rax, qword ptr [rbp+24]\n"
"sbb rax, qword ptr [rbx+24]\n"
"mov qword ptr [rbp+24], rax\n"
"mov rax, qword ptr [rbp+32]\n"
"sbb rax, qword ptr [rbx+32]\n"
"mov qword ptr [rbp+32], rax\n"
"mov rax, qword ptr [rbp+40]\n"
"sbb rax, qword ptr [rbx+40]\n"
"mov qword ptr [rbp+40], rax\n"
"mov rax, qword ptr [rbp+48]\n"
"sbb rax, qword ptr [rbx+48]\n"
"mov qword ptr [rbp+48], rax\n"
"mov rax, qword ptr [rbp+56]\n"
"sbb rax, qword ptr [rbx+56]\n"
"mov qword ptr [rbp+56], rax\n"
"mov rax, qword ptr [rbp+64]\n"
"sbb rax, qword ptr [rbx+64]\n"
"mov qword ptr [rbp+64], rax\n"
"mov rax, qword ptr [rbp+72]\n"
"sbb rax, qword ptr [rbx+72]\n"
"mov qword ptr [rbp+72], rax\n"
"mov rax, qword ptr [rbp+80]\n"
"sbb rax, qword ptr [rbx+80]\n"
"mov qword ptr [rbp+80], rax\n"
"mov rax, qword ptr [rbp+88]\n"
"sbb rax, qword ptr [rbx+88]\n"
"mov qword ptr [rbp+88], rax\n"
"mov rax, qword ptr [rbp+96]\n"
"sbb rax, qword ptr [rbx+96]\n"
"mov qword ptr [rbp+96], rax\n"
"mov rax, qword ptr [rbp+104]\n"
"sbb rax, qword ptr [rbx+104]\n"
"mov qword ptr [rbp+104], rax\n"
"mov rax, qword ptr [rbp+112]\n"
"sbb rax, qword ptr [rbx+112]\n"
"mov qword ptr [rbp+112], rax\n"
"mov rax, qword ptr [rbp+120]\n"
"sbb rax, qword ptr [rbx+120]\n"
"mov qword ptr [rbp+120], rax\n"
"mov rax, qword ptr [rbp+128]\n"
"sbb rax, qword ptr [rbx+128]\n"
"mov qword ptr [rbp+128], rax\n"
"mov rax, qword ptr [rbp+136]\n"
"sbb rax, qword ptr [rbx+136]\n"
"mov qword ptr [rbp+136], rax\n"
"mov rax, qword ptr [rbp+144]\n"
"sbb rax, qword ptr [rbx+144]\n"
"mov qword ptr [rbp+144], rax\n"
"mov rax, qword ptr [rbp+152]\n"
"sbb rax, qword ptr [rbx+152]\n"
"mov qword ptr [rbp+152], rax\n"
"mov rax, qword ptr [rbp+160]\n"
"sbb rax, qword ptr [rbx+160]\n"
"mov qword ptr [rbp+160], rax\n"
"mov rax, qword ptr [rbp+168]\n"
"sbb rax, qword ptr [rbx+168]\n"
"mov qword ptr [rbp+168], rax\n"
"mov rax, qword ptr [rbp+176]\n"
"sbb rax, qword ptr [rbx+176]\n"
"mov qword ptr [rbp+176], rax\n"
"mov rax, qword ptr [rbp+184]\n"
"sbb rax, qword ptr [rbx+184]\n"
"mov qword ptr [rbp+184], rax\n"
"mov rax, qword ptr [rbp+192]\n"
"sbb rax, qword ptr [rbx+192]\n"
"mov qword ptr [rbp+192], rax\n"
"mov rax, qword ptr [rbp+200]\n"
"sbb rax, qword ptr [rbx+200]\n"
"mov qword ptr [rbp+200], rax\n"
"sbb qword ptr [rbp+208], 0\n"
"sbb qword ptr [rbp+216], 0\n"
"mov r12, -1\n"
"xor eax, eax\n"
"stc\n"
"mov rdx, qword ptr [rbx+208]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+0]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+104]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+104], rdx\n"
"mov rdx, qword ptr [rbx+216]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+8]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+112]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+112], rdx\n"
"mov rdx, qword ptr [rbx+224]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+16]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+120]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+120], rdx\n"
"mov rdx, qword ptr [rbx+232]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+24]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+128]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+128], rdx\n"
"mov rdx, qword ptr [rbx+240]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+32]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+136]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+136], rdx\n"
"mov rdx, qword ptr [rbx+248]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+40]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+144]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+144], rdx\n"
"mov rdx, qword ptr [rbx+256]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+48]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+152]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+152], rdx\n"
"mov rdx, qword ptr [rbx+264]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+56]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+160]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+160], rdx\n"
"mov rdx, qword ptr [rbx+272]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+64]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+168]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+168], rdx\n"
"mov rdx, qword ptr [rbx+280]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+72]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+176]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+176], rdx\n"
"mov rdx, qword ptr [rbx+288]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+80]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+184]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+184], rdx\n"
"mov rdx, qword ptr [rbx+296]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+88]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+192]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+192], rdx\n"
"mov rdx, qword ptr [rbx+304]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+96]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+200]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+200], rdx\n"
"mov rdx, qword ptr [rbx+312]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+104]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+208]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+208], rdx\n"
"mov rdx, qword ptr [rbx+320]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+112]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+216]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+216], rdx\n"
"mov rdx, qword ptr [rbx+328]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+120]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+224]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+224], rdx\n"
"mov rdx, qword ptr [rbx+336]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+128]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+232]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+232], rdx\n"
"mov rdx, qword ptr [rbx+344]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+136]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+240]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+240], rdx\n"
"mov rdx, qword ptr [rbx+352]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+144]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+248]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+248], rdx\n"
"mov rdx, qword ptr [rbx+360]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+152]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+256]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+256], rdx\n"
"mov rdx, qword ptr [rbx+368]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+160]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+264]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+264], rdx\n"
"mov rdx, qword ptr [rbx+376]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+168]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+272]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+272], rdx\n"
"mov rdx, qword ptr [rbx+384]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+176]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+280]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+280], rdx\n"
"mov rdx, qword ptr [rbx+392]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+184]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+288]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+288], rdx\n"
"mov rdx, qword ptr [rbx+400]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+192]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+296]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+296], rdx\n"
"mov rdx, qword ptr [rbx+408]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+200]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+304]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+304], rdx\n"
"mov rax, qword ptr [rbp+208]\n"
"adcx rax, r12\n"
"mov rdx, qword ptr [rbx+312]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+312], rdx\n"
"mov rax, qword ptr [rbp+216]\n"
"adcx rax, r12\n"
"mov rdx, qword ptr [rbx+320]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+320], rdx\n"
"seto al\n"
"test al, al\n"
"jz .La26_done\n"
"lea rdi, [rbx+328]\n"
"lea rsi, [rbx+416]\n"
".La26_prop:\n"
"cmp rdi, rsi\n"
"jae .La26_done\n"
"add qword ptr [rdi], 1\n"
"jnc .La26_done\n"
"add rdi, 8\n"
"jmp .La26_prop\n"
".La26_done:\n"
"add rsp, 48\n"
"pop r12\n"
"pop rsi\n"
"pop rdi\n"
"pop rbp\n"
"pop rbx\n"
"ret\n"
".globl gjbin_kara_a52\n"
".weak gjbin_kara_a52\n"
"gjbin_kara_a52:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push rsi\n"
"push r12\n"
"sub rsp, 48\n"
"mov rsi, rcx\n"
"mov rdi, rdx\n"
"mov rbx, r8\n"
"mov rbp, r9\n"
"lea r10, [rsi]\n"
"lea r11, [rbp+432]\n"
"xor ecx, ecx\n"
"mov rax, qword ptr [r10+0]\n"
"adc rax, qword ptr [r10+208]\n"
"mov qword ptr [r11+0], rax\n"
"mov rax, qword ptr [r10+8]\n"
"adc rax, qword ptr [r10+216]\n"
"mov qword ptr [r11+8], rax\n"
"mov rax, qword ptr [r10+16]\n"
"adc rax, qword ptr [r10+224]\n"
"mov qword ptr [r11+16], rax\n"
"mov rax, qword ptr [r10+24]\n"
"adc rax, qword ptr [r10+232]\n"
"mov qword ptr [r11+24], rax\n"
"mov rax, qword ptr [r10+32]\n"
"adc rax, qword ptr [r10+240]\n"
"mov qword ptr [r11+32], rax\n"
"mov rax, qword ptr [r10+40]\n"
"adc rax, qword ptr [r10+248]\n"
"mov qword ptr [r11+40], rax\n"
"mov rax, qword ptr [r10+48]\n"
"adc rax, qword ptr [r10+256]\n"
"mov qword ptr [r11+48], rax\n"
"mov rax, qword ptr [r10+56]\n"
"adc rax, qword ptr [r10+264]\n"
"mov qword ptr [r11+56], rax\n"
"mov rax, qword ptr [r10+64]\n"
"adc rax, qword ptr [r10+272]\n"
"mov qword ptr [r11+64], rax\n"
"mov rax, qword ptr [r10+72]\n"
"adc rax, qword ptr [r10+280]\n"
"mov qword ptr [r11+72], rax\n"
"mov rax, qword ptr [r10+80]\n"
"adc rax, qword ptr [r10+288]\n"
"mov qword ptr [r11+80], rax\n"
"mov rax, qword ptr [r10+88]\n"
"adc rax, qword ptr [r10+296]\n"
"mov qword ptr [r11+88], rax\n"
"mov rax, qword ptr [r10+96]\n"
"adc rax, qword ptr [r10+304]\n"
"mov qword ptr [r11+96], rax\n"
"mov rax, qword ptr [r10+104]\n"
"adc rax, qword ptr [r10+312]\n"
"mov qword ptr [r11+104], rax\n"
"mov rax, qword ptr [r10+112]\n"
"adc rax, qword ptr [r10+320]\n"
"mov qword ptr [r11+112], rax\n"
"mov rax, qword ptr [r10+120]\n"
"adc rax, qword ptr [r10+328]\n"
"mov qword ptr [r11+120], rax\n"
"mov rax, qword ptr [r10+128]\n"
"adc rax, qword ptr [r10+336]\n"
"mov qword ptr [r11+128], rax\n"
"mov rax, qword ptr [r10+136]\n"
"adc rax, qword ptr [r10+344]\n"
"mov qword ptr [r11+136], rax\n"
"mov rax, qword ptr [r10+144]\n"
"adc rax, qword ptr [r10+352]\n"
"mov qword ptr [r11+144], rax\n"
"mov rax, qword ptr [r10+152]\n"
"adc rax, qword ptr [r10+360]\n"
"mov qword ptr [r11+152], rax\n"
"mov rax, qword ptr [r10+160]\n"
"adc rax, qword ptr [r10+368]\n"
"mov qword ptr [r11+160], rax\n"
"mov rax, qword ptr [r10+168]\n"
"adc rax, qword ptr [r10+376]\n"
"mov qword ptr [r11+168], rax\n"
"mov rax, qword ptr [r10+176]\n"
"adc rax, qword ptr [r10+384]\n"
"mov qword ptr [r11+176], rax\n"
"mov rax, qword ptr [r10+184]\n"
"adc rax, qword ptr [r10+392]\n"
"mov qword ptr [r11+184], rax\n"
"mov rax, qword ptr [r10+192]\n"
"adc rax, qword ptr [r10+400]\n"
"mov qword ptr [r11+192], rax\n"
"mov rax, qword ptr [r10+200]\n"
"adc rax, qword ptr [r10+408]\n"
"mov qword ptr [r11+200], rax\n"
"adc rcx, 0\n"
"mov qword ptr [r11+208], rcx\n"
"lea r10, [rdi]\n"
"lea r11, [rbp+648]\n"
"xor ecx, ecx\n"
"mov rax, qword ptr [r10+0]\n"
"adc rax, qword ptr [r10+208]\n"
"mov qword ptr [r11+0], rax\n"
"mov rax, qword ptr [r10+8]\n"
"adc rax, qword ptr [r10+216]\n"
"mov qword ptr [r11+8], rax\n"
"mov rax, qword ptr [r10+16]\n"
"adc rax, qword ptr [r10+224]\n"
"mov qword ptr [r11+16], rax\n"
"mov rax, qword ptr [r10+24]\n"
"adc rax, qword ptr [r10+232]\n"
"mov qword ptr [r11+24], rax\n"
"mov rax, qword ptr [r10+32]\n"
"adc rax, qword ptr [r10+240]\n"
"mov qword ptr [r11+32], rax\n"
"mov rax, qword ptr [r10+40]\n"
"adc rax, qword ptr [r10+248]\n"
"mov qword ptr [r11+40], rax\n"
"mov rax, qword ptr [r10+48]\n"
"adc rax, qword ptr [r10+256]\n"
"mov qword ptr [r11+48], rax\n"
"mov rax, qword ptr [r10+56]\n"
"adc rax, qword ptr [r10+264]\n"
"mov qword ptr [r11+56], rax\n"
"mov rax, qword ptr [r10+64]\n"
"adc rax, qword ptr [r10+272]\n"
"mov qword ptr [r11+64], rax\n"
"mov rax, qword ptr [r10+72]\n"
"adc rax, qword ptr [r10+280]\n"
"mov qword ptr [r11+72], rax\n"
"mov rax, qword ptr [r10+80]\n"
"adc rax, qword ptr [r10+288]\n"
"mov qword ptr [r11+80], rax\n"
"mov rax, qword ptr [r10+88]\n"
"adc rax, qword ptr [r10+296]\n"
"mov qword ptr [r11+88], rax\n"
"mov rax, qword ptr [r10+96]\n"
"adc rax, qword ptr [r10+304]\n"
"mov qword ptr [r11+96], rax\n"
"mov rax, qword ptr [r10+104]\n"
"adc rax, qword ptr [r10+312]\n"
"mov qword ptr [r11+104], rax\n"
"mov rax, qword ptr [r10+112]\n"
"adc rax, qword ptr [r10+320]\n"
"mov qword ptr [r11+112], rax\n"
"mov rax, qword ptr [r10+120]\n"
"adc rax, qword ptr [r10+328]\n"
"mov qword ptr [r11+120], rax\n"
"mov rax, qword ptr [r10+128]\n"
"adc rax, qword ptr [r10+336]\n"
"mov qword ptr [r11+128], rax\n"
"mov rax, qword ptr [r10+136]\n"
"adc rax, qword ptr [r10+344]\n"
"mov qword ptr [r11+136], rax\n"
"mov rax, qword ptr [r10+144]\n"
"adc rax, qword ptr [r10+352]\n"
"mov qword ptr [r11+144], rax\n"
"mov rax, qword ptr [r10+152]\n"
"adc rax, qword ptr [r10+360]\n"
"mov qword ptr [r11+152], rax\n"
"mov rax, qword ptr [r10+160]\n"
"adc rax, qword ptr [r10+368]\n"
"mov qword ptr [r11+160], rax\n"
"mov rax, qword ptr [r10+168]\n"
"adc rax, qword ptr [r10+376]\n"
"mov qword ptr [r11+168], rax\n"
"mov rax, qword ptr [r10+176]\n"
"adc rax, qword ptr [r10+384]\n"
"mov qword ptr [r11+176], rax\n"
"mov rax, qword ptr [r10+184]\n"
"adc rax, qword ptr [r10+392]\n"
"mov qword ptr [r11+184], rax\n"
"mov rax, qword ptr [r10+192]\n"
"adc rax, qword ptr [r10+400]\n"
"mov qword ptr [r11+192], rax\n"
"mov rax, qword ptr [r10+200]\n"
"adc rax, qword ptr [r10+408]\n"
"mov qword ptr [r11+200], rax\n"
"adc rcx, 0\n"
"mov qword ptr [r11+208], rcx\n"
"lea rcx, [rsi]\n"
"lea rdx, [rdi]\n"
"lea r8, [rbx]\n"
"lea r9, [rbp+864]\n"
"call gjbin_kara_a26\n"
"lea rcx, [rsi+208]\n"
"lea rdx, [rdi+208]\n"
"lea r8, [rbx+416]\n"
"lea r9, [rbp+864]\n"
"call gjbin_kara_a26\n"
"lea rcx, [rbp+432]\n"
"lea rdx, [rbp+648]\n"
"lea r8, [rbp]\n"
"lea r9, [rbp+864]\n"
"call gjbin_kara_a26\n"
"mov qword ptr [rbp+416], 0\n"
"mov qword ptr [rbp+424], 0\n"
"mov rax, qword ptr [rbp+640]\n"
"mov rdx, qword ptr [rbp+856]\n"
"mov rcx, rax\n"
"or rcx, rdx\n"
"jz .La52_nocorr\n"
"test rax, rax\n"
"jz .La52_cbonly\n"
"clc\n"
"mov rax, qword ptr [rbp+648]\n"
"adc qword ptr [rbp+208], rax\n"
"mov rax, qword ptr [rbp+656]\n"
"adc qword ptr [rbp+216], rax\n"
"mov rax, qword ptr [rbp+664]\n"
"adc qword ptr [rbp+224], rax\n"
"mov rax, qword ptr [rbp+672]\n"
"adc qword ptr [rbp+232], rax\n"
"mov rax, qword ptr [rbp+680]\n"
"adc qword ptr [rbp+240], rax\n"
"mov rax, qword ptr [rbp+688]\n"
"adc qword ptr [rbp+248], rax\n"
"mov rax, qword ptr [rbp+696]\n"
"adc qword ptr [rbp+256], rax\n"
"mov rax, qword ptr [rbp+704]\n"
"adc qword ptr [rbp+264], rax\n"
"mov rax, qword ptr [rbp+712]\n"
"adc qword ptr [rbp+272], rax\n"
"mov rax, qword ptr [rbp+720]\n"
"adc qword ptr [rbp+280], rax\n"
"mov rax, qword ptr [rbp+728]\n"
"adc qword ptr [rbp+288], rax\n"
"mov rax, qword ptr [rbp+736]\n"
"adc qword ptr [rbp+296], rax\n"
"mov rax, qword ptr [rbp+744]\n"
"adc qword ptr [rbp+304], rax\n"
"mov rax, qword ptr [rbp+752]\n"
"adc qword ptr [rbp+312], rax\n"
"mov rax, qword ptr [rbp+760]\n"
"adc qword ptr [rbp+320], rax\n"
"mov rax, qword ptr [rbp+768]\n"
"adc qword ptr [rbp+328], rax\n"
"mov rax, qword ptr [rbp+776]\n"
"adc qword ptr [rbp+336], rax\n"
"mov rax, qword ptr [rbp+784]\n"
"adc qword ptr [rbp+344], rax\n"
"mov rax, qword ptr [rbp+792]\n"
"adc qword ptr [rbp+352], rax\n"
"mov rax, qword ptr [rbp+800]\n"
"adc qword ptr [rbp+360], rax\n"
"mov rax, qword ptr [rbp+808]\n"
"adc qword ptr [rbp+368], rax\n"
"mov rax, qword ptr [rbp+816]\n"
"adc qword ptr [rbp+376], rax\n"
"mov rax, qword ptr [rbp+824]\n"
"adc qword ptr [rbp+384], rax\n"
"mov rax, qword ptr [rbp+832]\n"
"adc qword ptr [rbp+392], rax\n"
"mov rax, qword ptr [rbp+840]\n"
"adc qword ptr [rbp+400], rax\n"
"mov rax, qword ptr [rbp+848]\n"
"adc qword ptr [rbp+408], rax\n"
"adc qword ptr [rbp+416], 0\n"
"adc qword ptr [rbp+424], 0\n"
"test rdx, rdx\n"
"jz .La52_corr_done\n"
"clc\n"
"mov rax, qword ptr [rbp+432]\n"
"adc qword ptr [rbp+208], rax\n"
"mov rax, qword ptr [rbp+440]\n"
"adc qword ptr [rbp+216], rax\n"
"mov rax, qword ptr [rbp+448]\n"
"adc qword ptr [rbp+224], rax\n"
"mov rax, qword ptr [rbp+456]\n"
"adc qword ptr [rbp+232], rax\n"
"mov rax, qword ptr [rbp+464]\n"
"adc qword ptr [rbp+240], rax\n"
"mov rax, qword ptr [rbp+472]\n"
"adc qword ptr [rbp+248], rax\n"
"mov rax, qword ptr [rbp+480]\n"
"adc qword ptr [rbp+256], rax\n"
"mov rax, qword ptr [rbp+488]\n"
"adc qword ptr [rbp+264], rax\n"
"mov rax, qword ptr [rbp+496]\n"
"adc qword ptr [rbp+272], rax\n"
"mov rax, qword ptr [rbp+504]\n"
"adc qword ptr [rbp+280], rax\n"
"mov rax, qword ptr [rbp+512]\n"
"adc qword ptr [rbp+288], rax\n"
"mov rax, qword ptr [rbp+520]\n"
"adc qword ptr [rbp+296], rax\n"
"mov rax, qword ptr [rbp+528]\n"
"adc qword ptr [rbp+304], rax\n"
"mov rax, qword ptr [rbp+536]\n"
"adc qword ptr [rbp+312], rax\n"
"mov rax, qword ptr [rbp+544]\n"
"adc qword ptr [rbp+320], rax\n"
"mov rax, qword ptr [rbp+552]\n"
"adc qword ptr [rbp+328], rax\n"
"mov rax, qword ptr [rbp+560]\n"
"adc qword ptr [rbp+336], rax\n"
"mov rax, qword ptr [rbp+568]\n"
"adc qword ptr [rbp+344], rax\n"
"mov rax, qword ptr [rbp+576]\n"
"adc qword ptr [rbp+352], rax\n"
"mov rax, qword ptr [rbp+584]\n"
"adc qword ptr [rbp+360], rax\n"
"mov rax, qword ptr [rbp+592]\n"
"adc qword ptr [rbp+368], rax\n"
"mov rax, qword ptr [rbp+600]\n"
"adc qword ptr [rbp+376], rax\n"
"mov rax, qword ptr [rbp+608]\n"
"adc qword ptr [rbp+384], rax\n"
"mov rax, qword ptr [rbp+616]\n"
"adc qword ptr [rbp+392], rax\n"
"mov rax, qword ptr [rbp+624]\n"
"adc qword ptr [rbp+400], rax\n"
"mov rax, qword ptr [rbp+632]\n"
"adc qword ptr [rbp+408], rax\n"
"adc qword ptr [rbp+416], 0\n"
"adc qword ptr [rbp+424], 0\n"
"add qword ptr [rbp+416], 1\n"
"adc qword ptr [rbp+424], 0\n"
"jmp .La52_corr_done\n"
".La52_cbonly:\n"
"clc\n"
"mov rax, qword ptr [rbp+432]\n"
"adc qword ptr [rbp+208], rax\n"
"mov rax, qword ptr [rbp+440]\n"
"adc qword ptr [rbp+216], rax\n"
"mov rax, qword ptr [rbp+448]\n"
"adc qword ptr [rbp+224], rax\n"
"mov rax, qword ptr [rbp+456]\n"
"adc qword ptr [rbp+232], rax\n"
"mov rax, qword ptr [rbp+464]\n"
"adc qword ptr [rbp+240], rax\n"
"mov rax, qword ptr [rbp+472]\n"
"adc qword ptr [rbp+248], rax\n"
"mov rax, qword ptr [rbp+480]\n"
"adc qword ptr [rbp+256], rax\n"
"mov rax, qword ptr [rbp+488]\n"
"adc qword ptr [rbp+264], rax\n"
"mov rax, qword ptr [rbp+496]\n"
"adc qword ptr [rbp+272], rax\n"
"mov rax, qword ptr [rbp+504]\n"
"adc qword ptr [rbp+280], rax\n"
"mov rax, qword ptr [rbp+512]\n"
"adc qword ptr [rbp+288], rax\n"
"mov rax, qword ptr [rbp+520]\n"
"adc qword ptr [rbp+296], rax\n"
"mov rax, qword ptr [rbp+528]\n"
"adc qword ptr [rbp+304], rax\n"
"mov rax, qword ptr [rbp+536]\n"
"adc qword ptr [rbp+312], rax\n"
"mov rax, qword ptr [rbp+544]\n"
"adc qword ptr [rbp+320], rax\n"
"mov rax, qword ptr [rbp+552]\n"
"adc qword ptr [rbp+328], rax\n"
"mov rax, qword ptr [rbp+560]\n"
"adc qword ptr [rbp+336], rax\n"
"mov rax, qword ptr [rbp+568]\n"
"adc qword ptr [rbp+344], rax\n"
"mov rax, qword ptr [rbp+576]\n"
"adc qword ptr [rbp+352], rax\n"
"mov rax, qword ptr [rbp+584]\n"
"adc qword ptr [rbp+360], rax\n"
"mov rax, qword ptr [rbp+592]\n"
"adc qword ptr [rbp+368], rax\n"
"mov rax, qword ptr [rbp+600]\n"
"adc qword ptr [rbp+376], rax\n"
"mov rax, qword ptr [rbp+608]\n"
"adc qword ptr [rbp+384], rax\n"
"mov rax, qword ptr [rbp+616]\n"
"adc qword ptr [rbp+392], rax\n"
"mov rax, qword ptr [rbp+624]\n"
"adc qword ptr [rbp+400], rax\n"
"mov rax, qword ptr [rbp+632]\n"
"adc qword ptr [rbp+408], rax\n"
"adc qword ptr [rbp+416], 0\n"
"adc qword ptr [rbp+424], 0\n"
".La52_corr_done:\n"
".La52_nocorr:\n"
"clc\n"
"mov rax, qword ptr [rbp+0]\n"
"sbb rax, qword ptr [rbx+0]\n"
"mov qword ptr [rbp+0], rax\n"
"mov rax, qword ptr [rbp+8]\n"
"sbb rax, qword ptr [rbx+8]\n"
"mov qword ptr [rbp+8], rax\n"
"mov rax, qword ptr [rbp+16]\n"
"sbb rax, qword ptr [rbx+16]\n"
"mov qword ptr [rbp+16], rax\n"
"mov rax, qword ptr [rbp+24]\n"
"sbb rax, qword ptr [rbx+24]\n"
"mov qword ptr [rbp+24], rax\n"
"mov rax, qword ptr [rbp+32]\n"
"sbb rax, qword ptr [rbx+32]\n"
"mov qword ptr [rbp+32], rax\n"
"mov rax, qword ptr [rbp+40]\n"
"sbb rax, qword ptr [rbx+40]\n"
"mov qword ptr [rbp+40], rax\n"
"mov rax, qword ptr [rbp+48]\n"
"sbb rax, qword ptr [rbx+48]\n"
"mov qword ptr [rbp+48], rax\n"
"mov rax, qword ptr [rbp+56]\n"
"sbb rax, qword ptr [rbx+56]\n"
"mov qword ptr [rbp+56], rax\n"
"mov rax, qword ptr [rbp+64]\n"
"sbb rax, qword ptr [rbx+64]\n"
"mov qword ptr [rbp+64], rax\n"
"mov rax, qword ptr [rbp+72]\n"
"sbb rax, qword ptr [rbx+72]\n"
"mov qword ptr [rbp+72], rax\n"
"mov rax, qword ptr [rbp+80]\n"
"sbb rax, qword ptr [rbx+80]\n"
"mov qword ptr [rbp+80], rax\n"
"mov rax, qword ptr [rbp+88]\n"
"sbb rax, qword ptr [rbx+88]\n"
"mov qword ptr [rbp+88], rax\n"
"mov rax, qword ptr [rbp+96]\n"
"sbb rax, qword ptr [rbx+96]\n"
"mov qword ptr [rbp+96], rax\n"
"mov rax, qword ptr [rbp+104]\n"
"sbb rax, qword ptr [rbx+104]\n"
"mov qword ptr [rbp+104], rax\n"
"mov rax, qword ptr [rbp+112]\n"
"sbb rax, qword ptr [rbx+112]\n"
"mov qword ptr [rbp+112], rax\n"
"mov rax, qword ptr [rbp+120]\n"
"sbb rax, qword ptr [rbx+120]\n"
"mov qword ptr [rbp+120], rax\n"
"mov rax, qword ptr [rbp+128]\n"
"sbb rax, qword ptr [rbx+128]\n"
"mov qword ptr [rbp+128], rax\n"
"mov rax, qword ptr [rbp+136]\n"
"sbb rax, qword ptr [rbx+136]\n"
"mov qword ptr [rbp+136], rax\n"
"mov rax, qword ptr [rbp+144]\n"
"sbb rax, qword ptr [rbx+144]\n"
"mov qword ptr [rbp+144], rax\n"
"mov rax, qword ptr [rbp+152]\n"
"sbb rax, qword ptr [rbx+152]\n"
"mov qword ptr [rbp+152], rax\n"
"mov rax, qword ptr [rbp+160]\n"
"sbb rax, qword ptr [rbx+160]\n"
"mov qword ptr [rbp+160], rax\n"
"mov rax, qword ptr [rbp+168]\n"
"sbb rax, qword ptr [rbx+168]\n"
"mov qword ptr [rbp+168], rax\n"
"mov rax, qword ptr [rbp+176]\n"
"sbb rax, qword ptr [rbx+176]\n"
"mov qword ptr [rbp+176], rax\n"
"mov rax, qword ptr [rbp+184]\n"
"sbb rax, qword ptr [rbx+184]\n"
"mov qword ptr [rbp+184], rax\n"
"mov rax, qword ptr [rbp+192]\n"
"sbb rax, qword ptr [rbx+192]\n"
"mov qword ptr [rbp+192], rax\n"
"mov rax, qword ptr [rbp+200]\n"
"sbb rax, qword ptr [rbx+200]\n"
"mov qword ptr [rbp+200], rax\n"
"mov rax, qword ptr [rbp+208]\n"
"sbb rax, qword ptr [rbx+208]\n"
"mov qword ptr [rbp+208], rax\n"
"mov rax, qword ptr [rbp+216]\n"
"sbb rax, qword ptr [rbx+216]\n"
"mov qword ptr [rbp+216], rax\n"
"mov rax, qword ptr [rbp+224]\n"
"sbb rax, qword ptr [rbx+224]\n"
"mov qword ptr [rbp+224], rax\n"
"mov rax, qword ptr [rbp+232]\n"
"sbb rax, qword ptr [rbx+232]\n"
"mov qword ptr [rbp+232], rax\n"
"mov rax, qword ptr [rbp+240]\n"
"sbb rax, qword ptr [rbx+240]\n"
"mov qword ptr [rbp+240], rax\n"
"mov rax, qword ptr [rbp+248]\n"
"sbb rax, qword ptr [rbx+248]\n"
"mov qword ptr [rbp+248], rax\n"
"mov rax, qword ptr [rbp+256]\n"
"sbb rax, qword ptr [rbx+256]\n"
"mov qword ptr [rbp+256], rax\n"
"mov rax, qword ptr [rbp+264]\n"
"sbb rax, qword ptr [rbx+264]\n"
"mov qword ptr [rbp+264], rax\n"
"mov rax, qword ptr [rbp+272]\n"
"sbb rax, qword ptr [rbx+272]\n"
"mov qword ptr [rbp+272], rax\n"
"mov rax, qword ptr [rbp+280]\n"
"sbb rax, qword ptr [rbx+280]\n"
"mov qword ptr [rbp+280], rax\n"
"mov rax, qword ptr [rbp+288]\n"
"sbb rax, qword ptr [rbx+288]\n"
"mov qword ptr [rbp+288], rax\n"
"mov rax, qword ptr [rbp+296]\n"
"sbb rax, qword ptr [rbx+296]\n"
"mov qword ptr [rbp+296], rax\n"
"mov rax, qword ptr [rbp+304]\n"
"sbb rax, qword ptr [rbx+304]\n"
"mov qword ptr [rbp+304], rax\n"
"mov rax, qword ptr [rbp+312]\n"
"sbb rax, qword ptr [rbx+312]\n"
"mov qword ptr [rbp+312], rax\n"
"mov rax, qword ptr [rbp+320]\n"
"sbb rax, qword ptr [rbx+320]\n"
"mov qword ptr [rbp+320], rax\n"
"mov rax, qword ptr [rbp+328]\n"
"sbb rax, qword ptr [rbx+328]\n"
"mov qword ptr [rbp+328], rax\n"
"mov rax, qword ptr [rbp+336]\n"
"sbb rax, qword ptr [rbx+336]\n"
"mov qword ptr [rbp+336], rax\n"
"mov rax, qword ptr [rbp+344]\n"
"sbb rax, qword ptr [rbx+344]\n"
"mov qword ptr [rbp+344], rax\n"
"mov rax, qword ptr [rbp+352]\n"
"sbb rax, qword ptr [rbx+352]\n"
"mov qword ptr [rbp+352], rax\n"
"mov rax, qword ptr [rbp+360]\n"
"sbb rax, qword ptr [rbx+360]\n"
"mov qword ptr [rbp+360], rax\n"
"mov rax, qword ptr [rbp+368]\n"
"sbb rax, qword ptr [rbx+368]\n"
"mov qword ptr [rbp+368], rax\n"
"mov rax, qword ptr [rbp+376]\n"
"sbb rax, qword ptr [rbx+376]\n"
"mov qword ptr [rbp+376], rax\n"
"mov rax, qword ptr [rbp+384]\n"
"sbb rax, qword ptr [rbx+384]\n"
"mov qword ptr [rbp+384], rax\n"
"mov rax, qword ptr [rbp+392]\n"
"sbb rax, qword ptr [rbx+392]\n"
"mov qword ptr [rbp+392], rax\n"
"mov rax, qword ptr [rbp+400]\n"
"sbb rax, qword ptr [rbx+400]\n"
"mov qword ptr [rbp+400], rax\n"
"mov rax, qword ptr [rbp+408]\n"
"sbb rax, qword ptr [rbx+408]\n"
"mov qword ptr [rbp+408], rax\n"
"sbb qword ptr [rbp+416], 0\n"
"sbb qword ptr [rbp+424], 0\n"
"mov r12, -1\n"
"xor eax, eax\n"
"stc\n"
"mov rdx, qword ptr [rbx+416]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+0]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+208]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+208], rdx\n"
"mov rdx, qword ptr [rbx+424]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+8]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+216]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+216], rdx\n"
"mov rdx, qword ptr [rbx+432]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+16]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+224]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+224], rdx\n"
"mov rdx, qword ptr [rbx+440]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+24]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+232]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+232], rdx\n"
"mov rdx, qword ptr [rbx+448]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+32]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+240]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+240], rdx\n"
"mov rdx, qword ptr [rbx+456]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+40]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+248]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+248], rdx\n"
"mov rdx, qword ptr [rbx+464]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+48]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+256]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+256], rdx\n"
"mov rdx, qword ptr [rbx+472]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+56]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+264]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+264], rdx\n"
"mov rdx, qword ptr [rbx+480]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+64]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+272]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+272], rdx\n"
"mov rdx, qword ptr [rbx+488]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+72]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+280]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+280], rdx\n"
"mov rdx, qword ptr [rbx+496]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+80]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+288]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+288], rdx\n"
"mov rdx, qword ptr [rbx+504]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+88]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+296]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+296], rdx\n"
"mov rdx, qword ptr [rbx+512]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+96]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+304]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+304], rdx\n"
"mov rdx, qword ptr [rbx+520]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+104]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+312]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+312], rdx\n"
"mov rdx, qword ptr [rbx+528]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+112]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+320]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+320], rdx\n"
"mov rdx, qword ptr [rbx+536]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+120]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+328]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+328], rdx\n"
"mov rdx, qword ptr [rbx+544]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+128]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+336]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+336], rdx\n"
"mov rdx, qword ptr [rbx+552]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+136]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+344]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+344], rdx\n"
"mov rdx, qword ptr [rbx+560]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+144]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+352]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+352], rdx\n"
"mov rdx, qword ptr [rbx+568]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+152]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+360]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+360], rdx\n"
"mov rdx, qword ptr [rbx+576]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+160]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+368]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+368], rdx\n"
"mov rdx, qword ptr [rbx+584]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+168]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+376]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+376], rdx\n"
"mov rdx, qword ptr [rbx+592]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+176]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+384]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+384], rdx\n"
"mov rdx, qword ptr [rbx+600]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+184]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+392]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+392], rdx\n"
"mov rdx, qword ptr [rbx+608]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+192]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+400]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+400], rdx\n"
"mov rdx, qword ptr [rbx+616]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+200]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+408]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+408], rdx\n"
"mov rdx, qword ptr [rbx+624]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+208]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+416]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+416], rdx\n"
"mov rdx, qword ptr [rbx+632]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+216]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+424]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+424], rdx\n"
"mov rdx, qword ptr [rbx+640]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+224]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+432]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+432], rdx\n"
"mov rdx, qword ptr [rbx+648]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+232]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+440]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+440], rdx\n"
"mov rdx, qword ptr [rbx+656]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+240]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+448]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+448], rdx\n"
"mov rdx, qword ptr [rbx+664]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+248]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+456]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+456], rdx\n"
"mov rdx, qword ptr [rbx+672]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+256]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+464]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+464], rdx\n"
"mov rdx, qword ptr [rbx+680]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+264]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+472]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+472], rdx\n"
"mov rdx, qword ptr [rbx+688]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+272]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+480]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+480], rdx\n"
"mov rdx, qword ptr [rbx+696]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+280]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+488]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+488], rdx\n"
"mov rdx, qword ptr [rbx+704]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+288]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+496]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+496], rdx\n"
"mov rdx, qword ptr [rbx+712]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+296]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+504]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+504], rdx\n"
"mov rdx, qword ptr [rbx+720]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+304]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+512]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+512], rdx\n"
"mov rdx, qword ptr [rbx+728]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+312]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+520]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+520], rdx\n"
"mov rdx, qword ptr [rbx+736]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+320]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+528]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+528], rdx\n"
"mov rdx, qword ptr [rbx+744]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+328]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+536]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+536], rdx\n"
"mov rdx, qword ptr [rbx+752]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+336]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+544]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+544], rdx\n"
"mov rdx, qword ptr [rbx+760]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+344]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+552]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+552], rdx\n"
"mov rdx, qword ptr [rbx+768]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+352]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+560]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+560], rdx\n"
"mov rdx, qword ptr [rbx+776]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+360]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+568]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+568], rdx\n"
"mov rdx, qword ptr [rbx+784]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+368]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+576]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+576], rdx\n"
"mov rdx, qword ptr [rbx+792]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+376]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+584]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+584], rdx\n"
"mov rdx, qword ptr [rbx+800]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+384]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+592]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+592], rdx\n"
"mov rdx, qword ptr [rbx+808]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+392]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+600]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+600], rdx\n"
"mov rdx, qword ptr [rbx+816]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+400]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+608]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+608], rdx\n"
"mov rdx, qword ptr [rbx+824]\n"
"not rdx\n"
"mov rax, qword ptr [rbp+408]\n"
"adcx rax, rdx\n"
"mov rdx, qword ptr [rbx+616]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+616], rdx\n"
"mov rax, qword ptr [rbp+416]\n"
"adcx rax, r12\n"
"mov rdx, qword ptr [rbx+624]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+624], rdx\n"
"mov rax, qword ptr [rbp+424]\n"
"adcx rax, r12\n"
"mov rdx, qword ptr [rbx+632]\n"
"adox rdx, rax\n"
"mov qword ptr [rbx+632], rdx\n"
"seto al\n"
"test al, al\n"
"jz .La52_done\n"
"lea rdi, [rbx+640]\n"
"lea rsi, [rbx+832]\n"
".La52_prop:\n"
"cmp rdi, rsi\n"
"jae .La52_done\n"
"add qword ptr [rdi], 1\n"
"jnc .La52_done\n"
"add rdi, 8\n"
"jmp .La52_prop\n"
".La52_done:\n"
"add rsp, 48\n"
"pop r12\n"
"pop rsi\n"
"pop rdi\n"
"pop rbp\n"
"pop rbx\n"
"ret\n"
".att_syntax prefix\n");
#endif

#if GJ_WIN64_GNU_ASM
__asm__(
".text\n"
".intel_syntax noprefix\n"
// void gjbin_mul_basecase(u64 *r, const u64 *a, size_t na, const u64 *b, size_t nb)\n"
// Win64: rcx=r, rdx=a, r8=na, r9=b, [rsp+40]=nb\n"
".weak gjasm_mul_basecase\n"
"gjasm_mul_basecase:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, rcx\n"
"mov r13, rdx\n"
"mov r14, r8\n"
"mov r15, r9\n"
"mov rbp, qword ptr [rsp+96]\n"
"mov rdx, qword ptr [r13]\n"
"mov r10, r15\n"
"mov rdi, r12\n"
"mulx r11, rax, qword ptr [r10]\n"
"mov qword ptr [rdi], rax\n"
"lea rcx, [rbp-1]\n"
"jrcxz .Lmb_row0_one\n"
"clc\n"
".Lmb_row0_loop:\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adc rax, r11\n"
"mov qword ptr [rdi+8], rax\n"
"mov r11, r9\n"
"lea r10, [r10+8]\n"
"lea rdi, [rdi+8]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lmb_row0_end\n"
"jmp .Lmb_row0_loop\n"
".Lmb_row0_end:\n"
"adc r11, rcx\n"
"mov qword ptr [rdi+8], r11\n"
"jmp .Lmb_row0_store\n"
".Lmb_row0_one:\n"
"mov qword ptr [rdi+8], r11\n"
".Lmb_row0_store:\n"
"lea rdi, [rdi+16]\n"
"lea rcx, [r14-1]\n"
"xor eax, eax\n"
"mov rdx, rcx\n"
"shr rcx, 2\n"
"and edx, 3\n"
"test rcx, rcx\n"
"jz .Lmb_zremchk\n"
".Lmb_zloop:\n"
"mov qword ptr [rdi], rax\n"
"mov qword ptr [rdi+8], rax\n"
"mov qword ptr [rdi+16], rax\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"dec rcx\n"
"jnz .Lmb_zloop\n"
".Lmb_zremchk:\n"
"test edx, edx\n"
"jz .Lmb_zdone\n"
".Lmb_zrem:\n"
"mov qword ptr [rdi], rax\n"
"lea rdi, [rdi+8]\n"
"dec edx\n"
"jnz .Lmb_zrem\n"
".Lmb_zdone:\n"
"add r13, 8\n"
"lea r8, [r12+8]\n"
"mov rbx, rbp\n"
"and ebx, 7\n"
"lea r14, [r14-1]\n"
"test r14, r14\n"
"jz .Lmb_done\n"
".Lmb_outer:\n"
"mov rdi, r8\n"
"mov r10, r15\n"
"mov rdx, qword ptr [r13]\n"
"mov rcx, rbp\n"
"shr rcx, 3\n"
"test rcx, rcx\n"
"jz .Lmb_nogroup\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
".Lmb_loop8:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"mulx r9, rax, qword ptr [r10+56]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+56]\n"
"mov qword ptr [rdi+56], rax\n"
"lea rdi, [rdi+64]\n"
"lea r10, [r10+64]\n"
"lea rcx, [rcx-1]\n"
"jrcxz .Lmb_after_loop8\n"
"jmp .Lmb_loop8\n"
".Lmb_after_loop8:\n"
"jmp .Lmb_dispatch\n"
".Lmb_nogroup:\n"
"xor eax, eax\n"
"xor r9d, r9d\n"
".Lmb_dispatch:\n"
"lea rcx, [rip+.Lmb_tab]\n"
"movsxd rax, dword ptr [rcx+rbx*4]\n"
"lea rax, [rcx+rax]\n"
"jmp rax\n"
".Lmb_tc0:\n"
"mov rax, r9\n"
"jmp .Lmb_carry2\n"
".Lmb_tc1:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"lea rdi, [rdi+8]\n"
"lea r10, [r10+8]\n"
"mov rax, r11\n"
"jmp .Lmb_carry2\n"
".Lmb_tc2:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"lea rdi, [rdi+16]\n"
"lea r10, [r10+16]\n"
"mov rax, r9\n"
"jmp .Lmb_carry2\n"
".Lmb_tc3:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"lea rdi, [rdi+24]\n"
"lea r10, [r10+24]\n"
"mov rax, r11\n"
"jmp .Lmb_carry2\n"
".Lmb_tc4:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"lea rdi, [rdi+32]\n"
"lea r10, [r10+32]\n"
"mov rax, r9\n"
"jmp .Lmb_carry2\n"
".Lmb_tc5:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"lea rdi, [rdi+40]\n"
"lea r10, [r10+40]\n"
"mov rax, r11\n"
"jmp .Lmb_carry2\n"
".Lmb_tc6:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"lea rdi, [rdi+48]\n"
"lea r10, [r10+48]\n"
"mov rax, r9\n"
"jmp .Lmb_carry2\n"
".Lmb_tc7:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+0]\n"
"mov qword ptr [rdi+0], rax\n"
"mulx r9, rax, qword ptr [r10+8]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+8]\n"
"mov qword ptr [rdi+8], rax\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+16]\n"
"mov qword ptr [rdi+16], rax\n"
"mulx r9, rax, qword ptr [r10+24]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+24]\n"
"mov qword ptr [rdi+24], rax\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+32]\n"
"mov qword ptr [rdi+32], rax\n"
"mulx r9, rax, qword ptr [r10+40]\n"
"adox rax, r11\n"
"adcx rax, qword ptr [rdi+40]\n"
"mov qword ptr [rdi+40], rax\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"adcx rax, qword ptr [rdi+48]\n"
"mov qword ptr [rdi+48], rax\n"
"lea rdi, [rdi+56]\n"
"lea r10, [r10+56]\n"
"mov rax, r11\n"
"jmp .Lmb_carry2\n"
".Lmb_carry2:\n"
".Lmb_carry2_free:\n"
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
"add qword ptr [rdi], rax\n"
"jnc .Lmb_next\n"
".Lmb_prop:\n"
"add rdi, 8\n"
"add qword ptr [rdi], 1\n"
"jc .Lmb_prop\n"
".Lmb_next:\n"
"add r8, 8\n"
"add r13, 8\n"
"dec r14\n"
"jnz .Lmb_outer\n"
".Lmb_done:\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"pop rbp\n"
"pop rbx\n"
"ret\n"
".Lmb_tab:\n"
".long .Lmb_tc0-.Lmb_tab\n"
".long .Lmb_tc1-.Lmb_tab\n"
".long .Lmb_tc2-.Lmb_tab\n"
".long .Lmb_tc3-.Lmb_tab\n"
".long .Lmb_tc4-.Lmb_tab\n"
".long .Lmb_tc5-.Lmb_tab\n"
".long .Lmb_tc6-.Lmb_tab\n"
".long .Lmb_tc7-.Lmb_tab\n"
".att_syntax prefix\n");
#endif
// �ӷ����ں�: r[0..n) = a[0..n) + b[0..n) + cin�����ؽ�λ (0/1)
// Win64: rcx=r, rdx=a, r8=b, r9=n, [rsp+40]=cin
extern "C" u64 gjbin_add_nc(u64 *r, const u64 *a, const u64 *b, size_t n, u64 cin);
extern "C" u64 gjbin_add_n(u64 *r, const u64 *a, const u64 *b, size_t n);
// �������ں�: r[0..n) = a[0..n) - b[0..n) - bin�����ؽ�λ (0/1)
extern "C" u64 gjbin_sub_nc(u64 *r, const u64 *a, const u64 *b, size_t n, u64 bin);
extern "C" u64 gjbin_sub_n(u64 *r, const u64 *a, const u64 *b, size_t n);

#if GJ_WIN64_GNU_ASM && !defined(GJ_BIN_USE_GJ_ASM)
__asm__(
".text\n"
".intel_syntax noprefix\n"
// �ĸ��������Զ���չ����8 limb/�飬������ call��lea/dec/jnz ���ƻ� CF��
".weak gjbin_add_nc\n""gjbin_add_nc:\n""mov r10, qword ptr [rsp+40]\n""mov r11, r9\n""and r11d, 7\n""shr r9, 3\n""test r11, r11\n""jz .Lgjbin_add_nc_norem\n""test r9, r9\n""jz .Lgjbin_add_nc_remonly\n""bt r10, 0\n"".Lgjbin_add_nc_rem:\n""mov rax, qword ptr [rdx]\n""adc rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_add_nc_rem\n""jmp .Lgjbin_add_nc_grp\n"".Lgjbin_add_nc_remonly:\n""bt r10, 0\n"".Lgjbin_add_nc_rem2:\n""mov rax, qword ptr [rdx]\n""adc rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_add_nc_rem2\n""jmp .Lgjbin_add_nc_done\n"".Lgjbin_add_nc_norem:\n""test r9, r9\n""jz .Lgjbin_add_nc_zero\n""bt r10, 0\n"".Lgjbin_add_nc_grp:\n""mov rax, qword ptr [rdx+0]\n""adc rax, qword ptr [r8+0]\n""mov qword ptr [rcx+0], rax\n""mov rax, qword ptr [rdx+8]\n""adc rax, qword ptr [r8+8]\n""mov qword ptr [rcx+8], rax\n""mov rax, qword ptr [rdx+16]\n""adc rax, qword ptr [r8+16]\n""mov qword ptr [rcx+16], rax\n""mov rax, qword ptr [rdx+24]\n""adc rax, qword ptr [r8+24]\n""mov qword ptr [rcx+24], rax\n""mov rax, qword ptr [rdx+32]\n""adc rax, qword ptr [r8+32]\n""mov qword ptr [rcx+32], rax\n""mov rax, qword ptr [rdx+40]\n""adc rax, qword ptr [r8+40]\n""mov qword ptr [rcx+40], rax\n""mov rax, qword ptr [rdx+48]\n""adc rax, qword ptr [r8+48]\n""mov qword ptr [rcx+48], rax\n""mov rax, qword ptr [rdx+56]\n""adc rax, qword ptr [r8+56]\n""mov qword ptr [rcx+56], rax\n""lea rdx, [rdx+64]\n""lea r8, [r8+64]\n""lea rcx, [rcx+64]\n""dec r9\n""jnz .Lgjbin_add_nc_grp\n""jmp .Lgjbin_add_nc_done\n"".Lgjbin_add_nc_zero:\n""bt r10, 0\n"".Lgjbin_add_nc_done:\n""setc al\n""movzx eax, al\n""ret\n"".weak gjbin_add_n\n""gjbin_add_n:\n""xor r10d, r10d\n""mov r11, r9\n""and r11d, 7\n""shr r9, 3\n""test r11, r11\n""jz .Lgjbin_add_n_norem\n""test r9, r9\n""jz .Lgjbin_add_n_remonly\n""bt r10, 0\n"".Lgjbin_add_n_rem:\n""mov rax, qword ptr [rdx]\n""adc rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_add_n_rem\n""jmp .Lgjbin_add_n_grp\n"".Lgjbin_add_n_remonly:\n""bt r10, 0\n"".Lgjbin_add_n_rem2:\n""mov rax, qword ptr [rdx]\n""adc rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_add_n_rem2\n""jmp .Lgjbin_add_n_done\n"".Lgjbin_add_n_norem:\n""test r9, r9\n""jz .Lgjbin_add_n_zero\n""bt r10, 0\n"".Lgjbin_add_n_grp:\n""mov rax, qword ptr [rdx+0]\n""adc rax, qword ptr [r8+0]\n""mov qword ptr [rcx+0], rax\n""mov rax, qword ptr [rdx+8]\n""adc rax, qword ptr [r8+8]\n""mov qword ptr [rcx+8], rax\n""mov rax, qword ptr [rdx+16]\n""adc rax, qword ptr [r8+16]\n""mov qword ptr [rcx+16], rax\n""mov rax, qword ptr [rdx+24]\n""adc rax, qword ptr [r8+24]\n""mov qword ptr [rcx+24], rax\n""mov rax, qword ptr [rdx+32]\n""adc rax, qword ptr [r8+32]\n""mov qword ptr [rcx+32], rax\n""mov rax, qword ptr [rdx+40]\n""adc rax, qword ptr [r8+40]\n""mov qword ptr [rcx+40], rax\n""mov rax, qword ptr [rdx+48]\n""adc rax, qword ptr [r8+48]\n""mov qword ptr [rcx+48], rax\n""mov rax, qword ptr [rdx+56]\n""adc rax, qword ptr [r8+56]\n""mov qword ptr [rcx+56], rax\n""lea rdx, [rdx+64]\n""lea r8, [r8+64]\n""lea rcx, [rcx+64]\n""dec r9\n""jnz .Lgjbin_add_n_grp\n""jmp .Lgjbin_add_n_done\n"".Lgjbin_add_n_zero:\n""bt r10, 0\n"".Lgjbin_add_n_done:\n""setc al\n""movzx eax, al\n""ret\n"".weak gjbin_sub_nc\n""gjbin_sub_nc:\n""mov r10, qword ptr [rsp+40]\n""mov r11, r9\n""and r11d, 7\n""shr r9, 3\n""test r11, r11\n""jz .Lgjbin_sub_nc_norem\n""test r9, r9\n""jz .Lgjbin_sub_nc_remonly\n""bt r10, 0\n"".Lgjbin_sub_nc_rem:\n""mov rax, qword ptr [rdx]\n""sbb rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_sub_nc_rem\n""jmp .Lgjbin_sub_nc_grp\n"".Lgjbin_sub_nc_remonly:\n""bt r10, 0\n"".Lgjbin_sub_nc_rem2:\n""mov rax, qword ptr [rdx]\n""sbb rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_sub_nc_rem2\n""jmp .Lgjbin_sub_nc_done\n"".Lgjbin_sub_nc_norem:\n""test r9, r9\n""jz .Lgjbin_sub_nc_zero\n""bt r10, 0\n"".Lgjbin_sub_nc_grp:\n""mov rax, qword ptr [rdx+0]\n""sbb rax, qword ptr [r8+0]\n""mov qword ptr [rcx+0], rax\n""mov rax, qword ptr [rdx+8]\n""sbb rax, qword ptr [r8+8]\n""mov qword ptr [rcx+8], rax\n""mov rax, qword ptr [rdx+16]\n""sbb rax, qword ptr [r8+16]\n""mov qword ptr [rcx+16], rax\n""mov rax, qword ptr [rdx+24]\n""sbb rax, qword ptr [r8+24]\n""mov qword ptr [rcx+24], rax\n""mov rax, qword ptr [rdx+32]\n""sbb rax, qword ptr [r8+32]\n""mov qword ptr [rcx+32], rax\n""mov rax, qword ptr [rdx+40]\n""sbb rax, qword ptr [r8+40]\n""mov qword ptr [rcx+40], rax\n""mov rax, qword ptr [rdx+48]\n""sbb rax, qword ptr [r8+48]\n""mov qword ptr [rcx+48], rax\n""mov rax, qword ptr [rdx+56]\n""sbb rax, qword ptr [r8+56]\n""mov qword ptr [rcx+56], rax\n""lea rdx, [rdx+64]\n""lea r8, [r8+64]\n""lea rcx, [rcx+64]\n""dec r9\n""jnz .Lgjbin_sub_nc_grp\n""jmp .Lgjbin_sub_nc_done\n"".Lgjbin_sub_nc_zero:\n""bt r10, 0\n"".Lgjbin_sub_nc_done:\n""setc al\n""movzx eax, al\n""ret\n"".weak gjbin_sub_n\n""gjbin_sub_n:\n""xor r10d, r10d\n""mov r11, r9\n""and r11d, 7\n""shr r9, 3\n""test r11, r11\n""jz .Lgjbin_sub_n_norem\n""test r9, r9\n""jz .Lgjbin_sub_n_remonly\n""bt r10, 0\n"".Lgjbin_sub_n_rem:\n""mov rax, qword ptr [rdx]\n""sbb rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_sub_n_rem\n""jmp .Lgjbin_sub_n_grp\n"".Lgjbin_sub_n_remonly:\n""bt r10, 0\n"".Lgjbin_sub_n_rem2:\n""mov rax, qword ptr [rdx]\n""sbb rax, qword ptr [r8]\n""mov qword ptr [rcx], rax\n""lea rdx, [rdx+8]\n""lea r8, [r8+8]\n""lea rcx, [rcx+8]\n""dec r11\n""jnz .Lgjbin_sub_n_rem2\n""jmp .Lgjbin_sub_n_done\n"".Lgjbin_sub_n_norem:\n""test r9, r9\n""jz .Lgjbin_sub_n_zero\n""bt r10, 0\n"".Lgjbin_sub_n_grp:\n""mov rax, qword ptr [rdx+0]\n""sbb rax, qword ptr [r8+0]\n""mov qword ptr [rcx+0], rax\n""mov rax, qword ptr [rdx+8]\n""sbb rax, qword ptr [r8+8]\n""mov qword ptr [rcx+8], rax\n""mov rax, qword ptr [rdx+16]\n""sbb rax, qword ptr [r8+16]\n""mov qword ptr [rcx+16], rax\n""mov rax, qword ptr [rdx+24]\n""sbb rax, qword ptr [r8+24]\n""mov qword ptr [rcx+24], rax\n""mov rax, qword ptr [rdx+32]\n""sbb rax, qword ptr [r8+32]\n""mov qword ptr [rcx+32], rax\n""mov rax, qword ptr [rdx+40]\n""sbb rax, qword ptr [r8+40]\n""mov qword ptr [rcx+40], rax\n""mov rax, qword ptr [rdx+48]\n""sbb rax, qword ptr [r8+48]\n""mov qword ptr [rcx+48], rax\n""mov rax, qword ptr [rdx+56]\n""sbb rax, qword ptr [r8+56]\n""mov qword ptr [rcx+56], rax\n""lea rdx, [rdx+64]\n""lea r8, [r8+64]\n""lea rcx, [rcx+64]\n""dec r9\n""jnz .Lgjbin_sub_n_grp\n""jmp .Lgjbin_sub_n_done\n"".Lgjbin_sub_n_zero:\n""bt r10, 0\n"".Lgjbin_sub_n_done:\n""setc al\n""movzx eax, al\n""ret\n"".att_syntax prefix\n");
#endif
#if GJ_WIN64_GNU_ASM
__asm__(
".text\n"
".intel_syntax noprefix\n"
".weak gjasm_mul_1\n"
".p2align 5\n"
"gjasm_mul_1:\n"
"test r8, r8\n"
"jz .Lmul1p_zero\n"
"push rdi\n"
"push rsi\n"
"mov rdi, rcx\n"
"mov rsi, rdx\n"
"mov rdx, r8\n"
"mov rcx, r9\n"
"push rbx\n"
"push rbp\n"
"push r12\n"
"mov rbp, rdx\n"
"shr rbp, 2\n"
"test dl, 1\n"
"jnz .Lmul1p_bx1\n"
".Lmul1p_bx0:\n"
"test dl, 2\n"
"mov rdx, rcx\n"
"jnz .Lmul1p_b10\n"
".Lmul1p_b00:\n"
"mulx r8, r9, qword ptr [rsi]\n"
"mulx r10, r11, qword ptr [rsi+8]\n"
"mulx r12, rcx, qword ptr [rsi+16]\n"
"lea rdi, [rdi-32]\n"
"jmp .Lmul1p_lo0\n"
".Lmul1p_b10:\n"
"mulx r12, rcx, qword ptr [rsi]\n"
"mulx rax, rbx, qword ptr [rsi+8]\n"
"lea rdi, [rdi-16]\n"
"test rbp, rbp\n"
"jz .Lmul1p_cj2\n"
"mulx r8, r9, qword ptr [rsi+16]\n"
"lea rsi, [rsi+16]\n"
"jmp .Lmul1p_lo2\n"
".Lmul1p_bx1:\n"
"test dl, 2\n"
"mov rdx, rcx\n"
"jnz .Lmul1p_b11\n"
".Lmul1p_b01:\n"
"mulx rax, rbx, qword ptr [rsi]\n"
"lea rdi, [rdi-24]\n"
"test rbp, rbp\n"
"jz .Lmul1p_cj1\n"
"mulx r8, r9, qword ptr [rsi+8]\n"
"lea rsi, [rsi+8]\n"
"jmp .Lmul1p_lo1\n"
".Lmul1p_b11:\n"
"mulx r10, r11, qword ptr [rsi]\n"
"mulx r12, rcx, qword ptr [rsi+8]\n"
"mulx rax, rbx, qword ptr [rsi+16]\n"
"lea rdi, [rdi-8]\n"
"test rbp, rbp\n"
"jz .Lmul1p_cj3\n"
"lea rsi, [rsi+24]\n"
"jmp .Lmul1p_lo3\n"
".p2align 5\n"
".Lmul1p_top:\n"
"lea rdi, [rdi+32]\n"
"mov qword ptr [rdi], r9\n"
"adc r11, r8\n"
".Lmul1p_lo3:\n"
"mulx r8, r9, qword ptr [rsi]\n"
"mov qword ptr [rdi+8], r11\n"
"adc rcx, r10\n"
".Lmul1p_lo2:\n"
"mov qword ptr [rdi+16], rcx\n"
"adc rbx, r12\n"
".Lmul1p_lo1:\n"
"mulx r10, r11, qword ptr [rsi+8]\n"
"adc r9, rax\n"
"mulx r12, rcx, qword ptr [rsi+16]\n"
"mov qword ptr [rdi+24], rbx\n"
".Lmul1p_lo0:\n"
"mulx rax, rbx, qword ptr [rsi+24]\n"
"lea rsi, [rsi+32]\n"
"dec rbp\n"
"jnz .Lmul1p_top\n"
".Lmul1p_end:\n"
"lea rdi, [rdi+32]\n"
"mov qword ptr [rdi], r9\n"
"adc r11, r8\n"
".Lmul1p_cj3:\n"
"mov qword ptr [rdi+8], r11\n"
"adc rcx, r10\n"
".Lmul1p_cj2:\n"
"mov qword ptr [rdi+16], rcx\n"
"adc rbx, r12\n"
".Lmul1p_cj1:\n"
"mov qword ptr [rdi+24], rbx\n"
"adc rax, 0\n"
"pop r12\n"
"pop rbp\n"
"pop rbx\n"
"pop rsi\n"
"pop rdi\n"
"ret\n"
".Lmul1p_zero:\n"
"xor eax, eax\n"
"ret\n"
".att_syntax prefix\n");
#endif

#endif

#if GJ_WIN64_GNU_ASM
__asm__(
".text\n"
".intel_syntax noprefix\n"
// u64 gjbin_submul1u(u64 *un, const u64 *v, size_t n, u64 q)
// Win64: rcx=un, rdx=v, r8=n, r9=q; un[0..n+1) -= q*v[0..n); �������ս�λ
".weak gjasm_submul1u\n""gjasm_submul1u:\n"
"push rbx\n""push rsi\n""push rdi\n"
"mov rdi, rcx\n""mov r10, rdx\n""mov rdx, r9\n""mov rcx, r8\n"
"mov rbx, rcx\n""and rbx, 7\n""shr rcx, 3\n"
"xor r9d, r9d\n""xor esi, esi\n"
"stc\n"
"jrcxz .Lsm1f_nzero\n"
"jmp .Lsm1f_loop8\n"
".Lsm1f_nzero:\n"
"jmp .Lsm1f_setrem\n"
".Lsm1f_loop8:\n"
"mulx r11, rax, qword ptr [r10+0]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+0]\n"
"not rax\n" "adcx r9, rax\n" "mov qword ptr [rdi+0], r9\n" "mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+8]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+8]\n"
"not rax\n" "adcx r9, rax\n" "mov qword ptr [rdi+8], r9\n" "mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+16]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+16]\n"
"not rax\n" "adcx r9, rax\n" "mov qword ptr [rdi+16], r9\n" "mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+24]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+24]\n"
"not rax\n" "adcx r9, rax\n" "mov qword ptr [rdi+24], r9\n" "mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+32]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+32]\n"
"not rax\n" "adcx r9, rax\n" "mov qword ptr [rdi+32], r9\n" "mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+40]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+40]\n"
"not rax\n" "adcx r9, rax\n" "mov qword ptr [rdi+40], r9\n" "mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+48]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+48]\n"
"not rax\n" "adcx r9, rax\n" "mov qword ptr [rdi+48], r9\n" "mov r9, r11\n"
"mulx r11, rax, qword ptr [r10+56]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi+56]\n"
"not rax\n" "adcx r9, rax\n" "mov qword ptr [rdi+56], r9\n" "mov r9, r11\n"
"lea r10, [r10+64]\n""lea rdi, [rdi+64]\n""lea rcx, [rcx-1]\n"
"jrcxz .Lsm1f_after8\n""jmp .Lsm1f_loop8\n"
".Lsm1f_after8:\n"
"mov rcx, rbx\n""jrcxz .Lsm1f_a8end\n""jmp .Lsm1f_rem\n"
".Lsm1f_a8end:\n""jmp .Lsm1f_end\n"
".Lsm1f_setrem:\n"
"mov rcx, rbx\n""jrcxz .Lsm1f_srend\n""jmp .Lsm1f_rem\n"
".Lsm1f_srend:\n""jmp .Lsm1f_end\n"
".Lsm1f_rem:\n"
"mulx r11, rax, qword ptr [r10]\n"
"adox rax, r9\n"
"mov r9, qword ptr [rdi]\n"
"not rax\n" "adcx r9, rax\n" "mov qword ptr [rdi], r9\n" "mov r9, r11\n"
"lea r10, [r10+8]\n""lea rdi, [rdi+8]\n""lea rcx, [rcx-1]\n"
"jrcxz .Lsm1f_end\n""jmp .Lsm1f_rem\n"
".Lsm1f_end:\n"
"adox r9, rsi\n"
"mov rbx, qword ptr [rdi]\n"
"not r9\n"
"adcx rbx, r9\n"
"mov qword ptr [rdi], rbx\n"
"setnc al\n""movzx eax, al\n"
"pop rdi\n""pop rsi\n""pop rbx\n""ret\n"
".att_syntax prefix\n");
#endif

#if GJ_WIN64_GNU_ASM
__asm__(
".text\n"
".intel_syntax noprefix\n"
// u64 gjbin_submul_ret(u64 *un, const u64 *v, size_t n, u64 q)
// un[0..n) -= q*v[0..n); ����Ӧ�ٴ� un[n] ��ȥ�Ľ�λ/�߻� (���� un[n])
".weak gjasm_submul_ret\n"
"gjasm_submul_ret:\n"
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
#endif
inline void mulRaw(const u64 *a, size_t na, const u64 *b, size_t nb, u64 *r) {
#if GJ_WIN64_GNU_ASM
    if (gjcpu::hasBmi2() && gjcpu::hasAdx()) {
        if (na == nb) {
            switch (nb) {
                case 5: gjbin_mul_basecase_sq5(r, a, na, b, nb); return;
                case 6: gjbin_mul_basecase_sq6(r, a, na, b, nb); return;
                case 7: gjbin_mul_basecase_sq7(r, a, na, b, nb); return;
                case 8: gjbin_mul_basecase_sq8(r, a, na, b, nb); return;
                case 9: gjbin_mul_basecase_sq9(r, a, na, b, nb); return;
                case 10: gjbin_mul_basecase_sq10(r, a, na, b, nb); return;
                case 11: gjbin_mul_basecase_sq11(r, a, na, b, nb); return;
                case 12: gjbin_mul_basecase_sq12(r, a, na, b, nb); return;
                case 13: gjbin_mul_basecase_sq13(r, a, na, b, nb); return;
                case 14: gjbin_mul_basecase_sq14(r, a, na, b, nb); return;
                case 25: gjbin_mul_basecase_sq25(r, a, na, b, nb); return;
                case 26: gjbin_mul_basecase_sq26(r, a, na, b, nb); return;
                case 27: gjbin_mul_basecase_sq27(r, a, na, b, nb); return;
                case 28: gjbin_mul_basecase_sq28(r, a, na, b, nb); return;
            }
        }
        if (nb >= 8 && nb < 48) {
            switch (nb >> 3) {
                case 1: gjbin_mul_basecase_g1(r, a, na, b, nb); return;
                case 2: gjbin_mul_basecase_g2(r, a, na, b, nb); return;
                case 3: gjbin_mul_basecase_g3(r, a, na, b, nb); return;
                case 4: gjbin_mul_basecase_g4(r, a, na, b, nb); return;
                case 5: gjbin_mul_basecase_g5(r, a, na, b, nb); return;
            }
        }
        gjasm_mul_basecase(r, a, na, b, nb);
        return;
    }
#endif
    std::memset(r, 0, (na + nb) * sizeof(u64));
    for (size_t i = 0; i < na; i++) {
        u64 ai = a[i];
        u64 carry = 0;
        size_t j = 0;
        for (; j < nb; j++) {
            u128 cur = (u128)ai * b[j] + r[i + j] + carry;
            r[i + j] = (u64)cur;
            carry = (u64)(cur >> 64);
        }
        size_t k = i + j;
        while (carry) {
            u128 cur = (u128)r[k] + carry;
            r[k] = (u64)cur;
            carry = (u64)(cur >> 64);
            k++;
        }
    }
}
inline void sqrRaw(const u64 *a, size_t n, u64 *r) {
#if GJ_WIN64_GNU_ASM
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
//  Karatsuba (�еȹ�ģ) + NTT ���������� (���ģ)
//  limb Ϊ 2^64 ����; NTT ʱ��� 32 λ���� 3 ģ������ CRT ��ת
// ------------------------------------------------------------
#ifndef GJBIN_TOOM_THRESH
#define GJBIN_TOOM_THRESH 384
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
// Build-time hard switch: when set to 1 no worker threads are created and all
// parallel dispatch helpers take their serial path. Unlike tuning PAR_MIN,
// this also covers unbalanced chunked multiplication and allocation shapes.
#ifndef GJBIN_DISABLE_PAR
#define GJBIN_DISABLE_PAR 0
#endif

#ifndef GJBIN_SQR_KARA_THRESH
#define GJBIN_SQR_KARA_THRESH 56
#endif
#ifndef GJBIN_NTT_THRESH
#define GJBIN_NTT_THRESH 1024
#endif   // NTT �����ż�: �ﵽ����ɴ���ģ�;����Ƿ��� NTT

namespace gjmul {

// dst[0..dn) += src[0..sn)   (sn <= dn)
inline void addInto(u64 *dst, size_t dn, const u64 *src, size_t sn) {
#if GJ_WIN64_GNU_ASM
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

// dst[0..dn) -= src[0..sn)   (�ٶ� dst >= src)
inline void subFrom(u64 *dst, size_t dn, const u64 *src, size_t sn) {
#if GJ_WIN64_GNU_ASM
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
    // t = ceil(n/2) >= h��out[0..t) = x[0..h) + x[h..h+t) (x ���㴦�� 0)
    if (h) std::memcpy(out, x, h * sizeof(u64));
    for (size_t i = h; i < t; i++) out[i] = 0;
#if GJ_WIN64_GNU_ASM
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

// ---- arena �� Karatsuba: �����м�����ȡ�Ե��÷������ sc �ݴ���, �ݹ����� new ----
// �ݴ�������: ÿһ��ռ�� 2h + 2t + (2m+2) + 2m (�� + m), �ݹ���� log2 => Լ 8*min(na,nb)+256 limb
inline void karaEqParImpl(const u64 *a, const u64 *b, size_t n, u64 *r, u64 *sc);
#if !GJ_WIN64_GNU_ASM
extern "C" void gjbin_kara_a26(const u64 *a, const u64 *b, u64 *r, u64 *sc) {
    (void)sc;
    std::memset(r, 0, 52 * sizeof(u64));
    for (size_t i = 0; i < 26; i++) {
        u64 carry = 0;
        for (size_t j = 0; j < 26; j++) {
            u128 cur = (u128)a[i] * b[j] + r[i + j] + carry;
            r[i + j] = (u64)cur; carry = (u64)(cur >> 64);
        }
        size_t k = i + 26;
        while (carry && k < 52) { u128 cur = (u128)r[k] + carry; r[k] = (u64)cur; carry = (u64)(cur >> 64); k++; }
    }
}
extern "C" void gjbin_kara_a52(const u64 *a, const u64 *b, u64 *r, u64 *sc) {
    (void)sc;
    std::memset(r, 0, 104 * sizeof(u64));
    for (size_t i = 0; i < 52; i++) {
        u64 carry = 0;
        for (size_t j = 0; j < 52; j++) {
            u128 cur = (u128)a[i] * b[j] + r[i + j] + carry;
            r[i + j] = (u64)cur; carry = (u64)(cur >> 64);
        }
        size_t k = i + 52;
        while (carry && k < 104) { u128 cur = (u128)r[k] + carry; r[k] = (u64)cur; carry = (u64)(cur >> 64); k++; }
    }
}
#endif
extern "C" void gjbin_kara_a26(const u64 *a, const u64 *b, u64 *r, u64 *sc);
extern "C" void gjbin_kara_a52(const u64 *a, const u64 *b, u64 *r, u64 *sc);
inline size_t mulKaraNeed(size_t na, size_t nb);
inline size_t sqrKaraNeed(size_t n);
inline void karaEqA(const u64 *a, const u64 *b, size_t n, u64 *r, u64 *sc) {
    if (gjcpu::hasBmi2() && gjcpu::hasAdx()) {
        if (n == 26) { gjbin_kara_a26(a, b, r, sc); return; }
        if (n == 52) { gjbin_kara_a52(a, b, r, sc); return; }
    }
    if (!GJBIN_DISABLE_PAR && n >= GJBIN_KPAR_MIN && n <= GJBIN_KPAR_MAX) { karaEqParImpl(a, b, n, r, sc); return; }
    if (n <= GJBIN_KARA_THRESH) { mulRaw(a, n, b, n, r); return; }
    size_t h = n >> 1, t = n - h;
    size_t m = t + 1;
    // ���ٵ������� p0/p2����λ��ֱ��д r[0..2h)����λ��ֱ��д r[2h..2n)
    u64 *p1 = sc;
    u64 *sa = p1 + 2 * m + 2;
    u64 *sb = sa + m;
    u64 *sub = sb + m;
    karaEqA(a, b, h, r, sub);
    karaEqA(a + h, b + h, t, r + 2 * h, sub);
    sumHalvesP(a, h, t, sa);
    sumHalvesP(b, h, t, sb);
    karaEqA(sa, sb, t, p1, sub);
    size_t p1len = 2 * t + 2;
    p1[2 * t] = 0; p1[2 * t + 1] = 0;
    u64 ca = sa[t], cb = sb[t];
    if (ca | cb) {
        if (ca) addInto(p1 + t, t + 2, sb, t);
        if (cb) addInto(p1 + t, t + 2, sa, t);
        if (ca & cb) { u64 one = 1; addInto(p1 + 2 * t, 2, &one, 1); }
    }
    subFrom(p1, p1len, r, 2 * h);
    gjbin_kara_finish(p1, p1len, r + 2 * h, 2 * t, r + h, 2 * n - h);
}


// ---- Toom-3 (0, 1, -1, 2, ��) �˷�/ƽ��, ���ȳ�������; �ݴ���ȫ�����Ե��÷� sc ----
inline void tvZero(u64 *p, size_t L) { std::memset(p, 0, L * sizeof(u64)); }
inline int tvCmpMag(const u64 *x, const u64 *y, size_t L) {
    for (size_t i = L; i-- > 0;) if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
    return 0;
}
inline void tvAddMag(u64 *o, const u64 *x, const u64 *y, size_t L) {
#if GJ_WIN64_GNU_ASM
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
#if GJ_WIN64_GNU_ASM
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
// ���� a �� point �� {0,1,-1,2,4} ����ֵ, д�� out(EL limbs), sign ��������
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
// ��ֵ: p[0..4] Ϊ W limb �ĳ˻�(�ɴ�����), ƴ�ӵ� r[0..rlen)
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
    std::atomic<int> next, finished;
};
struct SpinPool {
    std::atomic<bool> busy;
    struct alignas(64) FastLine {
        std::atomic<unsigned> gen;
        void (*fn)(int, void *);
        void *ctx;
        int mode;
    } fast;
    struct alignas(64) DoneSlot { std::atomic<unsigned> v; };
    DoneSlot done[4];
    ParJob slots[32];
    int slotGen;
    static const int MAXW = 4;
    int nw;
    GjCpuMask cpuPick[MAXW];
    int cpuCnt;
    static int pickCpus(GjCpuMask *out) {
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
                GjCpuMask mask = q->Processor.GroupMask[0].Mask;
                if (cur < 64 && !(mask & ((GjCpuMask)1 << cur))) {
                    for (int b = 0; b < 64; b++) if (mask & ((GjCpuMask)1 << b)) {
                        if (cnt < MAXW) out[cnt++] = ((GjCpuMask)1 << b);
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
    SpinPool() : busy(false), slotGen(0), nw(0), cpuCnt(0) {
        fast.gen.store(0); fast.fn = nullptr; fast.ctx = nullptr; fast.mode = 0;
        for (int i = 0; i < MAXW; i++) done[i].v.store(0);
        if (GJBIN_DISABLE_PAR) return;
        unsigned hc = gjHardwareThreads();
        nw = (hc <= 1) ? 0 : (int)(hc - 1);
        if (nw > MAXW) nw = MAXW;
        cpuCnt = pickCpus(cpuPick);
        for (int i = 0; i < nw; i++) {
            GjCpuMask cpu = (i < cpuCnt) ? cpuPick[i] : (GjCpuMask)-1;
            std::thread([this, cpu, i] { worker(cpu, i); }).detach();
        }
    }
    void worker(GjCpuMask cpu, int id) {
#if defined(_WIN32)
        if (cpu != (GjCpuMask)-1) gjPinCurrentThread(cpu);
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#else
        (void)cpu;
#endif
        unsigned seen = 0;
        for (;;) {
            unsigned g = fast.gen.load(std::memory_order_acquire);
            if (g == seen) {
                int pc = 0;
                do {
                    g = fast.gen.load(std::memory_order_acquire);
                    if ((++pc & 31) == 0) gjCpuPause();
                } while (g == seen);
            }
            seen = g;
            if (fast.mode == 1) {
                if (id < 2) {
                    fast.fn(id, fast.ctx);
                    done[id].v.store(seen, std::memory_order_release);
                }
                continue;
            }
            ParJob *j = &slots[seen & 31];
            for (;;) {
                int idx = j->next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= j->total) break;
                j->fn(idx, j->ctx);
                j->finished.fetch_add(1, std::memory_order_release);
            }
        }
    }
    void run(int total, void (*fn)(int, void *), void *ctx) {
        if (nw == 0 || total <= 1) {
            for (int i = 0; i < total; i++) fn(i, ctx);
            return;
        }
        if (busy.exchange(true, std::memory_order_acquire)) {
            for (int i = 0; i < total; i++) fn(i, ctx);
            return;
        }
        int ng = slotGen + 1;
        slotGen = ng;
        if (total == 3 && nw >= 2) {
            fast.fn = fn; fast.ctx = ctx; fast.mode = 1;
            fast.gen.store((unsigned)ng, std::memory_order_release);
            fn(2, ctx);
            int pc = 0;
            while (done[0].v.load(std::memory_order_acquire) != (unsigned)ng ||
                   done[1].v.load(std::memory_order_acquire) != (unsigned)ng) {
                if ((++pc & 31) == 0) gjCpuPause();
            }
        } else {
            ParJob &j = slots[ng & 31];
            j.fn = fn; j.ctx = ctx; j.total = total;
            j.next.store(0); j.finished.store(0);
            fast.mode = 0;
            fast.gen.store((unsigned)ng, std::memory_order_release);
            for (;;) {
                int idx = j.next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) break;
                fn(idx, ctx);
                j.finished.fetch_add(1, std::memory_order_release);
            }
            while (j.finished.load(std::memory_order_acquire) < total) gjCpuPause();
        }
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
    if (!GJBIN_DISABLE_PAR && n >= GJBIN_PAR_MIN && n <= GJBIN_PAR_MAX) {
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
    // �ȳ� n>=threshold, r[0..2n)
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
    if (!GJBIN_DISABLE_PAR && n >= GJBIN_PAR_MIN && n <= GJBIN_PAR_MAX) {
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
    if (na <= GJBIN_KARA_THRESH) { mulRaw(a, na, b, nb, r); return; }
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
    if (!GJBIN_DISABLE_PAR && n >= GJBIN_KPAR_MIN && n <= GJBIN_KPAR_MAX) { sqrKaraParImpl(a, n, r, sc); return; }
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

// ÿ���߳�һ�ݸ��õ��ݴ��� (ֻ������, �������ò��ٷ���)
inline GjVec &karaScratch() {
    static thread_local GjVec v;
    return v;
}

// a: na, b: nb -> r: na+nb (Karatsuba ��װ: �ݴ���ȡ���̸߳��û���)
inline size_t mulKaraNeed(size_t na, size_t nb) {
    if (na > nb) std::swap(na, nb);
    if (na <= GJBIN_KARA_THRESH) return 0;
    if (na == nb) {
        if (na >= GJBIN_TOOM_MUL_THRESH) {
            size_t t = (na + 2) / 3, EL = t + 2, W = 2 * EL + 4;
            if (!GJBIN_DISABLE_PAR && na >= GJBIN_PAR_MIN && na <= GJBIN_PAR_MAX) {
                size_t C = mulKaraNeed(EL, EL) + 16;
                return 13 * W + 12 * EL + 5 * C + 64;
            }
            return 13 * W + 4 * EL + mulKaraNeed(EL, EL) + 64;
        }
        size_t h = na >> 1, t = na - h, m = t + 1;
        if (!GJBIN_DISABLE_PAR && na >= GJBIN_KPAR_MIN && na <= GJBIN_KPAR_MAX) {
            size_t m2 = na - h + 1;
            return (2 * m2 + 2) + 2 * m2 + 3 * (mulKaraNeed(m2, m2) + 16) + 64;
        }
        size_t cm = 0;
        if (h > GJBIN_KARA_THRESH) { size_t c0 = mulKaraNeed(h, h); if (c0 > cm) cm = c0; }
        if (t > GJBIN_KARA_THRESH) { size_t c1 = mulKaraNeed(t, t); if (c1 > cm) cm = c1; }
        if (m > GJBIN_KARA_THRESH) { size_t c2 = mulKaraNeed(m, m); if (c2 > cm) cm = c2; }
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
    if (!GJBIN_DISABLE_PAR && n >= GJBIN_KPAR_MIN && n <= GJBIN_KPAR_MAX) {
        size_t h = n >> 1, t = n - h, m = t + 1;
        return (2 * m + 2) + m + 3 * (sqrKaraNeed(m) + 16) + 64;
    }
    if (n >= GJBIN_TOOM_THRESH) {
        size_t t = (n + 2) / 3, EL = t + 2, W = 2 * EL + 4;
        if (!GJBIN_DISABLE_PAR && n >= GJBIN_PAR_MIN && n <= GJBIN_PAR_MAX) {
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
inline void mulKara(const u64 *a, size_t na, const u64 *b, size_t nb, u64 *r);
struct MulChunksParCtx {
    const u64 *a; size_t na;
    const u64 *b; size_t nb;
    u64 *base; u64 *scratchBase;
    size_t off[64], c[64], outOff[64], scOff[64];
};
inline void mulChunksParTask(int i, void *vp) {
    MulChunksParCtx *c = (MulChunksParCtx *)vp;
    mulKara(c->a, c->na, c->b + c->off[i], c->c[i],
            c->base + c->outOff[i]);
}
inline void mulKaraChunksPar(const u64 *a, size_t na, const u64 *b, size_t nb, u64 *r) {
    // na < nb, 2..4 �� na ��С�ֿ飻ÿ���ö����ݴ��������������ٺϲ���
    size_t k = (nb + na - 1) / na;
    MulChunksParCtx ctx;
    ctx.a = a; ctx.na = na; ctx.b = b; ctx.nb = nb;
    size_t outTotal = 0, scTotal = 0;
    for (size_t i = 0; i < k; i++) {
        size_t off = i * na;
        size_t c = (nb - off < na) ? (nb - off) : na;
        ctx.off[i] = off; ctx.c[i] = c;
        ctx.outOff[i] = outTotal; outTotal += 2 * na;
        ctx.scOff[i] = scTotal; scTotal += mulKaraNeed(na, c) + 16;
    }
    (void)scTotal;
    // ����������壺�����ڲ����� mulKara��ʹ�ø��߳� TLS �ݴ�������
    // ���ܸ������߳� karaScratch()�������ط���ᶥ�� ctx.base��
    GjVec outv(outTotal, 0);
    ctx.base = outv.data();
    ctx.scratchBase = nullptr;
    spinPool().run((int)k, mulChunksParTask, &ctx);
    std::memset(r, 0, (na + nb) * sizeof(u64));
    for (size_t i = 0; i < k; i++) {
        addInto(r + ctx.off[i], na + nb - ctx.off[i], ctx.base + ctx.outOff[i], na + ctx.c[i]);
    }
}
inline void mulKara(const u64 *a, size_t na, const u64 *b, size_t nb, u64 *r) {
    if (na > nb) { std::swap(a, b); std::swap(na, nb); }
    if (na <= GJBIN_KARA_THRESH) { mulRaw(a, na, b, nb, r); return; }
    // ���ȳ����� 130x131��������ɵȳ���ֱ���߸���ĵȳ� Karatsuba ·����
    // ���ⲻ�ȳ��ֿ�����Ķ��� memset/addInto �����ݹ顣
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
    if (!GJBIN_DISABLE_PAR && na >= 256 && nb > na + (na >> 2)) {
        size_t k = (nb + na - 1) / na;
        if (k >= 2 && k <= 32) { mulKaraChunksPar(a, na, b, nb, r); return; }
    }
    size_t need = mulKaraNeed(na, nb);
    GjVec &sc = karaScratch();
    if (sc.size() < need) sc.resize(need, 0);
    mulKaraA(a, na, b, nb, r, sc.data());
}

// ƽ���� Karatsuba �� (arena, �ݴ���ͬ��)
inline void sqrKara(const u64 *a, size_t n, u64 *r) {
    if (n <= GJBIN_SQR_KARA_THRESH) { sqrRaw(a, n, r); return; }
    size_t need = sqrKaraNeed(n);
    GjVec &sc = karaScratch();
    if (sc.size() < need) sc.resize(need, 0);
    sqrKaraA(a, n, r, sc.data());
}

} // namespace gjmul

namespace gjntt {

// Primes chosen so (P-1) is divisible by 3*2^21:
//   P1 = 61 * 3 * 2^21 + 1, P2 = 73 * 3 * 2^21 + 1, P3 = 101 * 3 * 2^21 + 1.
// The factor 3 enables the mixed-radix 3*2^k transform used when padding to
// the next power of two would waste more than 25% of the work.
static const u32 NC_P1 = 383778817u, NC_P2 = 459276289u, NC_P3 = 635437057u;
static const u32 NC_G1 = 5u, NC_G2 = 11u, NC_G3 = 11u;
static const u64 NC_INV12 = 421003271ULL;           // P1^-1 mod P2
static const u64 NC_INV123 = 276301658ULL;          // (P1*P2)^-1 mod P3
static const u64 NC_P12 = 176260510868570113ULL;    // P1*P2

inline u32 modPow32(u64 a, u64 e, u32 p) {
    u64 r = 1; a %= p;
    while (e) { if (e & 1) r = r * a % p; a = a * a % p; e >>= 1; }
    return (u32)r;
}

// Montgomery 32-bit ���� (R = 2^32), ���� NTT ����ר�ó���
template<u32 P, u32 NP, u32 R2>
struct Mont32 {
    static inline u32 mul(u32 a, u32 b) {
        u64 t = (u64)a * b;
        u32 m = (u32)t * NP;
        u64 u = (t + (u64)m * P) >> 32;
        return (u32)(u >= (u64)P ? u - (u64)P : u);
    }
    static inline u32 toMont(u32 a) { return mul(a % P, R2); }
};

#if GJ_WIN64_GNU_ASM
__attribute__((target("avx2")))
static inline __m256i gj_ntt_mul4(__m256i a, __m256i b, __m256i Pv, __m256i NPv, __m256i Pm1v) {
    __m256i t = _mm256_mul_epu32(a, b);
    __m256i m = _mm256_mul_epu32(t, NPv);
    __m256i mp = _mm256_mul_epu32(m, Pv);
    __m256i u = _mm256_srli_epi64(_mm256_add_epi64(t, mp), 32);
    __m256i ge = _mm256_cmpgt_epi64(u, Pm1v);
    u = _mm256_sub_epi64(u, _mm256_and_si256(ge, Pv));
    return u;
}
__attribute__((target("avx2")))
static inline __m256i gj_ntt_mul8(__m256i a, __m256i b, __m256i Pv, __m256i NPv,
                                  __m256i Pm1v, __m256i mask32) {
    __m256i ae = _mm256_and_si256(a, mask32);
    __m256i ao = _mm256_srli_epi64(a, 32);
    __m256i be = _mm256_and_si256(b, mask32);
    __m256i bo = _mm256_srli_epi64(b, 32);
    __m256i ue = gj_ntt_mul4(ae, be, Pv, NPv, Pm1v);
    __m256i uo = gj_ntt_mul4(ao, bo, Pv, NPv, Pm1v);
    return _mm256_or_si256(ue, _mm256_slli_epi64(uo, 32));
}
__attribute__((target("avx2")))
static inline __m256i gj_ntt_add8(__m256i a, __m256i b, __m256i P32) {
    __m256i s = _mm256_add_epi32(a, b);
    __m256i s2 = _mm256_sub_epi32(s, P32);
    return _mm256_min_epu32(s, s2);
}
__attribute__((target("avx2")))
static inline __m256i gj_ntt_sub8(__m256i a, __m256i b, __m256i P32) {
    __m256i d = _mm256_sub_epi32(a, b);
    __m256i d2 = _mm256_add_epi32(d, P32);
    return _mm256_min_epu32(d, d2);
}

__attribute__((target("avx2"), noinline))
static size_t gj_ntt_avx2_fwd_block(u32 *lo, u32 *hi, const u32 *w, size_t half, u32 P, u32 NP) {
    const __m256i P64 = _mm256_set1_epi64x((long long)P);
    const __m256i NP64 = _mm256_set1_epi64x((long long)NP);
    const __m256i Pm164 = _mm256_set1_epi64x((long long)(P - 1));
    const __m256i P32 = _mm256_set1_epi32((int)P);
    const __m256i mask32 = _mm256_set1_epi64x(0xffffffffLL);
    size_t j = 0;
    for (; j + 8 <= half; j += 8) {
        __m256i u = _mm256_loadu_si256((const __m256i *)(lo + j));
        __m256i v = _mm256_loadu_si256((const __m256i *)(hi + j));
        __m256i s = gj_ntt_add8(u, v, P32);
        __m256i d = gj_ntt_sub8(u, v, P32);
        __m256i wv = _mm256_loadu_si256((const __m256i *)(w + j));
        __m256i y = gj_ntt_mul8(d, wv, P64, NP64, Pm164, mask32);
        _mm256_storeu_si256((__m256i *)(lo + j), s);
        _mm256_storeu_si256((__m256i *)(hi + j), y);
    }
    return j;
}

__attribute__((target("avx2"), noinline))
static size_t gj_ntt_avx2_inv_block(u32 *lo, u32 *hi, const u32 *w, size_t half, u32 P, u32 NP) {
    const __m256i P64 = _mm256_set1_epi64x((long long)P);
    const __m256i NP64 = _mm256_set1_epi64x((long long)NP);
    const __m256i Pm164 = _mm256_set1_epi64x((long long)(P - 1));
    const __m256i P32 = _mm256_set1_epi32((int)P);
    const __m256i mask32 = _mm256_set1_epi64x(0xffffffffLL);
    size_t j = 0;
    for (; j + 8 <= half; j += 8) {
        __m256i u = _mm256_loadu_si256((const __m256i *)(lo + j));
        __m256i h = _mm256_loadu_si256((const __m256i *)(hi + j));
        __m256i wv = _mm256_loadu_si256((const __m256i *)(w + j));
        __m256i v = gj_ntt_mul8(h, wv, P64, NP64, Pm164, mask32);
        __m256i s = gj_ntt_add8(u, v, P32);
        __m256i d = gj_ntt_sub8(u, v, P32);
        _mm256_storeu_si256((__m256i *)(lo + j), s);
        _mm256_storeu_si256((__m256i *)(hi + j), d);
    }
    return j;
}

__attribute__((target("avx2"), noinline))
static size_t gj_ntt_avx2_scale_block(u32 *a, size_t n, u32 ninv, u32 P, u32 NP) {
    const __m256i P64 = _mm256_set1_epi64x((long long)P);
    const __m256i NP64 = _mm256_set1_epi64x((long long)NP);
    const __m256i Pm164 = _mm256_set1_epi64x((long long)(P - 1));
    const __m256i NI = _mm256_set1_epi32((int)ninv);
    const __m256i mask32 = _mm256_set1_epi64x(0xffffffffLL);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i y = gj_ntt_mul8(x, NI, P64, NP64, Pm164, mask32);
        _mm256_storeu_si256((__m256i *)(a + i), y);
    }
    return i;
}

__attribute__((target("avx2"), noinline))
static size_t gj_ntt_avx2_pointwise_block(u32 *fa, const u32 *fb, size_t n, u32 P, u32 NP, bool square) {
    const __m256i P64 = _mm256_set1_epi64x((long long)P);
    const __m256i NP64 = _mm256_set1_epi64x((long long)NP);
    const __m256i Pm164 = _mm256_set1_epi64x((long long)(P - 1));
    const __m256i mask32 = _mm256_set1_epi64x(0xffffffffLL);
    size_t i = 0;
    if (square) {
        for (; i + 8 <= n; i += 8) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(fa + i));
            __m256i y = gj_ntt_mul8(x, x, P64, NP64, Pm164, mask32);
            _mm256_storeu_si256((__m256i *)(fa + i), y);
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(fa + i));
            __m256i y = _mm256_loadu_si256((const __m256i *)(fb + i));
            __m256i z = gj_ntt_mul8(x, y, P64, NP64, Pm164, mask32);
            _mm256_storeu_si256((__m256i *)(fa + i), z);
        }
    }
    return i;
}
#endif

// �ֲ߳̾���ת���ӱ�����: fwd/inv ���� Montgomery ��ʽ (w^j * R mod P)
template<u32 P, u32 NP, u32 R2>
struct NttTwMont {
    std::vector<u32> fwd, inv;
    size_t n;
    u32 root;
    NttTwMont() : n(0), root(0) {}
};

template<u32 P, u32 NP, u32 R2>
inline void ntt(std::vector<u32> &a, bool inv, u32 root, u32 invLenOverride = 0) {
    size_t n = a.size();
    static thread_local std::vector<NttTwMont<P, NP, R2> > twCache;
    NttTwMont<P, NP, R2> *twp = nullptr;
    for (size_t ci = 0; ci < twCache.size(); ci++) {
        if (twCache[ci].n == n && twCache[ci].root == root) { twp = &twCache[ci]; break; }
    }
    if (!twp) {
        if (twCache.size() >= 8) twCache.erase(twCache.begin());
        twCache.push_back(NttTwMont<P, NP, R2>());
        twp = &twCache.back();
        NttTwMont<P, NP, R2> &tw = *twp;

        tw.n = n; tw.root = root;
        tw.fwd.assign(n, 0); tw.inv.assign(n, 0);
        u32 r0 = root, r1 = modPow32(root, P - 2, P);
        const u32 R = (u32)((1ULL << 32) % P);   // Montgomery(1)
        for (size_t len = 2; len <= n; len <<= 1) {
            u32 wl0 = modPow32(r0, (P - 1) / len, P);
            u32 wl1 = modPow32(r1, (P - 1) / len, P);
            u32 wl0m = (u32)((u64)wl0 * R % P);
            u32 wl1m = (u32)((u64)wl1 * R % P);
            size_t half = len >> 1;
            tw.fwd[half] = R; tw.inv[half] = R;
            for (size_t j = 1; j < half; j++) {
                tw.fwd[half + j] = Mont32<P, NP, R2>::mul(tw.fwd[half + j - 1], wl0m);
                tw.inv[half + j] = Mont32<P, NP, R2>::mul(tw.inv[half + j - 1], wl1m);
            }
        }
    
    }
    NttTwMont<P, NP, R2> &tw = *twp;

    if (!inv) {
        // DIF ������Ȼ������ -> λ�������
        for (size_t len = n; len >= 2; len >>= 1) {
            size_t half = len >> 1;
            const u32 *w = tw.fwd.data() + half;
            for (size_t i = 0; i < n; i += len) {
                u32 *lo = a.data() + i, *hi = lo + half;
                size_t j = 0;
#if GJ_WIN64_GNU_ASM
                if (gjcpu::hasAvx2()) j = gj_ntt_avx2_fwd_block(lo, hi, w, half, P, NP);
#endif
                for (; j < half; j++) {
                    u32 u = lo[j], v = hi[j];
                    u32 s = u + v; if (s >= P) s -= P;
                    u32 d = (u >= v) ? (u - v) : (u - v + P);
                    lo[j] = s;
                    hi[j] = Mont32<P, NP, R2>::mul(d, w[j]);
                }
            }
        }
    } else {
        // DIT ����λ�������� -> ��Ȼ�����
        for (size_t len = 2; len <= n; len <<= 1) {
            size_t half = len >> 1;
            const u32 *w = tw.inv.data() + half;
            for (size_t i = 0; i < n; i += len) {
                u32 *lo = a.data() + i, *hi = lo + half;
                size_t j = 0;
#if GJ_WIN64_GNU_ASM
                if (gjcpu::hasAvx2()) j = gj_ntt_avx2_inv_block(lo, hi, w, half, P, NP);
#endif
                for (; j < half; j++) {
                    u32 u = lo[j];
                    u32 v = Mont32<P, NP, R2>::mul(hi[j], w[j]);
                    u32 s = u + v; if (s >= P) s -= P;
                    u32 d = (u >= v) ? (u - v) : (u - v + P);
                    lo[j] = s; hi[j] = d;
                }
            }
        }
        u32 ninv = invLenOverride ? invLenOverride : modPow32((u64)n, P - 2, P);   // ��ͨ��ʽ n^-1, ���� Montgomery ���ת��
        size_t i = 0;
#if GJ_WIN64_GNU_ASM
        if (gjcpu::hasAvx2()) i = gj_ntt_avx2_scale_block(a.data(), n, ninv, P, NP);
#endif
        for (; i < n; i++) a[i] = Mont32<P, NP, R2>::mul(a[i], ninv);
    }
}

template<u32 P, u32 G, u32 NP, u32 R2>
inline void conv(const std::vector<u32> &A, const std::vector<u32> &B, bool square,
                 size_t n, std::vector<u32> &out) {
    static thread_local std::vector<u32> fa, fb;
    fa.assign(n, 0);
    for (size_t i = 0; i < A.size(); i++) fa[i] = Mont32<P, NP, R2>::toMont(A[i]);
    ntt<P, NP, R2>(fa, false, G);
    if (square) {
        size_t i = 0;
#if GJ_WIN64_GNU_ASM
        if (gjcpu::hasAvx2()) i = gj_ntt_avx2_pointwise_block(fa.data(), fa.data(), n, P, NP, true);
#endif
        for (; i < n; i++) fa[i] = Mont32<P, NP, R2>::mul(fa[i], fa[i]);
    } else {
        fb.assign(n, 0);
        for (size_t i = 0; i < B.size(); i++) fb[i] = Mont32<P, NP, R2>::toMont(B[i]);
        ntt<P, NP, R2>(fb, false, G);
        size_t i = 0;
#if GJ_WIN64_GNU_ASM
        if (gjcpu::hasAvx2()) i = gj_ntt_avx2_pointwise_block(fa.data(), fb.data(), n, P, NP, false);
#endif
        for (; i < n; i++) fa[i] = Mont32<P, NP, R2>::mul(fa[i], fb[i]);
    }
    ntt<P, NP, R2>(fa, true, G);
    out.swap(fa);
}

template<u32 P>
inline u32 nttAddMod(u32 a, u32 b) { u32 s = a + b; if (s >= P) s -= P; return s; }
template<u32 P>
inline u32 nttSubMod(u32 a, u32 b) { return a >= b ? (a - b) : (a + P - b); }
template<u32 P>
inline u32 nttDiv2Mod(u32 a) { return (a & 1u) ? ((a + P) >> 1) : (a >> 1); }

template<u32 P, u32 NP, u32 R2, u32 G>
struct NttMixTw {
    size_t m, n;
    std::vector<u32> w1, w2, wi1, wi2;   // W_N^{k,2k,-k,-2k} in Montgomery form, bit-reversed positions
    u32 hM, threeInvDiffM;               // radix-3 constants: (rho-rho^2)/2 and 3/(rho-rho^2)
};

template<u32 P, u32 NP, u32 R2, u32 G>
inline NttMixTw<P, NP, R2, G> &getNttMixTw(size_t m) {
    static thread_local std::vector<NttMixTw<P, NP, R2, G> > cache;
    for (size_t i = 0; i < cache.size(); i++)
        if (cache[i].m == m) return cache[i];
    if (cache.size() >= 8) cache.erase(cache.begin());
    cache.push_back(NttMixTw<P, NP, R2, G>());
    NttMixTw<P, NP, R2, G> &tw = cache.back();
    tw.m = m; tw.n = 3 * m;
    tw.w1.assign(m, 0); tw.w2.assign(m, 0);
    tw.wi1.assign(m, 0); tw.wi2.assign(m, 0);
    u32 wn = modPow32(G, (P - 1) / (3 * m), P);
    u32 wni = modPow32(wn, P - 2, P);
    u32 wm = Mont32<P, NP, R2>::toMont(wn);
    u32 wmi = Mont32<P, NP, R2>::toMont(wni);
    u32 one = Mont32<P, NP, R2>::toMont(1);
    tw.w1[0] = one; tw.wi1[0] = one;
    for (size_t k = 1; k < m; k++) {
        tw.w1[k] = Mont32<P, NP, R2>::mul(tw.w1[k - 1], wm);
        tw.wi1[k] = Mont32<P, NP, R2>::mul(tw.wi1[k - 1], wmi);
    }
    for (size_t k = 0; k < m; k++) {
        tw.w2[k] = Mont32<P, NP, R2>::mul(tw.w1[k], tw.w1[k]);
        tw.wi2[k] = Mont32<P, NP, R2>::mul(tw.wi1[k], tw.wi1[k]);
    }
    for (size_t i = 1, j = 0; i < m; i++) {
        size_t bit = m >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(tw.w1[i], tw.w1[j]); std::swap(tw.w2[i], tw.w2[j]);
            std::swap(tw.wi1[i], tw.wi1[j]); std::swap(tw.wi2[i], tw.wi2[j]);
        }
    }
    u32 rho = modPow32(G, (P - 1) / 3, P);
    u32 rho2 = (u32)((u64)rho * rho % P);
    u32 diff = (rho >= rho2) ? (rho - rho2) : (rho + P - rho2);
    u32 invDiff = modPow32(diff, P - 2, P);
    u32 inv2 = (P + 1) >> 1;
    u32 h = (u32)((u64)diff * inv2 % P);
    u32 threeInvDiff = (u32)((u64)3 * invDiff % P);
    tw.hM = Mont32<P, NP, R2>::toMont(h);
    tw.threeInvDiffM = Mont32<P, NP, R2>::toMont(threeInvDiff);
    return tw;
}

#if GJ_WIN64_GNU_ASM
__attribute__((target("avx2")))
static inline __m256i gj_ntt_div2_8(__m256i a, __m256i P32, __m256i one32, __m256i halfConst) {
    __m256i odd = _mm256_cmpeq_epi32(_mm256_and_si256(a, one32), one32);
    __m256i inc = _mm256_and_si256(odd, halfConst);
    return _mm256_add_epi32(_mm256_srli_epi32(a, 1), inc);
}

__attribute__((target("avx2"), noinline))
static size_t gj_ntt_avx2_mix_fwd_block(u32 *a0, u32 *a1, u32 *a2,
                                         const u32 *w1, const u32 *w2,
                                         size_t m, u32 P, u32 NP, u32 hM) {
    const __m256i P64 = _mm256_set1_epi64x((long long)P);
    const __m256i NP64 = _mm256_set1_epi64x((long long)NP);
    const __m256i Pm164 = _mm256_set1_epi64x((long long)(P - 1));
    const __m256i P32 = _mm256_set1_epi32((int)P);
    const __m256i mask32 = _mm256_set1_epi64x(0xffffffffLL);
    const __m256i one32 = _mm256_set1_epi32(1);
    const __m256i halfConst = _mm256_set1_epi32((int)((P + 1) >> 1));
    const __m256i hV = _mm256_set1_epi32((int)hM);
    size_t j = 0;
    for (; j + 8 <= m; j += 8) {
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(a0 + j));
        __m256i x1 = _mm256_loadu_si256((const __m256i *)(a1 + j));
        __m256i x2 = _mm256_loadu_si256((const __m256i *)(a2 + j));
        __m256i wv1 = _mm256_loadu_si256((const __m256i *)(w1 + j));
        __m256i wv2 = _mm256_loadu_si256((const __m256i *)(w2 + j));
        __m256i z1 = gj_ntt_mul8(x1, wv1, P64, NP64, Pm164, mask32);
        __m256i z2 = gj_ntt_mul8(x2, wv2, P64, NP64, Pm164, mask32);
        __m256i s = gj_ntt_add8(z1, z2, P32);
        __m256i d = gj_ntt_sub8(z1, z2, P32);
        __m256i b = gj_ntt_mul8(d, hV, P64, NP64, Pm164, mask32);
        __m256i hs = gj_ntt_div2_8(s, P32, one32, halfConst);
        __m256i base = gj_ntt_sub8(x0, hs, P32);
        _mm256_storeu_si256((__m256i *)(a0 + j), gj_ntt_add8(x0, s, P32));
        _mm256_storeu_si256((__m256i *)(a1 + j), gj_ntt_add8(base, b, P32));
        _mm256_storeu_si256((__m256i *)(a2 + j), gj_ntt_sub8(base, b, P32));
    }
    return j;
}

__attribute__((target("avx2"), noinline))
static size_t gj_ntt_avx2_mix_inv_block(u32 *a0, u32 *a1, u32 *a2,
                                         const u32 *wi1, const u32 *wi2,
                                         size_t m, u32 P, u32 NP, u32 threeInvDiffM) {
    const __m256i P64 = _mm256_set1_epi64x((long long)P);
    const __m256i NP64 = _mm256_set1_epi64x((long long)NP);
    const __m256i Pm164 = _mm256_set1_epi64x((long long)(P - 1));
    const __m256i P32 = _mm256_set1_epi32((int)P);
    const __m256i mask32 = _mm256_set1_epi64x(0xffffffffLL);
    const __m256i one32 = _mm256_set1_epi32(1);
    const __m256i halfConst = _mm256_set1_epi32((int)((P + 1) >> 1));
    const __m256i cV = _mm256_set1_epi32((int)threeInvDiffM);
    size_t j = 0;
    for (; j + 8 <= m; j += 8) {
        __m256i y0 = _mm256_loadu_si256((const __m256i *)(a0 + j));
        __m256i y1 = _mm256_loadu_si256((const __m256i *)(a1 + j));
        __m256i y2 = _mm256_loadu_si256((const __m256i *)(a2 + j));
        __m256i x0_3 = gj_ntt_add8(y0, gj_ntt_add8(y1, y2, P32), P32);
        __m256i twoY0 = gj_ntt_add8(y0, y0, P32);
        __m256i sumz3 = gj_ntt_sub8(gj_ntt_sub8(twoY0, y1, P32), y2, P32);
        __m256i diffz3 = gj_ntt_mul8(gj_ntt_sub8(y1, y2, P32), cV, P64, NP64, Pm164, mask32);
        __m256i z1_3 = gj_ntt_div2_8(gj_ntt_add8(sumz3, diffz3, P32), P32, one32, halfConst);
        __m256i z2_3 = gj_ntt_div2_8(gj_ntt_sub8(sumz3, diffz3, P32), P32, one32, halfConst);
        __m256i wi1v = _mm256_loadu_si256((const __m256i *)(wi1 + j));
        __m256i wi2v = _mm256_loadu_si256((const __m256i *)(wi2 + j));
        _mm256_storeu_si256((__m256i *)(a0 + j), x0_3);
        _mm256_storeu_si256((__m256i *)(a1 + j), gj_ntt_mul8(z1_3, wi1v, P64, NP64, Pm164, mask32));
        _mm256_storeu_si256((__m256i *)(a2 + j), gj_ntt_mul8(z2_3, wi2v, P64, NP64, Pm164, mask32));
    }
    return j;
}
#endif

template<u32 P, u32 NP, u32 R2, u32 G>
inline void nttMixFwd(std::vector<u32> &a0, std::vector<u32> &a1, std::vector<u32> &a2,
                      const NttMixTw<P, NP, R2, G> &tw) {
    size_t i = 0;
#if GJ_WIN64_GNU_ASM
    if (gjcpu::hasAvx2())
        i = gj_ntt_avx2_mix_fwd_block(a0.data(), a1.data(), a2.data(),
                                      tw.w1.data(), tw.w2.data(), tw.m, P, NP, tw.hM);
#endif
    for (; i < tw.m; i++) {
        u32 x0 = a0[i];
        u32 z1 = Mont32<P, NP, R2>::mul(a1[i], tw.w1[i]);
        u32 z2 = Mont32<P, NP, R2>::mul(a2[i], tw.w2[i]);
        u32 s = nttAddMod<P>(z1, z2);
        u32 d = nttSubMod<P>(z1, z2);
        u32 b = Mont32<P, NP, R2>::mul(d, tw.hM);
        u32 base = nttSubMod<P>(x0, nttDiv2Mod<P>(s));
        a0[i] = nttAddMod<P>(x0, s);
        a1[i] = nttAddMod<P>(base, b);
        a2[i] = nttSubMod<P>(base, b);
    }
}

template<u32 P, u32 NP, u32 R2, u32 G>
inline void nttMixInv(std::vector<u32> &y0v, std::vector<u32> &y1v, std::vector<u32> &y2v,
                      const NttMixTw<P, NP, R2, G> &tw) {
    size_t i = 0;
#if GJ_WIN64_GNU_ASM
    if (gjcpu::hasAvx2())
        i = gj_ntt_avx2_mix_inv_block(y0v.data(), y1v.data(), y2v.data(),
                                      tw.wi1.data(), tw.wi2.data(), tw.m, P, NP, tw.threeInvDiffM);
#endif
    for (; i < tw.m; i++) {
        u32 y0 = y0v[i], y1 = y1v[i], y2 = y2v[i];
        u32 x0_3 = nttAddMod<P>(y0, nttAddMod<P>(y1, y2));
        u32 twoY0 = nttAddMod<P>(y0, y0);
        u32 sumz3 = nttSubMod<P>(nttSubMod<P>(twoY0, y1), y2);
        u32 diffz3 = Mont32<P, NP, R2>::mul(nttSubMod<P>(y1, y2), tw.threeInvDiffM);
        u32 z1_3 = nttDiv2Mod<P>(nttAddMod<P>(sumz3, diffz3));
        u32 z2_3 = nttDiv2Mod<P>(nttSubMod<P>(sumz3, diffz3));
        u32 x1_3 = Mont32<P, NP, R2>::mul(z1_3, tw.wi1[i]);
        u32 x2_3 = Mont32<P, NP, R2>::mul(z2_3, tw.wi2[i]);
        y0v[i] = x0_3; y1v[i] = x1_3; y2v[i] = x2_3;
    }
}

// Cyclic convolution of length N = 3*m (m power of two) by decimating the
// inputs into three length-m NTTs plus one radix-3 combine pass.
template<u32 P, u32 G, u32 NP, u32 R2>
inline void convMixed3(const std::vector<u32> &A, const std::vector<u32> &B, bool square,
                       size_t m, std::vector<u32> &out) {
    static thread_local std::vector<u32> a0, a1, a2, b0, b1, b2;
    a0.assign(m, 0); a1.assign(m, 0); a2.assign(m, 0);
    size_t n = 3 * m;
    size_t lima = A.size() < n ? A.size() : n;
    for (size_t i = 0; i < lima; i++) {
        u32 v = Mont32<P, NP, R2>::toMont(A[i]);
        size_t j = i / 3, r = i % 3;
        if (r == 0) a0[j] = v; else if (r == 1) a1[j] = v; else a2[j] = v;
    }
    ntt<P, NP, R2>(a0, false, G);
    ntt<P, NP, R2>(a1, false, G);
    ntt<P, NP, R2>(a2, false, G);
    NttMixTw<P, NP, R2, G> &tw = getNttMixTw<P, NP, R2, G>(m);
    nttMixFwd<P, NP, R2, G>(a0, a1, a2, tw);
    if (!square) {
        b0.assign(m, 0); b1.assign(m, 0); b2.assign(m, 0);
        size_t limb = B.size() < n ? B.size() : n;
        for (size_t i = 0; i < limb; i++) {
            u32 v = Mont32<P, NP, R2>::toMont(B[i]);
            size_t j = i / 3, r = i % 3;
            if (r == 0) b0[j] = v; else if (r == 1) b1[j] = v; else b2[j] = v;
        }
        ntt<P, NP, R2>(b0, false, G);
        ntt<P, NP, R2>(b1, false, G);
        ntt<P, NP, R2>(b2, false, G);
        nttMixFwd<P, NP, R2, G>(b0, b1, b2, tw);
        for (size_t i = 0; i < m; i++) {
            a0[i] = Mont32<P, NP, R2>::mul(a0[i], b0[i]);
            a1[i] = Mont32<P, NP, R2>::mul(a1[i], b1[i]);
            a2[i] = Mont32<P, NP, R2>::mul(a2[i], b2[i]);
        }
    } else {
        for (size_t i = 0; i < m; i++) {
            a0[i] = Mont32<P, NP, R2>::mul(a0[i], a0[i]);
            a1[i] = Mont32<P, NP, R2>::mul(a1[i], a1[i]);
            a2[i] = Mont32<P, NP, R2>::mul(a2[i], a2[i]);
        }
    }
    nttMixInv<P, NP, R2, G>(a0, a1, a2, tw);
    u32 invN = modPow32((u64)3 * m, P - 2, P);   // inverse of 3*m: absorbs the /3 from radix-3 inverse as well
    ntt<P, NP, R2>(a0, true, G, invN);
    ntt<P, NP, R2>(a1, true, G, invN);
    ntt<P, NP, R2>(a2, true, G, invN);
    out.resize(n);
    for (size_t j = 0; j < m; j++) {
        out[3 * j] = a0[j];
        out[3 * j + 1] = a1[j];
        out[3 * j + 2] = a2[j];
    }
}

struct NttConvCtx {
    const std::vector<u32> *A; const std::vector<u32> *B;
    bool square; size_t n;
    bool mixed; size_t m;
    std::vector<u32> *C[3];
};
inline void nttConvTask(int i, void *vp) {
    NttConvCtx *c = (NttConvCtx *)vp;
    if (c->mixed) {
        if (i == 0) convMixed3<NC_P1, NC_G1, 383778815u, 124373845u>(*c->A, *c->B, c->square, c->m, *c->C[0]);
        else if (i == 1) convMixed3<NC_P2, NC_G2, 459276287u, 60664279u>(*c->A, *c->B, c->square, c->m, *c->C[1]);
        else convMixed3<NC_P3, NC_G3, 635437055u, 380449720u>(*c->A, *c->B, c->square, c->m, *c->C[2]);
        return;
    }
    if (i == 0) conv<NC_P1, NC_G1, 383778815u, 124373845u>(*c->A, *c->B, c->square, c->n, *c->C[0]);
    else if (i == 1) conv<NC_P2, NC_G2, 459276287u, 60664279u>(*c->A, *c->B, c->square, c->n, *c->C[1]);
    else conv<NC_P3, NC_G3, 635437055u, 380449720u>(*c->A, *c->B, c->square, c->n, *c->C[2]);
}

struct NttCrtCtx {
    const std::vector<u32> *C[3];
    u128 *X;
    size_t lo, hi;
};
inline void nttCrtTask(int i, void *vp) {
    NttCrtCtx *c = (NttCrtCtx *)vp;
    const u32 *c1 = c->C[0]->data(), *c2 = c->C[1]->data(), *c3 = c->C[2]->data();
    for (size_t k = c->lo; k < c->hi; k++) {
        u64 a1 = c1[k], a2 = c2[k], a3 = c3[k];
        u64 d2 = (a2 + NC_P2 - a1) % NC_P2;
        u64 t2 = d2 * NC_INV12 % NC_P2;
        u64 x12 = a1 + NC_P1 * t2;
        u64 x3 = x12 % NC_P3;
        u64 d3 = (a3 + NC_P3 - x3) % NC_P3;
        u64 t3 = d3 * NC_INV123 % NC_P3;
        c->X[k] = (u128)x12 + (u128)NC_P12 * t3;
    }
}

inline void nttCrt3Task(int i, void *vp) {
    NttCrtCtx *s = (NttCrtCtx *)vp;
    nttCrtTask(i, &s[i]);
}

inline void nttMulRaw(const u64 *a, size_t na, const u64 *b, size_t nb, u64 *r, bool square) {
    size_t wa = 2 * na;
    size_t wb = square ? wa : 2 * nb;
    size_t need = wa + wb - 1;
    size_t n = 1; while (n < need) n <<= 1;
    size_t m = 1;
    size_t mneed = (need + 2) / 3;
    while (m < mneed) m <<= 1;
    bool mixed = (3 * m < n);   // avoid >25% padding waste with a 3*2^k transform
    static thread_local std::vector<u32> A, B, C1, C2, C3;
    static thread_local std::vector<u128> X;
    A.resize(wa);
    for (size_t i = 0; i < na; i++) { A[2 * i] = (u32)(a[i] & 0xffffffffULL); A[2 * i + 1] = (u32)(a[i] >> 32); }
    if (!square) {
        B.resize(wb);
        for (size_t i = 0; i < nb; i++) { B[2 * i] = (u32)(b[i] & 0xffffffffULL); B[2 * i + 1] = (u32)(b[i] >> 32); }
    }
    NttConvCtx ctx;
    ctx.A = &A; ctx.B = &B; ctx.square = square; ctx.n = n;
    ctx.mixed = mixed; ctx.m = m;
    ctx.C[0] = &C1; ctx.C[1] = &C2; ctx.C[2] = &C3;
    bool usePar = !GJBIN_DISABLE_PAR && (na + nb >= (size_t)GJBIN_PAR_MIN);
    if (usePar) gjmul::spinPool().run(3, nttConvTask, &ctx);
    else { nttConvTask(0, &ctx); nttConvTask(1, &ctx); nttConvTask(2, &ctx); }
    X.resize(need);
    size_t third = (need + 2) / 3;
    size_t b1 = third < need ? third : need, b2 = 2 * third < need ? 2 * third : need;
    NttCrtCtx c0, c1, c2;
    c0.C[0] = &C1; c0.C[1] = &C2; c0.C[2] = &C3; c0.X = X.data(); c0.lo = 0;  c0.hi = b1;
    c1 = c0; c1.lo = b1; c1.hi = b2;
    c2 = c0; c2.lo = b2; c2.hi = need;
    if (usePar) {
        static thread_local NttCrtCtx segs[3];
        segs[0] = c0; segs[1] = c1; segs[2] = c2;
        gjmul::spinPool().run(3, nttCrt3Task, segs);
    } else {
        nttCrtTask(0, &c0); nttCrtTask(1, &c1); nttCrtTask(2, &c2);
    }
    size_t outn = na + nb;
    u128 carry = 0;
    size_t widx = 0;
    u64 lo = 0;
    for (size_t i = 0; i < need; i++) {
        u128 cur = X[i] + carry;
        u32 word = (u32)(cur & 0xffffffffULL);
        carry = cur >> 32;
        if ((widx & 1) == 0) lo = word;
        else if ((widx >> 1) < outn) r[widx >> 1] = lo | ((u64)word << 32);
        widx++;
    }
    while (carry && widx < 2 * outn) {
        u32 word = (u32)(carry & 0xffffffffULL);
        carry >>= 32;
        if ((widx & 1) == 0) lo = word;
        else r[widx >> 1] = lo | ((u64)word << 32);
        widx++;
    }
    if ((widx & 1) && ((widx - 1) >> 1) < outn) r[(widx - 1) >> 1] = lo;
}

// �������ģ��(�궨�ڱ��� i5-12600KF, AVX2 Montgomery + ���������� NTT):
//   ���α任 T(n) ~ 7.4e-4 * n * log2(n) us
//   �����������˷� NTT ~ 3.9*T + 0.004*need��ƽ�� ~ 2.2*T + 0.004*need
//   Toom/Karatsuba     ~ 1.05e-3 * hi * lo^0.585 us (ƽ���ٳ� 0.9)
inline bool nttWins(size_t na, size_t nb, bool square) {
    size_t lo = na < nb ? na : nb, hi = na < nb ? nb : na;
    if (hi > 2 * lo) return false;
    size_t need = 2 * (na + nb) - 1;
    if (need > ((size_t)1 << 21)) return false;
    size_t n = 1; unsigned lg = 0;
    while (n < need) { n <<= 1; lg++; }
    // 2026-12-21 threshold calibration on i5-12600KF (MinGW GCC 16.2.0, default MT):
    // measured NTT at n=2048/4096/6144/8192 limbs was ~2.6x the old estimate and
    // slower than Karatsuba until the crossover near 8192 limbs. Scale T(n) so the
    // NTT path is only chosen where it beats the production Karatsuba path.
    double tt = 7.4e-4 * (double)n * (double)lg;
    double nc = (square ? 2.2 : 3.9) * tt + 0.004 * (double)need;
    double kc = 1.05e-3 * (double)hi * std::pow((double)lo, 0.585) * (square ? 0.9 : 1.0);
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

// �Զ��������أ�����"����ʱ�� Enable"���豸����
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

// �� GPU ��һ�γ˷���direct=true ʱ�����ܿ��أ�Gpu::Mul ��ʽ�����ã���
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
        if (++st.fails >= 3) st.usable = 0;      // ����ʧ�� 3 �ξ�Ϩ��ȫ������ CPU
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
    if (same && lo < GJBIN_KARA_THRESH) {
        r.d.resize(na + nb);
        sqrRaw(a.d.data(), na, r.d.data());
    } else if (same && lo >= GJBIN_NTT_THRESH && gjntt::nttWins(na, nb, true)) {
        r.d.resize(na + nb);
        gjntt::nttMulRaw(a.d.data(), na, a.d.data(), na, r.d.data(), true);
    } else {
        r.d.assign(na + nb, 0);
        if (same) {
            gjmul::sqrKara(a.d.data(), na, r.d.data());
        } else if (lo < GJBIN_KARA_THRESH) {
            mulRaw(a.d.data(), na, b.d.data(), nb, r.d.data());
        } else if (lo >= GJBIN_NTT_THRESH && gjntt::nttWins(na, nb, false)) {
            gjntt::nttMulRaw(a.d.data(), na, b.d.data(), nb, r.d.data(), false);
        } else {
            gjmul::mulKara(a.d.data(), na, b.d.data(), nb, r.d.data());
        }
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
//  �޷��ų���: Knuth Algorithm D (base 2^64)
//  ���ṩ�����Ƴ������ڶ���/�ǳ�С��ģ
// ------------------------------------------------------------
// 4-limb block reduction by a single-limb divisor (precomputed reciprocal blocks).
// Struct layout is part of the assembly ABI: D, s, inv, C1..C5.
struct GjMod4Cps { u64 D, s, inv, C1, C2, C3, C4, C5, C6, C7, C8, C9, d; };
extern "C" u64 gjbin_mod_1s_4p(const u64 *ap, size_t n, const GjMod4Cps *c);
extern "C" u64 gjbin_mod_1s_8p(const u64 *ap, size_t n, const GjMod4Cps *c);
#if !GJ_WIN64_GNU_ASM
extern "C" u64 gjbin_mod_1s_4p(const u64 *ap, size_t n, const GjMod4Cps *c) {
    u64 d = c->D >> c->s;
    if (!d) return 0;
    u128 r = 0;
    for (size_t i = n; i-- > 0;) r = ((r << 64) | (u128)ap[i]) % d;
    return (u64)r;
}
extern "C" u64 gjbin_mod_1s_8p(const u64 *ap, size_t n, const GjMod4Cps *c) {
    return gjbin_mod_1s_4p(ap, n, c);
}
#endif
#if GJ_WIN64_GNU_ASM
__asm__(
".text\n"
".intel_syntax noprefix\n"
".weak gjbin_mod_1s_4p\n"
"gjbin_mod_1s_4p:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push rsi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov rdi, rcx\n"
"mov rsi, rdx\n"
"mov r14, r8\n"
"xor r8d, r8d\n"
"mov r15, qword ptr [r14+0]\n"
"mov r11, qword ptr [r14+24]\n"
"mov rbx, qword ptr [r14+32]\n"
"mov rbp, qword ptr [r14+40]\n"
"mov r13, qword ptr [r14+48]\n"
"mov r12, qword ptr [r14+56]\n"
"mov rdx, rsi\n"
"and edx, 3\n"
"je .Lgjmod4_init0\n"
"cmp edx, 2\n"
"jb .Lgjmod4_init1\n"
"je .Lgjmod4_init2\n"
"lea rdi, [rdi+rsi*8-24]\n"
"mov rax, qword ptr [rdi+8]\n"
"mul r11\n"
"mov r9, qword ptr [rdi]\n"
"add r9, rax\n"
"adc r8, rdx\n"
"mov rax, qword ptr [rdi+16]\n"
"mul rbx\n"
"add r9, rax\n"
"adc r8, rdx\n"
"jmp .Lgjmod4_afterinit\n"
".Lgjmod4_init0:\n"
"lea rdi, [rdi+rsi*8-32]\n"
"mov rax, qword ptr [rdi+8]\n"
"mul r11\n"
"mov r9, qword ptr [rdi]\n"
"add r9, rax\n"
"adc r8, rdx\n"
"mov rax, qword ptr [rdi+16]\n"
"mul rbx\n"
"add r9, rax\n"
"adc r8, rdx\n"
"mov rax, qword ptr [rdi+24]\n"
"mul rbp\n"
"add r9, rax\n"
"adc r8, rdx\n"
"jmp .Lgjmod4_afterinit\n"
".Lgjmod4_init1:\n"
"lea rdi, [rdi+rsi*8-8]\n"
"mov r9, qword ptr [rdi]\n"
"jmp .Lgjmod4_afterinit\n"
".Lgjmod4_init2:\n"
"lea rdi, [rdi+rsi*8-16]\n"
"mov r8, qword ptr [rdi+8]\n"
"mov r9, qword ptr [rdi]\n"
".Lgjmod4_afterinit:\n"
"sub rsi, 4\n"
"jbe .Lgjmod4_tail\n"
".Lgjmod4_loop:\n"
"mov rax, qword ptr [rdi-24]\n"
"mov r10, qword ptr [rdi-32]\n"
"mul r11\n"
"add r10, rax\n"
"mov rax, qword ptr [rdi-16]\n"
"mov ecx, 0\n"
"adc rcx, rdx\n"
"mul rbx\n"
"add r10, rax\n"
"mov rax, qword ptr [rdi-8]\n"
"adc rcx, rdx\n"
"sub rdi, 32\n"
"mul rbp\n"
"add r10, rax\n"
"mov rax, r13\n"
"adc rcx, rdx\n"
"mul r9\n"
"add r10, rax\n"
"mov rax, r12\n"
"adc rcx, rdx\n"
"mul r8\n"
"mov r9, r10\n"
"mov r8, rcx\n"
"add r9, rax\n"
"adc r8, rdx\n"
"sub rsi, 4\n"
"ja .Lgjmod4_loop\n"
".Lgjmod4_tail:\n"
"mov esi, dword ptr [r14+8]\n"
"mov rax, r8\n"
"mul r11\n"
"mov r8, rax\n"
"add r8, r9\n"
"adc rdx, 0\n"
"xor ecx, ecx\n"
"sub ecx, esi\n"
"mov rdi, r8\n"
"shr rdi, cl\n"
"mov ecx, esi\n"
"shl rdx, cl\n"
"or rdi, rdx\n"
"mov rax, rdi\n"
"mul qword ptr [r14+16]\n"
"mov r9, rax\n"
"shl r8, cl\n"
"inc rdi\n"
"add r9, r8\n"
"adc rdx, rdi\n"
"imul rdx, r15\n"
"sub r8, rdx\n"
"lea rax, [r8+r15]\n"
"cmp r9, r8\n"
"cmovb r8, rax\n"
"mov rax, r8\n"
"sub rax, r15\n"
"cmovb rax, r8\n"
"shr rax, cl\n"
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
#endif

#if GJ_WIN64_GNU_ASM
__asm__(
".text\n"
".intel_syntax noprefix\n"
".weak gjbin_mod_1s_8p\n"
"gjbin_mod_1s_8p:\n"
"push rbx\n"
"push rbp\n"
"push rdi\n"
"push rsi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov rdi, rcx\n"
"mov rsi, rdx\n"
"mov r14, r8\n"
"mov r15, qword ptr [r14+0]\n"
"mov rbx, rsi\n"
"and ebx, 7\n"
"jnz .Lgjmod8_grp\n"
"mov ebx, 8\n"
".Lgjmod8_grp:\n"
"mov r12, rsi\n"
"sub r12, rbx\n"
"lea rdi, [rdi+r12*8]\n"
"mov r9, qword ptr [rdi]\n"
"xor r8d, r8d\n"
"cmp ebx, 1\n"
"je .Lgjmod8_topdone\n"
"mov rbp, rbx\n"
"dec rbp\n"
"lea r10, [rdi+8]\n"
"lea r11, [r14+24]\n"
".Lgjmod8_toploop:\n"
"mov rax, qword ptr [r10]\n"
"mul qword ptr [r11]\n"
"add r9, rax\n"
"adc r8, rdx\n"
"add r10, 8\n"
"add r11, 8\n"
"dec rbp\n"
"jnz .Lgjmod8_toploop\n"
".Lgjmod8_topdone:\n"
"mov rsi, r12\n"
"test rsi, rsi\n"
"jz .Lgjmod8_tail\n"
".Lgjmod8_loop:\n"
"sub rdi, 64\n"
"xor ecx, ecx\n"
"mov r10, qword ptr [rdi]\n"
"mov rax, qword ptr [rdi+8]\n"
"mul qword ptr [r14+24]\n"
"add r10, rax\n"
"adc rcx, rdx\n"
"mov rax, qword ptr [rdi+16]\n"
"mul qword ptr [r14+32]\n"
"add r10, rax\n"
"adc rcx, rdx\n"
"mov rax, qword ptr [rdi+24]\n"
"mul qword ptr [r14+40]\n"
"add r10, rax\n"
"adc rcx, rdx\n"
"mov rax, qword ptr [rdi+32]\n"
"mul qword ptr [r14+48]\n"
"add r10, rax\n"
"adc rcx, rdx\n"
"mov rax, qword ptr [rdi+40]\n"
"mul qword ptr [r14+56]\n"
"add r10, rax\n"
"adc rcx, rdx\n"
"mov rax, qword ptr [rdi+48]\n"
"mul qword ptr [r14+64]\n"
"add r10, rax\n"
"adc rcx, rdx\n"
"mov rax, qword ptr [rdi+56]\n"
"mul qword ptr [r14+72]\n"
"add r10, rax\n"
"adc rcx, rdx\n"
"mov rax, r9\n"
"mul qword ptr [r14+80]\n"
"add r10, rax\n"
"adc rcx, rdx\n"
"mov rax, r8\n"
"mul qword ptr [r14+88]\n"
"add r10, rax\n"
"adc rcx, rdx\n"
"mov r9, r10\n"
"mov r8, rcx\n"
"sub rsi, 8\n"
"jnz .Lgjmod8_loop\n"
".Lgjmod8_tail:\n"
"mov r11, qword ptr [r14+24]\n"
"mov esi, dword ptr [r14+8]\n"
"mov rax, r8\n"
"mul r11\n"
"mov r8, rax\n"
"add r8, r9\n"
"adc rdx, 0\n"
"xor ecx, ecx\n"
"sub ecx, esi\n"
"mov rdi, r8\n"
"shr rdi, cl\n"
"mov ecx, esi\n"
"shl rdx, cl\n"
"or rdi, rdx\n"
"mov rax, rdi\n"
"mul qword ptr [r14+16]\n"
"mov r9, rax\n"
"shl r8, cl\n"
"inc rdi\n"
"add r9, r8\n"
"adc rdx, rdi\n"
"imul rdx, r15\n"
"sub r8, rdx\n"
"lea rax, [r8+r15]\n"
"cmp r9, r8\n"
"cmovb r8, rax\n"
"mov rax, r8\n"
"sub rax, r15\n"
"cmovb rax, r8\n"
"shr rax, cl\n"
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
#endif

inline GjMod4Cps gjbin_mod4_makeCps(u64 d) {
    GjMod4Cps c;
    c.d = d;
    c.s = (u64)__builtin_clzll(d);
    c.D = d << c.s;
    u64 r;
    c.inv = div128by64((u64)(~0ULL - c.D), ~0ULL, c.D, r);
    u64 s = c.s, inv = c.inv, D = c.D;
    u64 rsi = s ? ((1ULL << s) | (inv >> (64 - s))) : 1ULL;
    rsi *= (u64)(0 - D);
    u128 p = (u128)inv * rsi;
    u64 plo = (u64)p;
    u64 rdx = (u64)(p >> 64) + rsi;
    c.C1 = rsi >> s;
    u64 *cs[8] = { &c.C2, &c.C3, &c.C4, &c.C5, &c.C6, &c.C7, &c.C8, &c.C9 };
    for (int k = 0; k < 8; ++k) {
        rdx = (~rdx) * D;
        u64 t = rdx + D;
        if (plo >= rdx) t = rdx;
        p = (u128)inv * t;
        plo = (u64)p;
        rdx = (u64)(p >> 64) + t;
        *cs[k] = t >> s;
    }
    return c;
}

inline const GjMod4Cps &gjbin_mod_cps_cached(u64 m) {
    static thread_local u64 cachedM = 0;
    static thread_local GjMod4Cps cachedCps;
    if (cachedM != m) {
        cachedCps = gjbin_mod4_makeCps(m);
        cachedM = m;
    }
    return cachedCps;
}

inline u64 gjbin_mod_vec_small(const u64 *a, size_t n, u64 m) {
    if (m == 1 || n == 0) return 0;
    if (n >= 8 && m <= ((1ULL << 60) - 1ULL)) {
        const GjMod4Cps &c = gjbin_mod_cps_cached(m);
        return gjbin_mod_1s_8p(a, n, &c);
    }
    if (n >= 16 && m <= 0x3fffffffffffffffULL) {
        const GjMod4Cps &c = gjbin_mod_cps_cached(m);
        return gjbin_mod_1s_4p(a, n, &c);
    }
    u128 r = 0;
    for (size_t i = n; i-- > 0;) {
        r = ((((r << 64) | (u128)a[i]) % m));
    }
    return (u64)r;
}

inline u64 gjbin_inv64_odd(u64 d) {
    u64 x = d;
    for (int i = 0; i < 6; ++i) x *= 2 - d * x;
    return x;
}

inline void gjbin_mont_div_odd_vec(const u64 *a, size_t n, u64 d, u64 inv, u64 rem, u64 *q) {
    u64 hinv = (u64)(((u128)d * inv) >> 64);
    u64 invH = (u64)(0 - (u128)hinv * inv);
    u64 carry = rem;
    size_t pairs = n >> 1;
    for (size_t j = 0; j < pairs; ++j) {
        size_t i = j << 1;
        u64 a0 = a[i], a1 = a[i + 1];
        u64 t0 = a0 - carry;
        u64 b1 = (a0 < carry) ? 1ULL : 0ULL;
        u64 t1 = a1 - b1;
        u64 bout = (a1 < b1) ? 1ULL : 0ULL;
        u128 p0 = (u128)t0 * inv;
        u64 q0 = (u64)p0;
        u64 p0hi = (u64)(p0 >> 64);
        u64 q1 = p0hi + (u64)((u128)t1 * inv) + (u64)((u128)t0 * invH);
        u64 h0 = (u64)(((u128)d * q0) >> 64);
        u128 p1 = (u128)d * q1;
        u64 l1 = (u64)p1, h1 = (u64)(p1 >> 64);
        u64 sm = h0 + l1;
        u64 c1 = (sm < h0) ? 1ULL : 0ULL;
        carry = h1 + c1 + bout;
        q[i] = q0;
        q[i + 1] = q1;
    }
    if (n & 1) {
        size_t i = n - 1;
        u64 ai = a[i];
        u64 t = ai - carry;
        u64 borrow = (ai < carry) ? 1ULL : 0ULL;
        u64 qi = t * inv;
        u64 k = (u64)(((u128)d * qi) >> 64);
        carry = k + borrow;
        q[i] = qi;
    }
}

// Single-limb division by odd m>1: one top-down pass with preinverse
// (v = floor(B^2/(m<<s)) - B), quotient n limbs, remainder rem.
inline void gjbin_divrem1_odd(u64 *q, const u64 *a, size_t n, u64 m, u64 &rem) {
    if (n == 0) { rem = 0; return; }
    unsigned s = (unsigned)__builtin_clzll(m);
    u64 d = m << s;
    u64 dummy = 0;
    u64 vlo = div128by64((u64)(0 - d), 0, d, dummy);
    u64 r = s ? (a[n - 1] >> (64 - s)) : 0;
    for (size_t i = n; i-- > 0;) {
        u64 n0 = s ? ((a[i] << s) | (i ? (a[i - 1] >> (64 - s)) : 0)) : a[i];
        u128 p1 = (u128)r * vlo;
        u64 h2 = (u64)(((u128)n0 * vlo) >> 64);
        u128 T = p1 + n0 + h2;
        u64 qhat = r + (u64)(T >> 64);
        u128 N = ((u128)r << 64) | n0;
        u128 p = (u128)qhat * d;
        u128 rr = N - p;
        if (rr >= (u128)d) { qhat++; rr -= d; }
        q[i] = qhat;
        r = (u64)rr;
    }
    rem = r >> s;
}

inline void divmodSmall(const BigInt &a, u64 m, BigInt &q, u64 &rem) {
    if (m == 0) throw std::runtime_error("GJBIN: division by zero");
    size_t n = a.d.size();
    if (n == 0) { q.d.clear(); q.neg = false; rem = 0; return; }
    if (m == 1) { q = a; q.neg = false; rem = 0; return; }
    if (m & 1ULL) {
        q.d.assign(n, 0);
        gjbin_divrem1_odd(q.d.data(), a.d.data(), n, m, rem);
        q.neg = false; q.norm();
        return;
    }
    unsigned t = (unsigned)__builtin_ctzll(m);
    u64 mo = m >> t;
    u64 mask = (1ULL << t) - 1ULL;
    u64 low = a.d[0] & mask;
    if (mo == 1) {
        q.d.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            u64 v = a.d[i] >> t;
            if (i + 1 < n) v |= a.d[i + 1] << (64 - t);
            q.d[i] = v;
        }
        q.neg = false; q.norm();
        rem = low;
        return;
    }
    std::vector<u64> tmp(n);
    for (size_t i = 0; i < n; ++i) {
        u64 v = a.d[i] >> t;
        if (i + 1 < n) v |= a.d[i + 1] << (64 - t);
        tmp[i] = v;
    }
    size_t nn = n;
    while (nn > 0 && tmp[nn - 1] == 0) --nn;
    if (nn == 0) { q.d.clear(); q.neg = false; rem = low; return; }
    u64 r = 0;
    q.d.assign(nn, 0);
    gjbin_divrem1_odd(q.d.data(), tmp.data(), nn, mo, r);
    q.neg = false; q.norm();
    rem = (r << t) | low;
}

inline u64 modSmall(const BigInt &a, u64 m) {
    if (m == 0) throw std::runtime_error("GJBIN: division by zero");
    return gjbin_mod_vec_small(a.d.data(), a.d.size(), m);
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
//  gjdiv: Divide-and-conquer division (Burnikel-Ziegler), raw limb ����
//    ǰ��: ������� limb �� bit63 ����Ϊ 1 (���); ������ڻ����������ƹ��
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
#if GJ_WIN64_GNU_ASM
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

// a - b (Ҫ�� a >= b)
inline GjVec vSubG(const GjVec &a, const GjVec &b) {
    size_t n = a.size(), m = b.size();
    GjVec r(n, 0);
    u64 borrow = 0;
#if GJ_WIN64_GNU_ASM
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

// ���ð� Knuth D (raw), Ҫ�� b �ѹ�� (b.back() bit63=1)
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
#if GJ_WIN64_GNU_ASM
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

// X: <= 3m limb (trimmed), B: 2m limb trimmed �ҹ��, ǰ�� X < B*beta^m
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

// A: trimmed, A < B*beta^n; B: ǡ n limb, trimmed, ���
inline void div2n1nG(const GjVec &A, const GjVec &B, size_t n,
                     GjVec &Q, GjVec &R) {
    if (vCmpG(A, B) < 0) { Q.clear(); R = A; trimG(R); return; }
    if (n & 1) {
        // �Ͷ˲�һ�� 0 digit (�� beta), n+1 ��ż��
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


// ---- BZ ������: �����м��������̸߳��� arena, �ݹ��в� new ----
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
#if GJ_WIN64_GNU_ASM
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
inline BzV bzSub(BzV a, BzV b, BzA &ar) { // Ҫ�� a >= b
    size_t n = a.n, m = b.n;
    u64 *p = ar.alloc(n);
    u64 br = 0;
#if GJ_WIN64_GNU_ASM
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
// ---- Ԥ��Ԫ 3/2 ����Ҷ�� (Moller-Granlund / GMP sbpi1 ˼·) ----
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
#if GJ_WIN64_GNU_ASM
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
// ---- ��ר�ý��Ƴ��� (GMP dcpi1_divappr_q ˼·): �ݹ�ֻ���ϰ�����ȷ�� ----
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
    // np[0..2n) �ɱ�ԭ���޸�; dp[0..n) ��� limb �ѹ�һ��; qp �õ� n limbs, qhOut Ϊ�����λ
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
// ����: ���� trimmed a,b; ���� q; ����һλ������ limb�����ս��� +1 ���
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
    // ��һ�� A �ĵ� i �� limb������ƴ�ӣ������忽����
    auto getA = [&](size_t i) -> u64 {
        if (i >= naN || i >= na + 1) return 0;
        if (i > na) return 0;
        if (s == 0) return (i < na) ? ap[i] : 0;
        u64 lo = (i < na) ? (ap[i] << s) : 0;
        u64 hi = (i && i - 1 < na) ? (ap[i - 1] >> (64 - s)) : 0;
        return lo | hi;
    };
    // A_shift = A * B0 (����һ�� limb); �߶� Ah = limbs [n..2n] (n+1 limbs) ���� B �� qtop(1 limb)+Rh
    u64 *Ah = ar.alloc(n + 1);
    for (size_t i = 0; i <= n; i++) Ah[i] = getA(n - 1 + i);
    BzV Qtop, Rh;
    size_t ahN = n + 1; while (ahN && Ah[ahN - 1] == 0) ahN--;
    if (ahN < n) return false;
    bzSbpi1Leaf({Ah, ahN}, {(u64*)bpn, n}, Qtop, Rh, ar);
    if (Qtop.n > 1) return false;
    u64 qtop = Qtop.n ? Qtop.p[0] : 0;
    // R = Rh * B^n + (A<<limb �ĵ� n limbs)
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
        // ���λ����һ�� B ���ȣ�ֱ����Ϊ��ʼ����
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
// ����: a, b ���� trimmed ����; ���� q��r (trimmed)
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
// С������nb <= BZ_BASE����ָ�뾫ȷ��������һ�������඼�����߳� arena��
// ���� GjVec �� Av/Bv �������η��䣻���ص� Q/R ָ�� arena����Ч���´� arena ���ã���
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
    if (b.d.empty()) throw std::runtime_error("GJBIN: division by zero");
    if (b.d.size() >= 3 && b.d.size() <= gjdiv::BZ_BASE && a.d.size() >= b.d.size()) {
        gjdiv::BzV Qb, Rb;
        gjdiv::divmodRawBzG(a.d.data(), a.d.size(), b.d.data(), b.d.size(), Qb, Rb);
        if (Qb.n) q.d.assign(Qb.p, Qb.p + Qb.n); else q.d.clear();
        if (Rb.n) r.d.assign(Rb.p, Rb.p + Rb.n); else r.d.clear();
        q.neg = false; r.neg = false;
        q.norm(); r.norm();
        return;
    }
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
    if (!a.neg && cmpAbs(a, m) < 0) return a;   // ���� [0, m) ��, ��һ�γ���
    BigInt r = mod(a, m);
    if (r.isNeg()) r = add(r, m);
    return r;
}

// ------------------------------------------------------------
//  toDec: ���ν���ת�� (base 10^18 ��, �ݹ������)
//    P[k] = (10^18)^(2^k), ��̬����; x = q*P[k-1] + r �ݹ�չ����
//    С��ģֱ�ӷ��� divmodSmall��
// ------------------------------------------------------------
namespace gjdec {
const u64 DECCH = 10000000000000000000ULL;

struct PowCache {
    std::mutex mu;
    std::deque<BigInt> v;                 // deque: push_back ��ʹ����Ԫ������ʧЧ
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
// ��������� 10^19 ���ݻ��� (���ڰ���������)
struct PowChunkCache {
    std::mutex mu;
    std::deque<std::pair<size_t, BigInt> > v;
};
inline const BigInt &powChunks(size_t n) {
    static PowChunkCache c;
    std::lock_guard<std::mutex> lk(c.mu);
    for (size_t i = 0; i < c.v.size(); i++) if (c.v[i].first == n) return c.v[i].second;
    BigInt r(1);
    int first = 1;
    for (size_t b = 0; (n >> b) != 0; b++) {
        if ((n >> b) & 1ULL) {
            if (first) { r = pow18((int)b); first = 0; }
            else r = mulAbs(r, pow18((int)b));
        }
    }
    if (c.v.size() < 256) {
        c.v.push_back(std::make_pair(n, BigInt()));
        c.v.back().second = r;
        return c.v.back().second;
    }
    static thread_local BigInt tmp;
    tmp = r;
    return tmp;
}
inline void decRunPair(const std::function<void(int)> &f);
#ifndef GJBIN_PARSE_PAR_MIN_K
#define GJBIN_PARSE_PAR_MIN_K 10
#endif
// ���ν���: ch Ϊ 2^k �� 19 λ�� (��λ��ǰ, �����λ�� 0)
inline BigInt parseRecArr(const u64 *ch, int k, bool allowPar) {
#ifndef GJBIN_PARSE_LEAF
#define GJBIN_PARSE_LEAF 6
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
    bool usePar = false;
    if (allowPar && k >= GJBIN_PARSE_PAR_MIN_K) {
        size_t ext = 0;
        for (size_t i = (half << 1); i-- > half;) {
            if (ch[i]) { ext = i - half + 1; break; }
        }
        if (ext >= (half >> 1)) usePar = true;
    }
    BigInt lo, hi;
    if (usePar) {
        decRunPair([&](int tid) {
            if (tid == 0) lo = parseRecArr(ch, k - 1, false);
            else hi = parseRecArr(ch + half, k - 1, false);
        });
    } else {
        lo = parseRecArr(ch, k - 1, allowPar);
        hi = parseRecArr(ch + half, k - 1, allowPar);
    }
    if (hi.isZero()) return lo;
    hi = mulAbs(hi, pow18(k - 1));
    hi.addAbsInPlace(lo);
    return hi;
}
// ����һ��һ�־ù����̣߳�������һ���̣߳������϶�����������ͻ����ӳ�
inline uint64_t decPickWorkerMask() {
#ifdef _WIN32
    DWORD cur = GetCurrentProcessorNumber();
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len) {
        std::vector<char> buf(len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
            char *p = buf.data(), *end = p + len;
            int bestEff = -1;
            uint64_t bestMask = 0;
            uint64_t curBit = (cur < 64) ? (1ULL << cur) : 0;
            while (p < end) {
                auto *e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p;
                if (e->Relationship == RelationProcessorCore) {
                    uint64_t m = 0;
                    if (e->Processor.GroupMask[0].Group == 0)
                        m = (uint64_t)e->Processor.GroupMask[0].Mask;
                    if (m && (curBit == 0 || (m & curBit) == 0)) {
                        int eff = (int)e->Processor.EfficiencyClass;
                        if (eff > bestEff) { bestEff = eff; bestMask = m; }
                    }
                }
                if (e->Size == 0) break;
                p += e->Size;
            }
            if (bestMask) return bestMask;
        }
    }
#endif
    return 0;
}
class DecPairWorker {
public:
    struct Impl {
        std::mutex mu;
        std::condition_variable cvStart, cvDone;
        std::mutex waitMu;
        const std::function<void(int)> *job;
        std::atomic<uint64_t> gen;
        std::atomic<bool> done, stop;
        Impl() : job(nullptr), gen(0), done(true), stop(false) {}
        void loop() {
            uint64_t seen = 0;
            for (;;) {
                if (stop.load(std::memory_order_acquire)) return;
                uint64_t curGen = gen.load(std::memory_order_acquire);
                if (curGen == seen) {
                    std::unique_lock<std::mutex> lk(mu);
                    cvStart.wait(lk, [&]() {
                        return stop.load(std::memory_order_acquire) ||
                               gen.load(std::memory_order_acquire) != seen;
                    });
                    if (stop.load(std::memory_order_acquire)) return;
                    curGen = gen.load(std::memory_order_acquire);
                }
                seen = curGen;
                const std::function<void(int)> *jb = job;
                (*jb)(1);
                {
                    std::lock_guard<std::mutex> lk(waitMu);
                    done.store(true, std::memory_order_release);
                }
                cvDone.notify_all();
                for (int sp = 0; sp < 20000; sp++) {
                    if (stop.load(std::memory_order_relaxed) ||
                        gen.load(std::memory_order_acquire) != seen) break;
                    gjCpuPause();
                }
            }
        }
        void run(const std::function<void(int)> &f) {
            {
                std::lock_guard<std::mutex> lk(mu);
                job = &f;
                {
                    std::lock_guard<std::mutex> lk2(waitMu);
                    done.store(false, std::memory_order_release);
                }
                gen.fetch_add(1, std::memory_order_release);
            }
            cvStart.notify_one();
            f(0);
            for (int sp = 0; sp < 200000; sp++) {
                if (done.load(std::memory_order_acquire)) { job = nullptr; return; }
                gjCpuPause();
            }
            {
                std::unique_lock<std::mutex> lk(waitMu);
                cvDone.wait(lk, [&]() { return done.load(std::memory_order_acquire); });
            }
            job = nullptr;
        }
    };
    std::shared_ptr<Impl> impl;
    std::thread th;
    DecPairWorker() : impl(std::make_shared<Impl>()) {
        std::shared_ptr<Impl> sp = impl;
        th = std::thread([sp]() {
#ifdef _WIN32
#if defined(GJBIN_DEC_WORKER_PIN) && GJBIN_DEC_WORKER_PIN
            uint64_t targetMask = decPickWorkerMask();
            if (targetMask) {
                uint64_t bit = targetMask & (~targetMask + 1);
                gjPinCurrentThread((GjCpuMask)bit);
            }
#endif
#endif
            sp->loop();
        });
    }
    ~DecPairWorker() {
        impl->stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(impl->mu);
            impl->gen.fetch_add(1, std::memory_order_release);
        }
        impl->cvStart.notify_all();
        if (th.joinable()) th.detach();
    }
    void run(const std::function<void(int)> &f) { impl->run(f); }
};
inline void decRunPair(const std::function<void(int)> &f) {
    static thread_local DecPairWorker w;
    w.run(f);
}
inline void rec(const BigInt &x, size_t chunks, GjVec &out, bool allowPar = false) {
#ifndef GJBIN_DEC_LEAF
#define GJBIN_DEC_LEAF 20
#endif
#ifndef GJBIN_DEC_PAR_MIN
#define GJBIN_DEC_PAR_MIN 160
#endif
    if (x.d.empty()) {
        out.insert(out.end(), chunks, 0);
        return;
    }
    if (chunks <= 3 || x.d.size() <= GJBIN_DEC_LEAF) {
        GjVec cur(x.d.begin(), x.d.end());
        size_t got = 0;
        while (got < chunks && !cur.empty()) {
            u64 r = 0;
            for (size_t i = cur.size(); i-- > 0;)
                cur[i] = div128by64(r, cur[i], DECCH, r);
            while (!cur.empty() && cur.back() == 0) cur.pop_back();
            out.push_back(r);
            got++;
        }
        out.insert(out.end(), chunks - got, 0);
        return;
    }
    size_t lowN = chunks >> 1;
    size_t highN = chunks - lowN;
    const BigInt &pw = powChunks(lowN);
    if (cmpAbs(x, pw) < 0) {
        rec(x, lowN, out, allowPar);
        out.insert(out.end(), highN, 0);
        return;
    }
    BigInt q, r;
    divmodAbs(x, pw, q, r);
    if (allowPar && r.d.size() >= GJBIN_DEC_PAR_MIN && q.d.size() >= GJBIN_DEC_PAR_MIN &&
        r.d.size() <= 2 * q.d.size() && q.d.size() <= 2 * r.d.size()) {
        GjVec oR, oQ;
        oR.reserve(lowN); oQ.reserve(highN);
        decRunPair([&](int tid) {
            if (tid == 0) rec(r, lowN, oR, false);
            else rec(q, highN, oQ, false);
        });
        out.insert(out.end(), oR.begin(), oR.end());
        out.insert(out.end(), oQ.begin(), oQ.end());
        return;
    }
    rec(r, lowN, out, allowPar);
    rec(q, highN, out, allowPar);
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
        size_t digits = (bits * 30103ULL) / 100000ULL + 1;   // ʮ����λ���Ͻ�
        size_t chunks = (digits + 18) / 19;
        BigInt mag; mag.d = d; mag.neg = false;
        gjdec::rec(mag, chunks, parts, true);
        while (parts.size() > 1 && parts.back() == 0) parts.pop_back();
        if (parts.empty()) parts.push_back(0);
    }
    static const std::string dig2 = []() {
        std::string t; t.resize(200);
        for (int i = 0; i < 100; i++) { t[2 * i] = (char)('0' + i / 10); t[2 * i + 1] = (char)('0' + i % 10); }
        return t;
    }();
    u64 top = parts.back();
    size_t topDigits = 1;
    for (u64 t = top; t >= 10; t /= 10) topDigits++;
    size_t total = (neg ? 1 : 0) + topDigits + 19 * (parts.size() - 1);
    std::string out;
    out.resize(total);
    size_t pos = total;
    for (size_t i = 0; i + 1 < parts.size(); i++) {
        u64 v = parts[i];
        for (int j = 0; j < 9; j++) {
            u64 q = v / 100; unsigned r = (unsigned)(v - q * 100);
            out[--pos] = dig2[r * 2 + 1]; out[--pos] = dig2[r * 2];
            v = q;
        }
        out[--pos] = (char)('0' + (int)v);
    }
    size_t done = 0;
    while (done + 1 < topDigits) {
        u64 q = top / 100; unsigned r = (unsigned)(top - q * 100);
        out[--pos] = dig2[r * 2 + 1]; out[--pos] = dig2[r * 2];
        top = q; done += 2;
    }
    if (done < topDigits) out[--pos] = (char)('0' + (int)top);
    if (neg) out[0] = '-';
    return out;
}

// ------------------------------------------------------------
//  ������ GCD / ��չ GCD / ģ��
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
inline BigInt gcdLehmer(const BigInt &a, const BigInt &b);   // ����� egcdLehmer ֮��
inline BigInt gcd(const BigInt &a, const BigInt &b) {
    if (a.isZero()) return absVal(b);
    if (b.isZero()) return absVal(a);
    if (a.d.size() <= 1 || b.d.size() <= 1) {
        const BigInt &big = (a.d.size() <= 1) ? b : a;
        const BigInt &sm = (a.d.size() <= 1) ? a : b;
        u64 u = sm.d.empty() ? 0ULL : sm.d[0];
        if (u == 0) return absVal(big);
        if (u == 1) return BigInt(1ULL);
        u64 v = modSmall(big, u);
        while (v) { u64 t = u % v; u = v; v = t; }
        return BigInt(u);
    }
    if (a.d.size() >= 3 && b.d.size() >= 2) {       // ������ Lehmer ����(ֻ�� X/Y ����)
        if (a.neg || b.neg) {
            BigInt A = absVal(a), B = absVal(b);
            if (A.isZero()) return B;
            if (B.isZero()) return A;
            return gcdLehmer(A, B);
        }
        return gcdLehmer(a, b);
    }
    return gcdBinary(a, b);
}

// ---------------------------------------------------------------------------
// Lehmer ����ŷ�����
//   ����� 128 λ������һ��ŷ����ò��������ۻ��� 2x2 С����i64 �ڣ���
//   ��һ���԰Ѿ������õ������ϡ�1024 λ�����£��ɰٴδ���������ѹ�ɶ�ʮ���ξ���˷���
// ---------------------------------------------------------------------------
#if GJ_WIN64_GNU_ASM
__asm__(
".text\n"
".intel_syntax noprefix\n"
// u64 gjbin_lin_sub(u64* r, const u64* a, const u64* b, size_t n, u64 ca, u64 cb)
// r[0..n) = low_n(a*ca - b*cb); returns signed top (a*ca-b*cb) >> (64*n) mod 2^64
".weak gjasm_lin_sub\n"
"gjasm_lin_sub:\n"
"mov r10, qword ptr [rsp+40]\n"
"mov r11, qword ptr [rsp+48]\n"
"push rbx\n"
"push rsi\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, r10\n"
"mov r13, r11\n"
"mov rdi, rdx\n"
"mov rsi, r8\n"
"mov r8, r9\n"
"xor r9d, r9d\n"
"xor r10d, r10d\n"
"xor r11d, r11d\n"
"test r8, r8\n"
"jz .Llj_linsub_done\n"
".Llj_linsub_loop:\n"
"mov rdx, r12\n"
"mulx rbx, rax, qword ptr [rdi]\n"
"add rax, r9\n"
"adc rbx, 0\n"
"mov r9, rbx\n"
"mov rdx, r13\n"
"mulx r15, r14, qword ptr [rsi]\n"
"add r14, r10\n"
"adc r15, 0\n"
"mov r10, r15\n"
"bt r11, 0\n"
"sbb rax, r14\n"
"setc r11b\n"
"mov qword ptr [rcx], rax\n"
"lea rdi, [rdi+8]\n"
"lea rsi, [rsi+8]\n"
"lea rcx, [rcx+8]\n"
"dec r8\n"
"jnz .Llj_linsub_loop\n"
".Llj_linsub_done:\n"
"bt r11, 0\n"
"mov rax, r9\n"
"sbb rax, r10\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"pop rsi\n"
"pop rbx\n"
"ret\n"
".att_syntax prefix\n"
);
#endif

extern "C" u64 gjbin_lin_sub(u64 *r, const u64 *a, const u64 *b, size_t n, u64 ca, u64 cb);

#if GJ_WIN64_GNU_ASM
__asm__(
".text\n"
".intel_syntax noprefix\n"
// void gjbin_lin_add(u64* r, const u64* a, const u64* b, size_t n, u64 ca, u64 cb)
// r[0..n+2) = a*ca + b*cb (exact n-limb products sum)
".weak gjasm_lin_add\n"
"gjasm_lin_add:\n"
"mov r10, qword ptr [rsp+40]\n"
"mov r11, qword ptr [rsp+48]\n"
"push rbx\n"
"push rsi\n"
"push rdi\n"
"push r12\n"
"push r13\n"
"push r14\n"
"push r15\n"
"mov r12, r10\n"
"mov r13, r11\n"
"mov rdi, rdx\n"
"mov rsi, r8\n"
"mov r8, r9\n"
"xor r9d, r9d\n"
"xor r10d, r10d\n"
"test r8, r8\n"
"jz .Llj_linadd_done\n"
".Llj_linadd_loop:\n"
"mov rdx, r12\n"
"mulx rbx, rax, qword ptr [rdi]\n"
"mov rdx, r13\n"
"mulx r15, r14, qword ptr [rsi]\n"
"mov r11, r10\n"
"add rax, r9\n"
"adc rbx, 0\n"
"add rax, r14\n"
"adc rbx, r15\n"
"adc rbx, r11\n"
"setc r10b\n"
"mov r9, rbx\n"
"mov qword ptr [rcx], rax\n"
"lea rdi, [rdi+8]\n"
"lea rsi, [rsi+8]\n"
"lea rcx, [rcx+8]\n"
"dec r8\n"
"jnz .Llj_linadd_loop\n"
".Llj_linadd_done:\n"
"mov qword ptr [rcx], r9\n"
"mov qword ptr [rcx+8], r10\n"
"pop r15\n"
"pop r14\n"
"pop r13\n"
"pop r12\n"
"pop rdi\n"
"pop rsi\n"
"pop rbx\n"
"ret\n"
".att_syntax prefix\n"
);
#endif

extern "C" void gjbin_lin_add(u64 *r, const u64 *a, const u64 *b, size_t n, u64 ca, u64 cb);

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

// out = in * c��c �޷��ţ�
inline void magMul(GjVec &out, const GjVec &in, u64 c) {
    if (c == 0 || in.empty()) { out.clear(); return; }
    out.resize(in.size() + 1);
#if GJ_WIN64_GNU_ASM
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
#if GJ_WIN64_GNU_ASM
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

// out -= in�������Ƿ��λ��out < in��
inline bool magSub(GjVec &out, const GjVec &in) {
    size_t n = in.size();
    if (n > out.size()) { trimV(out); return true; }
    u64 borrow = 0;
#if GJ_WIN64_GNU_ASM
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

// x �� c1*x + c2*y�������ţ�t1/t2/t3 Ϊ�ݴ棬����ÿ�η��䣩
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

// ���ٴ������������: out = c1*x + c2*y��out ������ x/y ���岻ͬ��
// ֱ�� mul_1 / addmul_1 / submul_1 �͵�д out����ͨ�� magMul ����+�Ƚ�+������һ���ڴ档
inline void combineFast(SNum &out, const SNum &x, i64 c1, const SNum &y, i64 c2) {
    u64 a1 = (u64)(c1 < 0 ? -c1 : c1);
    u64 a2 = (u64)(c2 < 0 ? -c2 : c2);
    bool p1 = (a1 != 0 && !x.a.empty());
    bool p2 = (a2 != 0 && !y.a.empty());
    if (!p1 && !p2) { out.a.clear(); out.neg = false; return; }
    if (!p1) { magMul(out.a, y.a, a2); out.neg = (c2 < 0) ^ y.neg; if (out.a.empty()) out.neg = false; return; }
    if (!p2) { magMul(out.a, x.a, a1); out.neg = (c1 < 0) ^ x.neg; if (out.a.empty()) out.neg = false; return; }
    bool s1 = (c1 < 0) ^ x.neg;
    bool s2 = (c2 < 0) ^ y.neg;
    size_t np = x.a.size(), nq = y.a.size();
#if GJ_WIN64_GNU_ASM
    if (s1 == s2) {
        out.a.resize(np + 1);
        u64 carry = gjbin_mul_1(out.a.data(), x.a.data(), np, a1);
        out.a[np] = carry;
        if (out.a.size() < nq + 1) out.a.resize(nq + 1, 0);
        u64 c = gjbin_addmul1u(out.a.data(), y.a.data(), nq, a2);
        size_t k = nq;
        u128 sm = (u128)out.a[k] + c; out.a[k] = (u64)sm; c = (u64)(sm >> 64);
        k++;
        while (c) {
            if (k == out.a.size()) out.a.push_back(0);
            u128 s2v = (u128)out.a[k] + c; out.a[k] = (u64)s2v; c = (u64)(s2v >> 64);
            k++;
        }
        trimV(out.a);
        out.neg = out.a.empty() ? false : s1;
        return;
    }
    // ��ţ�����Ч����Ϊ�������������������Ϊ��ʱ�������β���
    const GjVec *pv, *nv; u64 pm, nm;
    if (!s1) { pv = &x.a; pm = a1; nv = &y.a; nm = a2; }
    else     { pv = &y.a; pm = a2; nv = &x.a; nm = a1; }
    size_t npp = pv->size(), nn = nv->size();
    out.a.resize(npp + 1);
    u64 carry = gjbin_mul_1(out.a.data(), pv->data(), npp, pm);
    out.a[npp] = carry;
    if (out.a.size() < nn + 1) out.a.resize(nn + 1, 0);
    u64 br = gjbin_submul_ret(out.a.data(), nv->data(), nn, nm);
    u64 v0 = out.a[nn];
    out.a[nn] = v0 - br;
    bool borrow = (v0 < br);
    size_t k = nn + 1;
    while (borrow && k < out.a.size()) {
        u64 v = out.a[k]; out.a[k] = v - 1; borrow = (v == 0); k++;
    }
    if (borrow) {
        size_t L = out.a.size();
        u64 c = 1;
        for (size_t t = 0; t < L; t++) {
            u128 v = (u128)(~out.a[t]) + c;
            out.a[t] = (u64)v; c = (u64)(v >> 64);
        }
        trimV(out.a);
        out.neg = out.a.empty() ? false : true;
    } else {
        trimV(out.a);
        out.neg = false;
    }
#else
    GjVec t1, t2;
    magMul(t1, x.a, a1);
    magMul(t2, y.a, a2);
    bool neg;
    if (s1 == s2) { magAdd(t1, t2); neg = s1; }
    else {
        int cmp = magCmp(t1, t2);
        if (cmp >= 0) { magSub(t1, t2); neg = s1; }
        else { GjVec z(t1); t1 = t2; magSub(t1, z); neg = s2; }
    }
    out.a.swap(t1); out.neg = out.a.empty() ? false : neg;
#endif
}

// 64 λС�̳�����GMP div1 method3����q ͨ����С����֧less 3 λ����
static inline u64 div1Fast64(u64 n, u64 d, u64 &rem) {
    if ((d >> 61) != 0 || n >= (d << 3)) {
        u64 q = n / d; rem = n - q * d; return q;
    }
    return div1Small(n, d, rem);
}
// GMP mpn_hgcd2 ��ֲ������ 128 λ���� (ah:al, bh:bl)���������
// newX = m00*X + m01*Y, newY = m10*X + m11*Y���ɹ����� true��
inline u64 div2_gmp(u64 &rh, u64 &rl, u64 n1, u64 n0, u64 d1, u64 d0) {
    u64 q = 0;
    int ncnt = clz64(n1);
    int dcnt = clz64(d1) - ncnt;
    d1 = (d1 << dcnt) + (d0 >> 1 >> (63 - dcnt));
    d0 <<= dcnt;
    do {
        q <<= 1;
        u64 mask;
        if (__builtin_expect(n1 == d1, 0)) mask = 0 - (u64)(n0 >= d0);
        else mask = 0 - (u64)(n1 > d1);
        q -= mask;
        u64 s0 = mask & d0, s1 = mask & d1;
        u64 t0 = n0 - s0; u64 br = (n0 < s0);
        n0 = t0; n1 = n1 - s1 - br;
        d0 = (d1 << 63) | (d0 >> 1);
        d1 >>= 1;
    } while (dcnt--);
    rh = n1; rl = n0;
    return q;
}

struct HMat { i64 m00, m01, m10, m11; };
__attribute__((noinline)) inline bool hgcd2_leh(u64 ah, u64 al, u64 bh, u64 bl, HMat &M) {
    i64 &m00 = M.m00; i64 &m01 = M.m01; i64 &m10 = M.m10; i64 &m11 = M.m11;
    if (ah < 2 || bh < 2) return false;
    u64 u00, u01, u10, u11;
    if (ah > bh || (ah == bh && al > bl)) {
        u128 t = (((u128)ah << 64) | al) - (((u128)bh << 64) | bl);
        ah = (u64)(t >> 64); al = (u64)t;
        if (ah < 2) return false;
        u00 = u01 = u11 = 1; u10 = 0;
    } else {
        u128 t = (((u128)bh << 64) | bl) - (((u128)ah << 64) | al);
        bh = (u64)(t >> 64); bl = (u64)t;
        if (bh < 2) return false;
        u00 = u10 = u11 = 1; u01 = 0;
    }
    if (ah < bh) goto subtract_a;
    for (;;) {
        if (ah == bh) goto done;
        if (ah < ((u64)1 << 32)) {
            ah = (ah << 32) + (al >> 32);
            bh = (bh << 32) + (bl >> 32);
            break;
        }
        {
            u128 t = (((u128)ah << 64) | al) - (((u128)bh << 64) | bl);
            ah = (u64)(t >> 64); al = (u64)t;
        }
        if (ah < 2) goto done;
        if (ah <= bh) { u01 += u00; u11 += u10; }
        else {
            u64 q; u64 rr0, rr1;
            q = div2_gmp(rr1, rr0, ah, al, bh, bl);
            ah = rr1; al = rr0;
            if (ah < 2) { u01 += q * u00; u11 += q * u10; goto done; }
            q++;
            u01 += q * u00; u11 += q * u10;
        }
    subtract_a:
        if (ah == bh) goto done;
        if (bh < ((u64)1 << 32)) {
            ah = (ah << 32) + (al >> 32);
            bh = (bh << 32) + (bl >> 32);
            goto subtract_a1;
        }
        {
            u128 t = (((u128)bh << 64) | bl) - (((u128)ah << 64) | al);
            bh = (u64)(t >> 64); bl = (u64)t;
        }
        if (bh < 2) goto done;
        if (bh <= ah) { u00 += u01; u10 += u11; }
        else {
            u64 q; u64 rr0, rr1;
            q = div2_gmp(rr1, rr0, bh, bl, ah, al);
            bh = rr1; bl = rr0;
            if (bh < 2) { u00 += q * u01; u10 += q * u11; goto done; }
            q++;
            u00 += q * u01; u10 += q * u11;
        }
    }
    for (;;) {
        ah -= bh;
        if (ah < ((u64)1 << 33)) break;
        if (ah <= bh) { u01 += u00; u11 += u10; }
        else {
            u64 rem; u64 q = div1Fast64(ah, bh, rem); ah = rem;
            if (ah < ((u64)1 << 33)) { u01 += q * u00; u11 += q * u10; break; }
            q++;
            u01 += q * u00; u11 += q * u10;
        }
    subtract_a1:
        bh -= ah;
        if (bh < ((u64)1 << 33)) break;
        if (bh <= ah) { u00 += u01; u10 += u11; }
        else {
            u64 rem; u64 q = div1Fast64(bh, ah, rem); bh = rem;
            if (bh < ((u64)1 << 33)) { u00 += q * u01; u10 += q * u11; break; }
            q++;
            u00 += q * u01; u10 += q * u11;
        }
    }
done:
    m00 = (i64)u11; m01 = -(i64)u01; m10 = -(i64)u10; m11 = (i64)u00;
    return true;
}
inline BigInt bigFromU128(u128 v) {
    BigInt r;
    u64 lo = (u64)v, hi = (u64)(v >> 64);
    if (lo) r.d.push_back(lo);
    if (hi) r.d.push_back(hi);
    return r;
}
inline u128 lowU128(const GjVec &v) {
    u64 lo = v.size() > 0 ? v[0] : 0;
    u64 hi = v.size() > 1 ? v[1] : 0;
    return ((u128)hi << 64) | lo;
}
inline BigInt signedMulRow(const SNum &row, i128 c) {
    if (c == 0 || row.a.empty()) return BigInt();
    u128 mag = (c < 0) ? (u128)(-c) : (u128)c;
    BigInt p = mul(toBig(row), bigFromU128(mag));
    if (p.isZero()) return p;
    if (c < 0) p.neg = !p.neg;
    return p;
}
// ȡ floor(v / 2^s) �ĵ� 128 λ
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

// out = in * m (m up to 128 bits), using u64 limb mul/addmul without BigInt allocation
inline void magMul128(GjVec &out, const GjVec &in, u128 m) {
    if (m == 0 || in.empty()) { out.clear(); return; }
    u64 m0 = (u64)m, m1 = (u64)(m >> 64);
    size_t n = in.size();
    out.assign(n + (m1 ? 2 : 1), 0);
#if GJ_WIN64_GNU_ASM
    u64 carry = 0;
    if (m0) carry = gjbin_mul_1(out.data(), in.data(), n, m0);
    out[n] = carry;
    if (m1) {
        u64 c = gjbin_addmul1u(out.data() + 1, in.data(), n, m1);
        out[n + 1] = c;
    }
#else
    u64 c = 0;
    for (size_t i = 0; i < n; i++) {
        u128 p = (u128)in[i] * m0 + c;
        out[i] = (u64)p; c = (u64)(p >> 64);
    }
    out[n] = c;
    if (m1) {
        c = 0;
        for (size_t i = 0; i < n; i++) {
            u128 p = (u128)in[i] * m1 + (u128)out[i + 1] + c;
            out[i + 1] = (u64)p; c = (u64)(p >> 64);
        }
        out[n + 1] = c;
    }
#endif
    trimV(out);
}

// out = c1*x + c2*y (signed 128-bit coefficients), into BigInt without BigInt mul allocations
inline void linearCombine128(BigInt &out, const SNum &x, i128 c1, const SNum &y, i128 c2,
                             GjVec &t1, GjVec &t2) {
    u128 a1 = (c1 < 0) ? (u128)(-c1) : (u128)c1;
    u128 a2 = (c2 < 0) ? (u128)(-c2) : (u128)c2;
    bool s1 = (c1 < 0) ^ x.neg;
    bool s2 = (c2 < 0) ^ y.neg;
    magMul128(t1, x.a, a1);
    magMul128(t2, y.a, a2);
    bool neg;
    if (s1 == s2) {
        magAdd(t1, t2);
        neg = s1;
    } else {
        int c = magCmp(t1, t2);
        if (c >= 0) { magSub(t1, t2); neg = s1; }
        else { GjVec z; z.swap(t1); t1.swap(t2); magSub(t1, z); neg = s2; }
    }
    if (t1.empty()) neg = false;
    out.d.swap(t1);
    out.neg = neg;
    if (out.d.empty()) out.neg = false;
}



// ---------------------------------------------------------------------------
// Fixed-capacity Lehmer core for <=58-limb operands: pointers + no heap in hot loop
// ---------------------------------------------------------------------------
template<size_t CAP>
struct FB {
    u64 d[CAP];
    size_t n;
    bool neg;
    FB() : n(0), neg(false) {}
};
template<size_t CAP>
inline void fTrim(FB<CAP> &v) { while (v.n && v.d[v.n - 1] == 0) v.n--; if (!v.n) v.neg = false; }
template<size_t CAP>
inline size_t fBitCount(const FB<CAP> &v) {
    if (!v.n) return 0;
    return (v.n - 1) * 64 + (size_t)(64 - clz64(v.d[v.n - 1]));
}
template<size_t CAP>
inline void fSetBig(FB<CAP> &v, const BigInt &b) {
    size_t n = b.d.size();
    if (n > CAP) n = CAP;
    for (size_t i = 0; i < n; i++) v.d[i] = b.d[i];
    v.n = n; v.neg = b.neg && n;
    fTrim(v);
    if (v.n + 2 < CAP) { v.d[v.n] = 0; v.d[v.n+1] = 0; v.d[v.n+2] = 0; }
}
template<size_t CAP>
inline BigInt fToBig(const FB<CAP> &v) {
    BigInt r;
    r.d.assign(v.d, v.d + v.n);
    r.neg = v.neg && v.n;
    return r;
}
template<size_t CAP>
inline void fToBigInto(BigInt &r, const FB<CAP> &v) {
    r.d.assign(v.d, v.d + v.n);
    r.neg = v.neg && v.n;
}
template<size_t CAP>
inline int fCmp(const FB<CAP> &x, const FB<CAP> &y) {
    if (x.n != y.n) return x.n < y.n ? -1 : 1;
    for (size_t i = x.n; i-- > 0;) if (x.d[i] != y.d[i]) return x.d[i] < y.d[i] ? -1 : 1;
    return 0;
}
template<size_t CAP>
inline void fMul128Raw(FB<CAP> &out, const u64 *in, size_t n, u128 m) {
    if (m == 0 || n == 0) { out.n = 0; out.neg = false; return; }
    u64 m0 = (u64)m, m1 = (u64)(m >> 64);
    if (m0) {
        u64 cy = gjbin_mul_1(out.d, in, n, m0);
        out.d[n] = cy; out.n = n + (cy != 0);
    } else {
        for (size_t i = 0; i <= n; i++) out.d[i] = 0;
        out.n = n;
    }
    if (m1) {
        u64 c = gjbin_addmul1u(out.d + 1, in, n, m1);
        out.d[n + 1] = c; out.n = n + 1 + (c != 0);
        while (out.n && out.d[out.n - 1] == 0) out.n--;
    }
    if (!out.n) out.neg = false;
}
template<size_t CAP>
inline void fLinear128(FB<CAP> &out, const FB<CAP> &x, i128 c1, const FB<CAP> &y, i128 c2,
                       FB<CAP> &t1, FB<CAP> &t2) {
    u128 a1 = (c1 < 0) ? (u128)(-c1) : (u128)c1;
    u128 a2 = (c2 < 0) ? (u128)(-c2) : (u128)c2;
    bool s1 = (c1 < 0) ^ x.neg, s2 = (c2 < 0) ^ y.neg;
    fMul128Raw(t1, x.d, x.n, a1);
    fMul128Raw(t2, y.d, y.n, a2);
    if (s1 == s2) {
        size_t L = t1.n > t2.n ? t1.n : t2.n;
        u64 cy = 0;
        for (size_t i = 0; i < L; i++) {
            u128 z = (u128)(i < t1.n ? t1.d[i] : 0) + (i < t2.n ? t2.d[i] : 0) + cy;
            out.d[i] = (u64)z; cy = (u64)(z >> 64);
        }
        out.n = L;
        if (cy && out.n < CAP) out.d[out.n++] = cy;
        out.neg = out.n ? s1 : false; fTrim(out); return;
    }
    int c = t1.n != t2.n ? (t1.n < t2.n ? -1 : 1) : 0;
    if (!c) for (size_t i = t1.n; i-- > 0;) if (t1.d[i] != t2.d[i]) { c = t1.d[i] < t2.d[i] ? -1 : 1; break; }
    const FB<CAP> *a = &t1, *b = &t2; bool sn = s1;
    if (c < 0) { a = &t2; b = &t1; sn = s2; }
    u64 br = 0;
    for (size_t i = 0; i < a->n; i++) {
        u64 bi = i < b->n ? b->d[i] : 0;
        u128 sub=(u128)bi+br; u64 lo=(u64)sub; u64 hi=(u64)(sub>>64);
        u64 t=a->d[i]; out.d[i]=t-lo; br=(t<lo)||(hi!=0);
    }
    out.n = a->n; out.neg = out.n ? sn : false; fTrim(out);
}
template<size_t CAP>
inline void fLinear64(FB<CAP> &out, const FB<CAP> &x, i64 c1, const FB<CAP> &y, i64 c2,
                      FB<CAP> &t1, FB<CAP> &t2) {
    u64 a1 = (u64)(c1 < 0 ? -c1 : c1), a2 = (u64)(c2 < 0 ? -c2 : c2);
    bool s1 = (c1 < 0) ^ x.neg, s2 = (c2 < 0) ^ y.neg;
    fMul128Raw(t1, x.d, x.n, (u128)a1);
    fMul128Raw(t2, y.d, y.n, (u128)a2);
    if (s1 == s2) {
        size_t L = t1.n > t2.n ? t1.n : t2.n;
        u64 cy = 0;
        for (size_t i = 0; i < L; i++) {
            u128 z = (u128)(i < t1.n ? t1.d[i] : 0) + (i < t2.n ? t2.d[i] : 0) + cy;
            out.d[i] = (u64)z; cy = (u64)(z >> 64);
        }
        out.n = L;
        if (cy && out.n < CAP) out.d[out.n++] = cy;
        out.neg = out.n ? s1 : false; fTrim(out); return;
    }
    int c = t1.n != t2.n ? (t1.n < t2.n ? -1 : 1) : 0;
    if (!c) for (size_t i = t1.n; i-- > 0;) if (t1.d[i] != t2.d[i]) { c = t1.d[i] < t2.d[i] ? -1 : 1; break; }
    const FB<CAP> *a = &t1, *b = &t2; bool sn = s1;
    if (c < 0) { a = &t2; b = &t1; sn = s2; }
    u64 br = 0;
    for (size_t i = 0; i < a->n; i++) {
        u64 bi = i < b->n ? b->d[i] : 0;
        u128 sub = (u128)bi + br; u64 lo = (u64)sub; u64 hi = (u64)(sub >> 64);
        u64 t = a->d[i]; out.d[i] = t - lo; br = (t < lo) || (hi != 0);
    }
    out.n = a->n; out.neg = out.n ? sn : false; fTrim(out);
}
template<size_t CAP>
inline void fCombine(FB<CAP> &out, const FB<CAP> &x, i64 c1, const FB<CAP> &y, i64 c2) {
    u64 a1 = (u64)(c1 < 0 ? -c1 : c1);
    u64 a2 = (u64)(c2 < 0 ? -c2 : c2);
    bool p1 = a1 != 0 && x.n != 0;
    bool p2 = a2 != 0 && y.n != 0;
    if (!p1 && !p2) { out.n = 0; out.neg = false; return; }
    if (!p1) {
        u64 cy = gjbin_mul_1(out.d, y.d, y.n, a2); out.d[y.n] = cy;
        out.n = y.n + (cy != 0); out.neg = ((c2 < 0) ^ y.neg) && out.n; fTrim(out); return;
    }
    if (!p2) {
        u64 cy = gjbin_mul_1(out.d, x.d, x.n, a1); out.d[x.n] = cy;
        out.n = x.n + (cy != 0); out.neg = ((c1 < 0) ^ x.neg) && out.n; fTrim(out); return;
    }
    bool s1 = (c1 < 0) ^ x.neg, s2 = (c2 < 0) ^ y.neg;
    size_t np = x.n, nq = y.n;
    if (s1 == s2) {
        size_t nmax = np > nq ? np : nq;
        size_t ndiff = np > nq ? np - nq : nq - np;
        if (false && ndiff <= 1 && nmax + 2 <= CAP) {
            if (np < nmax) { const_cast<FB<CAP>*>(&x)->d[np] = 0; }
            if (nq < nmax) { const_cast<FB<CAP>*>(&y)->d[nq] = 0; }
            gjbin_lin_add(out.d, x.d, y.d, nmax, a1, a2);
            out.n = nmax + 2; out.neg = s1; fTrim(out); return;
        }
        u64 cy = gjbin_mul_1(out.d, x.d, np, a1);
        out.d[np] = cy;
        size_t L = np + 1;
        for (size_t i = L; i < nq + 1; i++) out.d[i] = 0;
        if (L < nq + 1) L = nq + 1;
        u64 c = gjbin_addmul1u(out.d, y.d, nq, a2);
        size_t k = nq;
        while (c) {
            u128 z = (u128)out.d[k] + c; out.d[k] = (u64)z; c = (u64)(z >> 64); k++;
            if (k > L) { if (L < CAP) out.d[L] = 0; L = k; }
        }
        if (L > np + 1) { /* trailing zeros already set up to nq, carry chain initialized via out.d[nq] existing */ }
        out.n = L; out.neg = s1; fTrim(out); return;
    }
    const FB<CAP> *pv, *nv; u64 pm, nm;
    if (!s1) { pv = &x; pm = a1; nv = &y; nm = a2; }
    else     { pv = &y; pm = a2; nv = &x; nm = a1; }
    size_t npp = pv->n, nn = nv->n;
    size_t nmax = npp > nn ? npp : nn;
    size_t ndiff = npp > nn ? npp - nn : nn - npp;
    if (false && ndiff <= 1 && nmax + 2 <= CAP) {
        if (npp < nmax) { const_cast<FB<CAP>*>(pv)->d[npp] = 0; }
        if (nn < nmax)  { const_cast<FB<CAP>*>(nv)->d[nn] = 0; }
        u64 hi = gjbin_lin_sub(out.d, pv->d, nv->d, nmax, pm, nm);
        if ((i64)hi >= 0) {
            out.n = nmax;
            if (hi) { out.d[out.n++] = hi; }
            out.neg = false; fTrim(out);
        } else {
            u64 c = 1;
            for (size_t i = 0; i < nmax; i++) { u128 v = (u128)(~out.d[i]) + c; out.d[i] = (u64)v; c = (u64)(v >> 64); }
            u64 top = (u64)(~hi) + c;
            out.n = nmax;
            if (top) out.d[out.n++] = top;
            out.neg = out.n != 0; fTrim(out);
        }
        return;
    }
    u64 cy = gjbin_mul_1(out.d, pv->d, npp, pm);
    out.d[npp] = cy;
    size_t L = npp + 1;
    for (size_t i = L; i < nn + 1; i++) out.d[i] = 0;
    if (L < nn + 1) L = nn + 1;
    u64 br = gjbin_submul_ret(out.d, nv->d, nn, nm);
    u64 v0 = out.d[nn]; out.d[nn] = v0 - br;
    bool borrow = (v0 < br);
    size_t k = nn + 1;
    while (borrow && k < L) { u64 v = out.d[k]; out.d[k] = v - 1; borrow = (v == 0); k++; }
    if (borrow) {
        u64 c = 1;
        for (size_t i = 0; i < L; i++) { u128 v = (u128)(~out.d[i]) + c; out.d[i] = (u64)v; c = (u64)(v >> 64); }
        out.n = L; out.neg = true; fTrim(out);
    } else { out.n = L; out.neg = false; fTrim(out); }
}

template<size_t CAP>
inline void fSubMulPos(FB<CAP> &out, const FB<CAP> &x, u64 cx, const FB<CAP> &y, u64 cy) {
    if (cy == 0 || y.n == 0) {
        if (cx == 0 || x.n == 0) { out.n = 0; out.neg = false; return; }
        u64 c = gjbin_mul_1(out.d, x.d, x.n, cx); out.d[x.n] = c;
        out.n = x.n + (c != 0); out.neg = false; fTrim(out); return;
    }
    size_t np = x.n, nq = y.n;
    u64 cyy = gjbin_mul_1(out.d, x.d, np, cx); out.d[np] = cyy;
    size_t L = np + 1;
    for (size_t i = L; i < nq + 1; i++) out.d[i] = 0;
    if (L < nq + 1) L = nq + 1;
    u64 br = gjbin_submul_ret(out.d, y.d, nq, cy);
    u64 v0 = out.d[nq]; out.d[nq] = v0 - br;
    bool borrow = (v0 < br);
    size_t k = nq + 1;
    while (borrow && k < L) { u64 v = out.d[k]; out.d[k] = v - 1; borrow = (v == 0); k++; }
    if (borrow) {
        u64 c = 1;
        for (size_t i = 0; i < L; i++) { u128 v = (u128)(~out.d[i]) + c; out.d[i] = (u64)v; c = (u64)(v >> 64); }
        out.n = L; out.neg = true; fTrim(out);
    } else { out.n = L; out.neg = false; fTrim(out); }
}

template<size_t CAP>
struct FU {
    u64 d[CAP];
    size_t n;
    FU() : n(0) {}
};
template<size_t CAP>
inline void fUTrim(FU<CAP> &v) { while (v.n && v.d[v.n - 1] == 0) v.n--; }
template<size_t CAP>
inline size_t fUBits(const FU<CAP> &v) { return v.n ? (v.n - 1) * 64 + (size_t)(64 - clz64(v.d[v.n - 1])) : 0; }
template<size_t CAP>
inline void fUFromBig(FU<CAP> &o, const BigInt &b) {
    size_t n = b.d.size(); if (n > CAP) n = CAP;
    for (size_t i = 0; i < n; i++) o.d[i] = b.d[i];
    o.n = n; fUTrim(o);
}
template<size_t CAP>
inline BigInt fUToBig(const FU<CAP> &v) {
    BigInt r; r.d.assign(v.d, v.d + v.n); r.neg = false; return r;
}
template<size_t CAP>
inline void fUToFB(FB<CAP> &o, const FU<CAP> &v) {
    for (size_t i = 0; i < v.n; i++) o.d[i] = v.d[i];
    o.n = v.n; o.neg = false;
}

extern "C" int gjbin_lehmer2_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, size_t n, u64 a00, u64 a01, u64 a10, u64 a11);
#if GJ_WIN64_GNU_ASM
__asm__(
".text\n"
".intel_syntax noprefix\n"
".weak gjasm_lehmer2_eq\n"
".p2align 5\n"
"gjasm_lehmer2_eq:\n"
"push rbx\n""push rbp\n""push rdi\n""push rsi\n""push r12\n""push r13\n""push r14\n""push r15\n"
"mov rdi, rcx\n""mov rsi, rdx\n"
"mov r10, qword ptr [rsp+112]\n""mov r11, qword ptr [rsp+120]\n""mov r12, qword ptr [rsp+128]\n"
"mov rcx, qword ptr [rsp+104]\n""xor r14d, r14d\n""xor r15d, r15d\n"
".Lgjbin_l2_loop:\n"
"mov rdx, r10\n""mulx rbx, rax, qword ptr [r8]\n"
"mov rdx, r11\n""mulx r13, rbp, qword ptr [r9]\n"
"sub rax, rbp\n""sbb rbx, r13\n""mov r13, r14\n""sar r13, 63\n""add rax, r14\n""adc rbx, r13\n""mov r14, rbx\n""mov qword ptr [rdi], rax\n"
"mov rdx, qword ptr [rsp+136]\n""mulx rbx, rax, qword ptr [r9]\n"
"mov rdx, r12\n""mulx r13, rbp, qword ptr [r8]\n"
"sub rax, rbp\n""sbb rbx, r13\n""mov r13, r15\n""sar r13, 63\n""add rax, r15\n""adc rbx, r13\n""mov r15, rbx\n""mov qword ptr [rsi], rax\n"
"lea r8, [r8+8]\n""lea r9, [r9+8]\n""lea rdi, [rdi+8]\n""lea rsi, [rsi+8]\n""dec rcx\n""jnz .Lgjbin_l2_loop\n"
"mov qword ptr [rdi], r14\n""mov qword ptr [rsi], r15\n"
"test r14, r14\n""js .Lgjbin_l2_fail\n""test r15, r15\n""js .Lgjbin_l2_fail\n""mov eax, 1\n""jmp .Lgjbin_l2_done\n"
".Lgjbin_l2_fail:\n""xor eax, eax\n"
".Lgjbin_l2_done:\n"
"pop r15\n""pop r14\n""pop r13\n""pop r12\n""pop rsi\n""pop rdi\n""pop rbp\n""pop rbx\n""ret\n"
".att_syntax prefix\n");
#endif

extern "C" int gjbin_lehmer2_add_eq(u64 *ox, u64 *oy, const u64 *x, const u64 *y, size_t n, u64 a00, u64 a01, u64 a10, u64 a11);
#if GJ_WIN64_GNU_ASM
__asm__(
".text\n"
".intel_syntax noprefix\n"
".weak gjasm_lehmer2_add_eq\n"
".p2align 5\n"
"gjasm_lehmer2_add_eq:\n"
"push rbx\n""push rbp\n""push rdi\n""push rsi\n""push r12\n""push r13\n""push r14\n""push r15\n"
"mov rdi, rcx\n""mov rsi, rdx\n"
"mov r10, qword ptr [rsp+112]\n""mov r11, qword ptr [rsp+120]\n""mov r12, qword ptr [rsp+128]\n"
"mov rcx, qword ptr [rsp+104]\n""xor r14d, r14d\n""xor r15d, r15d\n"
".Lgjbin_l2a_loop:\n"
"mov rdx, r10\n""mulx rbx, rax, qword ptr [r8]\n"
"mov rdx, r11\n""mulx r13, rbp, qword ptr [r9]\n"
"add rax, rbp\n""adc rbx, r13\n""add rax, r14\n""adc rbx, 0\n""mov r14, rbx\n""mov qword ptr [rdi], rax\n"
"mov rdx, qword ptr [rsp+136]\n""mulx rbx, rax, qword ptr [r9]\n"
"mov rdx, r12\n""mulx r13, rbp, qword ptr [r8]\n"
"add rax, rbp\n""adc rbx, r13\n""add rax, r15\n""adc rbx, 0\n""mov r15, rbx\n""mov qword ptr [rsi], rax\n"
"lea r8, [r8+8]\n""lea r9, [r9+8]\n""lea rdi, [rdi+8]\n""lea rsi, [rsi+8]\n""dec rcx\n""jnz .Lgjbin_l2a_loop\n"
"mov qword ptr [rdi], r14\n""mov qword ptr [rsi], r15\n""mov eax, 1\n"
"pop r15\n""pop r14\n""pop r13\n""pop r12\n""pop rsi\n""pop rdi\n""pop rbp\n""pop rbx\n""ret\n"
".att_syntax prefix\n");
#endif
template<size_t CAP>
inline bool fLehmer2Add(FU<CAP> &ox, FU<CAP> &oy, const FU<CAP> &x, const FU<CAP> &y,
                        u64 a00, u64 a01, u64 a10, u64 a11) {
    if (x.n == 0 || x.n > 32 || x.n != y.n || x.n + 4 > CAP) return false;
    size_t n = x.n;
    gjbin_lehmer2_add_eq(ox.d, oy.d, x.d, y.d, n, a00, a01, a10, a11);
    size_t lx = n + 1; while (lx && ox.d[lx - 1] == 0) lx--; ox.n = lx;
    if (lx + 2 < CAP) { ox.d[lx] = 0; ox.d[lx+1] = 0; ox.d[lx+2] = 0; }
    size_t ly = n + 1; while (ly && oy.d[ly - 1] == 0) ly--; oy.n = ly;
    if (ly + 2 < CAP) { oy.d[ly] = 0; oy.d[ly+1] = 0; oy.d[ly+2] = 0; }
    return true;
}

template<size_t CAP>
inline bool fLehmer2(FB<CAP> &ox, FB<CAP> &oy, const FB<CAP> &x, const FB<CAP> &y,
                     u64 a00, u64 a01, u64 a10, u64 a11) {
    if (x.n == 0 || x.n > 32 || x.n != y.n || x.n + 4 > CAP) return false;
    size_t n = x.n;
    gjbin_lehmer2_eq(ox.d, oy.d, x.d, y.d, n, a00, a01, a10, a11);
    size_t lx = n + 1; while (lx && ox.d[lx - 1] == 0) lx--; ox.n = lx;
    if (lx + 2 < CAP) { ox.d[lx] = 0; ox.d[lx+1] = 0; ox.d[lx+2] = 0; }
    size_t ly = n + 1; while (ly && oy.d[ly - 1] == 0) ly--; oy.n = ly;
    if (ly + 2 < CAP) { oy.d[ly] = 0; oy.d[ly+1] = 0; oy.d[ly+2] = 0; }
    return true;
}

// out = cx*x + cy*y, all unsigned, out must not alias inputs
template<size_t CAP>
inline void fUAddMul(FU<CAP> &out, const FU<CAP> &x, u64 cx, const FU<CAP> &y, u64 cy) {
    bool px = (cx != 0 && x.n != 0), py = (cy != 0 && y.n != 0);
    if (!px && !py) { out.n = 0; return; }
    if (!px) {
        u64 c = gjbin_mul_1(out.d, y.d, y.n, cy); out.d[y.n] = c;
        out.n = y.n + (c != 0); fUTrim(out); return;
    }
    if (!py) {
        u64 c = gjbin_mul_1(out.d, x.d, x.n, cx); out.d[x.n] = c;
        out.n = x.n + (c != 0); fUTrim(out); return;
    }
    size_t np = x.n, nq = y.n;
    u64 c0 = gjbin_mul_1(out.d, x.d, np, cx);
    out.d[np] = c0;
    size_t L = np + 1;
    for (size_t i = L; i < nq + 1; i++) out.d[i] = 0;
    if (L < nq + 1) L = nq + 1;
    u64 c = gjbin_addmul1u(out.d, y.d, nq, cy);
    size_t k = nq;
    while (c) {
        u128 z = (u128)out.d[k] + c; out.d[k] = (u64)z; c = (u64)(z >> 64); k++;
        if (k > L) { if (L < CAP) out.d[L] = 0; L = k; }
    }
    out.n = L; fUTrim(out);
}
// out = cx*x - cy*y, guaranteed nonnegative; returns false on unexpected borrow
template<size_t CAP, class VX, class VY>
inline bool fUSubMul(FB<CAP> &out, const VX &x, u64 cx, const VY &y, u64 cy) {
    if (cy == 0 || y.n == 0) {
        if (cx == 0 || x.n == 0) { out.n = 0; return true; }
        u64 c = gjbin_mul_1(out.d, x.d, x.n, cx); out.d[x.n] = c;
        out.n = x.n + (c != 0); while (out.n && out.d[out.n - 1] == 0) out.n--; return true;
    }
    size_t np = x.n, nq = y.n;
    u64 cyy = gjbin_mul_1(out.d, x.d, np, cx); out.d[np] = cyy;
    size_t L = np + 1;
    for (size_t i = L; i < nq + 1; i++) out.d[i] = 0;
    if (L < nq + 1) L = nq + 1;
    u64 br = gjbin_submul_ret(out.d, y.d, nq, cy);
    u64 v0 = out.d[nq]; out.d[nq] = v0 - br;
    bool borrow = (v0 < br);
    size_t k = nq + 1;
    while (borrow && k < L) { u64 v = out.d[k]; out.d[k] = v - 1; borrow = (v == 0); k++; }
    if (borrow) { out.n = 0; return false; }
    out.n = L; while (out.n && out.d[out.n - 1] == 0) out.n--;
    if (out.n + 2 < CAP) { out.d[out.n] = 0; out.d[out.n+1] = 0; out.d[out.n+2] = 0; }
    return true;
}

template<bool WANTY, size_t CAP>
inline BigInt egcdLehmerFixed(const BigInt &a, const BigInt &b, BigInt &xOut, BigInt &yOut) {
    FB<CAP> bs[4];
    FU<CAP> us[6];
    FB<CAP> *pX=&bs[0], *pY=&bs[1], *qX=&bs[2], *qY=&bs[3];
    FU<CAP> *pU0=&us[0], *pU1=&us[1], *pV0=&us[2], *pV1=&us[3];
    FU<CAP> *qU0=&us[4], *qU1=&us[5];
    FU<CAP> bsV0, bsV1, bsQV0, bsQV1;
    FU<CAP> *qV0=&bsQV0, *qV1=&bsQV1;
    if (WANTY) { pV0=&bsV0; pV1=&bsV1; }
    int sgn = 1;
    fSetBig(*pX, a); fSetBig(*pY, b);
    pU0->d[0] = 1; pU0->n = 1; pU1->n = 0;
    if (WANTY) { pV0->n = 0; pV1->d[0] = 1; pV1->n = 1; }
    auto swapVals = [&]() {
        FB<CAP>* t = pX; pX = pY; pY = t;
        FU<CAP>* u = pU0; pU0 = pU1; pU1 = u;
        if (WANTY) { FU<CAP>* v = pV0; pV0 = pV1; pV1 = v; }
        sgn = -sgn;
    };
    auto plainStep = [&]() {
        BigInt BX = fToBig(*pX), BY = fToBig(*pY), Q, R;
        divmod(BX, BY, Q, R);
        bool firstU = (pU1->n == 0 && pU0->n == 1 && pU0->d[0] == 1);
        if (firstU) {
            qU0->n = 0;
            qU1->d[0] = 1; qU1->n = 1;
        } else {
            BigInt u0 = fUToBig(*pU0), u1 = fUToBig(*pU1);
            BigInt nu1 = add(u0, mul(Q, u1));
            fUFromBig(*qU0, u1);
            fUFromBig(*qU1, nu1);
        }
        FU<CAP>* tu = pU0; pU0 = qU0; qU0 = tu;
        tu = pU1; pU1 = qU1; qU1 = tu;
        if (WANTY) {
            bool firstV = (pV0->n == 0 && pV1->n == 1 && pV1->d[0] == 1);
            if (firstV) {
                qV0->d[0] = 1; qV0->n = 1;
                size_t nq = Q.d.size(); if (nq > CAP) nq = CAP;
                for (size_t i = 0; i < nq; i++) qV1->d[i] = Q.d[i];
                qV1->n = nq; fUTrim(*qV1);
            } else {
                BigInt v0 = fUToBig(*pV0), v1 = fUToBig(*pV1);
                BigInt nv1 = add(v0, mul(Q, v1));
                fUFromBig(*qV0, v1);
                fUFromBig(*qV1, nv1);
            }
            FU<CAP>* tv = pV0; pV0 = qV0; qV0 = tv;
            tv = pV1; pV1 = qV1; qV1 = tv;
        }
        FB<CAP>* t = pX; pX = pY; pY = t;
        fSetBig(*pY, R);
        sgn = -sgn;
    };
    size_t guard = 0;
    for (;;) {
        if (pY->n == 0) break;
        if (++guard > 200000) break;
        size_t by = fBitCount(*pY), bx = fBitCount(*pX);
        if (bx < by) { swapVals(); continue; }
        if (bx <= 62) {
            u64 orr = pX->n ? pX->d[0] : 0, rr = pY->n ? pY->d[0] : 0;
            i64 os = 1, ss = 0, ot = 0, tt = 1;
            while (rr) {
                u64 q = orr / rr; u64 rem = orr - q * rr;
                orr = rr; rr = rem;
                i64 ns = os - (i64)((u64)q * (u64)ss); os = ss; ss = ns;
                i64 nt = ot - (i64)((u64)q * (u64)tt); ot = tt; tt = nt;
            }
            FB<CAP> a0, a1, xr, yr, t1, t2;
            fUToFB(a0, *pU0); fUToFB(a1, *pU1);
            fLinear64(xr, a0, os, a1, -ot, t1, t2);
            if (sgn < 0 && xr.n) xr.neg = !xr.neg;
            fToBigInto(xOut, xr);
            if (WANTY) {
                FB<CAP> b0, b1;
                fUToFB(b0, *pV0); fUToFB(b1, *pV1);
                fLinear64(yr, b0, -os, b1, ot, t1, t2);
                if (sgn < 0 && yr.n) yr.neg = !yr.neg;
                fToBigInto(yOut, yr);
            } else { yOut.d.clear(); yOut.neg = false; }
            return BigInt(orr);
        }
        size_t sh = (bx > 128) ? (bx - 128) : 0;
        if (by <= sh) { plainStep(); continue; }
        u128 Xh, Yh;
        if (bx >= 128) {
            size_t wi = sh >> 6, so = sh & 63;
            u64 x0, x1, x2, y0, y1, y2;
            if (__builtin_expect(wi + 2 < pY->n + 3, 1)) {
                x0 = pX->d[wi]; x1 = pX->d[wi + 1]; x2 = pX->d[wi + 2];
                y0 = pY->d[wi]; y1 = pY->d[wi + 1]; y2 = pY->d[wi + 2];
            } else {
                x0 = wi < pX->n ? pX->d[wi] : 0; x1 = wi + 1 < pX->n ? pX->d[wi + 1] : 0; x2 = wi + 2 < pX->n ? pX->d[wi + 2] : 0;
                y0 = wi < pY->n ? pY->d[wi] : 0; y1 = wi + 1 < pY->n ? pY->d[wi + 1] : 0; y2 = wi + 2 < pY->n ? pY->d[wi + 2] : 0;
            }
            u64 lo2, hi2, ylo2, yhi2;
            if (so == 0) { lo2 = x0; hi2 = x1; ylo2 = y0; yhi2 = y1; }
            else {
                lo2 = (x0 >> so) | (x1 << (64 - so)); hi2 = (x1 >> so) | (x2 << (64 - so));
                ylo2 = (y0 >> so) | (y1 << (64 - so)); yhi2 = (y1 >> so) | (y2 << (64 - so));
            }
            Xh = ((u128)hi2 << 64) | lo2; Yh = ((u128)yhi2 << 64) | ylo2;
        } else {
            unsigned lsh = (unsigned)(128 - bx);
            Xh = ((u128)pX->d[0] | ((u128)pX->d[1] << 64)) << lsh;
            Yh = ((u128)pY->d[0] | ((u128)pY->d[1] << 64)) << lsh;
        }
        leh::HMat hm{1, 0, 0, 1};
        int ok = hgcd2_leh((u64)(Xh >> 64), (u64)Xh, (u64)(Yh >> 64), (u64)Yh, hm) ? 1 : 0;
        if (!ok) { plainStep(); continue; }
        i64 m00=hm.m00, m01=hm.m01, m10=hm.m10, m11=hm.m11;
        u64 a00=(u64)m00, a01=(u64)(-m01), a10=(u64)(-m10), a11=(u64)m11;
        bool okv = fLehmer2(*qX, *qY, *pX, *pY, a00, a01, a10, a11);
        if (!okv) { okv = fUSubMul(*qX, *pX, a00, *pY, a01); okv = okv && fUSubMul(*qY, *pY, a11, *pX, a10); }
        if (!okv) { plainStep(); continue; }
        if (!fLehmer2Add(*qU0, *qU1, *pU0, *pU1, a00, a01, a10, a11)) {
            fUAddMul(*qU0, *pU0, a00, *pU1, a01);
            fUAddMul(*qU1, *pU0, a10, *pU1, a11);
        }
        if (WANTY) {
            if (!fLehmer2Add(*qV0, *qV1, *pV0, *pV1, a00, a01, a10, a11)) {
                fUAddMul(*qV0, *pV0, a00, *pV1, a01);
                fUAddMul(*qV1, *pV0, a10, *pV1, a11);
            }
        }
        FB<CAP>* t = pX; pX = qX; qX = t;
        t = pY; pY = qY; qY = t;
        FU<CAP>* u = pU0; pU0 = qU0; qU0 = u;
        u = pU1; pU1 = qU1; qU1 = u;
        if (WANTY) {
            FU<CAP>* v = pV0; pV0 = qV0; qV0 = v;
            v = pV1; pV1 = qV1; qV1 = v;
        }
    }
    FB<CAP> xr, yr;
    for (size_t i = 0; i < pU0->n; i++) xr.d[i] = pU0->d[i];
    xr.n = pU0->n; xr.neg = false;
    if (sgn < 0 && xr.n) xr.neg = true;
    fToBigInto(xOut, xr);
    if (WANTY) {
        for (size_t i = 0; i < pV0->n; i++) yr.d[i] = pV0->d[i];
        yr.n = pV0->n; yr.neg = (yr.n != 0);
        if (sgn < 0 && yr.n) yr.neg = !yr.neg;
        fToBigInto(yOut, yr);
    } else { yOut.d.clear(); yOut.neg = false; }
    return fToBig(*pX);
}
} // namespace leh
template<bool WANTY>
inline BigInt egcdLehmerT(const BigInt &a, const BigInt &b, BigInt &xOut, BigInt &yOut) {
    using namespace leh;
    {
        size_t mx = a.d.size() > b.d.size() ? a.d.size() : b.d.size();
        if (mx <= 18) return egcdLehmerFixed<WANTY, 24>(a, b, xOut, yOut);
        if (mx <= 34) return egcdLehmerFixed<WANTY, 40>(a, b, xOut, yOut);
        if (mx <= 54) return egcdLehmerFixed<WANTY, 60>(a, b, xOut, yOut);
        if (mx <= 58) return egcdLehmerFixed<WANTY, 72>(a, b, xOut, yOut);
    }
    SNum X, Y, r0a, r1a;
    setFromBig(X, a);
    setFromBig(Y, b);
    r0a.a.assign(1, 1);            // coefficient of original a in X
    r1a.a.assign(1, 0);            // coefficient of original a in Y
    if (magCmp(X.a, Y.a) < 0) {                  // ensure X >= Y
        X.a.swap(Y.a); { bool t = X.neg; X.neg = Y.neg; Y.neg = t; }
        r0a.a.swap(r1a.a); { bool t = r0a.neg; r0a.neg = r1a.neg; r1a.neg = t; }
    }

    // one full BigInt Euclidean step (rare fallback)
    auto plainStep = [&]() {
        BigInt BX = toBig(X), BY = toBig(Y);
        BigInt Q, R;
        divmod(BX, BY, Q, R);
        if (r1a.a.size() <= 1) {
            // Fast path: r1a is a scalar, compute r1a' = r0a - Q*r1a with limb ops
            u64 c = r1a.a.empty() ? 0ULL : r1a.a[0];
            SNum prod;
            if (c != 0 && !Q.isZero()) {
                size_t nq = Q.d.size();
                prod.a.resize(nq + 1);
                u64 cy = gjbin_mul_1(prod.a.data(), Q.d.data(), nq, c);
                prod.a[nq] = cy;
                trimV(prod.a);
                prod.neg = Q.neg ^ r1a.neg;
                if (prod.a.empty()) prod.neg = false;
            }
            bool s1 = r0a.neg, s2 = !prod.neg; // r0a + (-prod)
            SNum nr1;
            if (r0a.a.empty()) { nr1.a.swap(prod.a); nr1.neg = prod.a.empty() ? false : !prod.neg; }
            else if (prod.a.empty()) { nr1.a = r0a.a; nr1.neg = r0a.neg; }
            else if (s1 == s2) {
                nr1.a = r0a.a;
                magAdd(nr1.a, prod.a);
                nr1.neg = nr1.a.empty() ? false : s1;
            } else {
                int cmp = magCmp(r0a.a, prod.a);
                if (cmp >= 0) {
                    nr1.a = r0a.a; magSub(nr1.a, prod.a); nr1.neg = nr1.a.empty() ? false : s1;
                } else {
                    nr1.a = prod.a; magSub(nr1.a, r0a.a); nr1.neg = nr1.a.empty() ? false : s2;
                }
            }
            r0a.a.swap(r1a.a); { bool t = r0a.neg; r0a.neg = r1a.neg; r1a.neg = t; }
            r1a.a.swap(nr1.a); r1a.neg = nr1.neg;
        } else {
            BigInt n0a = toBig(r1a);
            BigInt n1a = sub(toBig(r0a), mul(Q, toBig(r1a)));
            setFromBig(r0a, n0a);
            setFromBig(r1a, n1a);
        }
        X.a.swap(Y.a); X.neg = Y.neg;
        Y.a.assign(R.d.begin(), R.d.end());
        Y.neg = false;
    };
    SNum nX, nY, o0, o2;                   // double buffers, reserve to avoid realloc
    r0a.a.reserve(96); r1a.a.reserve(96);
    nX.a.reserve(96); nY.a.reserve(96);
    o0.a.reserve(96); o2.a.reserve(96);

    size_t guard = 0;
    for (;;) {
        if (Y.isZero()) break;
        if (++guard > 200000) break;

        size_t by = bitCount(Y.a), bx = bitCount(X.a);
        if (bx < by) {                               // swap X/Y and coefficient rows
            X.a.swap(Y.a); { bool t = X.neg; X.neg = Y.neg; Y.neg = t; }
            r0a.a.swap(r1a.a); { bool t = r0a.neg; r0a.neg = r1a.neg; r1a.neg = t; }
            continue;
        }
        if (bx <= 62) {                              // small tail: u64 extended Euclid
            u64 orr = (u64)lowU128(X.a), rr = (u64)lowU128(Y.a);
            i128 os = 1, ss = 0, ot = 0, tt = 1;
            while (rr) {
                u64 q = orr / rr;
                u64 rem = orr - q * rr;
                orr = rr; rr = rem;
                i128 ns = os - (i128)q * ss; os = ss; ss = ns;
                i128 nt = ot - (i128)q * tt; ot = tt; tt = nt;
            }
            linearCombine128(xOut, r0a, os, r1a, ot, o0.a, o2.a);
            if (WANTY) {
                // y = (g - x*a) / b, exact division
                BigInt g = BigInt(orr);
                BigInt prod = mul(xOut, a);
                BigInt num = sub(g, prod);
                BigInt remTmp;
                if (num.isNeg()) {
                    BigInt q, r;
                    divmodAbs(absVal(num), b, q, r);
                    q.neg = !q.isZero();
                    yOut = q;
                } else {
                    divmodAbs(num, b, yOut, remTmp);
                }
            } else yOut = BigInt();
            return BigInt(orr);
        }
        size_t s = (bx > 128) ? (bx - 128) : 0;      // top 128 bits of X window

        bool needPlain = (by <= s) || (bx < by);
        if (needPlain) {
            plainStep();
            continue;
        }

        u128 Xh, Yh;
        if (bx >= 128) { Xh = extract128(X.a, s); Yh = extract128(Y.a, s); }
        else {
            unsigned lsh = (unsigned)(128 - bx);
            Xh = lowU128(X.a) << lsh;
            Yh = lowU128(Y.a) << lsh;
        }
        i64 m00 = 1, m01 = 0, m10 = 0, m11 = 1;
        int steps = 0;
        { leh::HMat hm{m00, m01, m10, m11}; if (hgcd2_leh((u64)(Xh >> 64), (u64)Xh, (u64)(Yh >> 64), (u64)Yh, hm)) { m00=hm.m00; m01=hm.m01; m10=hm.m10; m11=hm.m11; steps = 1; } }

        if (steps == 0) {
            plainStep();
            continue;
        }

        combineFast(nX, X, m00, Y, m01);
        combineFast(nY, X, m10, Y, m11);
        if (nX.neg || nY.neg) {                       // invalid batch: fallback
            plainStep();
            continue;
        }

        combineFast(o0, r0a, m00, r1a, m01);
        combineFast(o2, r1a, m11, r0a, m10);
        r0a.a.swap(o0.a); r0a.neg = o0.neg;
        r1a.a.swap(o2.a); r1a.neg = o2.neg;
        X.a.swap(nX.a); X.neg = nX.neg;
        Y.a.swap(nY.a); Y.neg = nY.neg;
    }
    xOut = toBig(r0a);
    if (WANTY) yOut = BigInt(); else yOut = BigInt();
    return toBig(X);
}
inline BigInt egcdLehmer(const BigInt &a, const BigInt &b, BigInt &xOut, BigInt &yOut) {
    return egcdLehmerT<true>(a, b, xOut, yOut);
}
// ���� x ϵ�� (ģ����), ���� b ������ϵ��, ϵ��������Լ����
inline BigInt egcdLehmerX(const BigInt &a, const BigInt &b, BigInt &xOut) {
    BigInt dummy;
    return egcdLehmerT<false>(a, b, xOut, dummy);
}
// ֻ�� gcd �� Lehmer ������: ��ά��ϵ����, ÿ��ֻ�Դ����� 2 �� combine
template<size_t CAP>
inline BigInt gcdLehmerFixed(const BigInt &a, const BigInt &b) {
    using namespace leh;
    FB<CAP> bs[4];
    FB<CAP> *pX = &bs[0], *pY = &bs[1], *qX = &bs[2], *qY = &bs[3];
    fSetBig(*pX, a); fSetBig(*pY, b);
    if (fCmp(*pX, *pY) < 0) { FB<CAP>* t = pX; pX = pY; pY = t; }
    auto plainStep = [&]() {
        BigInt BX = fToBig(*pX), BY = fToBig(*pY), Q, R;
        divmod(BX, BY, Q, R);
        FB<CAP>* t = pX; pX = pY; pY = t;
        fSetBig(*pY, R);
    };
    for (;;) {
        if (pY->n == 0) break;
        size_t bx = fBitCount(*pX), by = fBitCount(*pY);
        if (bx < by) { FB<CAP>* t = pX; pX = pY; pY = t; continue; }
        if (bx <= 62) {
            u64 xv = pX->n ? pX->d[0] : 0, yv = pY->n ? pY->d[0] : 0;
            while (yv) { u64 r = xv % yv; xv = yv; yv = r; }
            return BigInt(xv);
        }
        size_t sh = (bx > 128) ? (bx - 128) : 0;
        if (by <= sh) { plainStep(); continue; }
        u128 Xh, Yh;
        if (bx >= 128) {
            size_t wi = sh >> 6, so = sh & 63;
            u64 x0, x1, x2, y0, y1, y2;
            if (__builtin_expect(wi + 2 < pX->n + 3 && wi + 2 < pY->n + 3, 1)) {
                x0 = pX->d[wi]; x1 = pX->d[wi + 1]; x2 = pX->d[wi + 2];
                y0 = pY->d[wi]; y1 = pY->d[wi + 1]; y2 = pY->d[wi + 2];
            } else {
                x0 = wi < pX->n ? pX->d[wi] : 0; x1 = wi + 1 < pX->n ? pX->d[wi + 1] : 0; x2 = wi + 2 < pX->n ? pX->d[wi + 2] : 0;
                y0 = wi < pY->n ? pY->d[wi] : 0; y1 = wi + 1 < pY->n ? pY->d[wi + 1] : 0; y2 = wi + 2 < pY->n ? pY->d[wi + 2] : 0;
            }
            u64 lo2, hi2, ylo2, yhi2;
            if (so == 0) { lo2 = x0; hi2 = x1; ylo2 = y0; yhi2 = y1; }
            else {
                lo2 = (x0 >> so) | (x1 << (64 - so)); hi2 = (x1 >> so) | (x2 << (64 - so));
                ylo2 = (y0 >> so) | (y1 << (64 - so)); yhi2 = (y1 >> so) | (y2 << (64 - so));
            }
            Xh = ((u128)hi2 << 64) | lo2; Yh = ((u128)yhi2 << 64) | ylo2;
        } else {
            unsigned lsh = (unsigned)(128 - bx);
            u64 x0 = pX->n > 0 ? pX->d[0] : 0, x1 = pX->n > 1 ? pX->d[1] : 0;
            u64 y0 = pY->n > 0 ? pY->d[0] : 0, y1 = pY->n > 1 ? pY->d[1] : 0;
            Xh = ((u128)x0 | ((u128)x1 << 64)) << lsh;
            Yh = ((u128)y0 | ((u128)y1 << 64)) << lsh;
        }
        leh::HMat hm{1, 0, 0, 1};
        if (!hgcd2_leh((u64)(Xh >> 64), (u64)Xh, (u64)(Yh >> 64), (u64)Yh, hm)) { plainStep(); continue; }
        u64 a00 = (u64)hm.m00, a01 = (u64)(-hm.m01), a10 = (u64)(-hm.m10), a11 = (u64)hm.m11;
        bool ok = fLehmer2(*qX, *qY, *pX, *pY, a00, a01, a10, a11);
        if (!ok) { ok = fUSubMul(*qX, *pX, a00, *pY, a01); ok = ok && fUSubMul(*qY, *pY, a11, *pX, a10); }
        if (!ok) { plainStep(); continue; }
        FB<CAP>* t = pX; pX = qX; qX = t;
        t = pY; pY = qY; qY = t;
    }
    return fToBig(*pX);
}
inline BigInt gcdLehmer(const BigInt &a, const BigInt &b) {
    if (a.d.size() <= 1096 && b.d.size() <= 1096) return gcdLehmerFixed<1100>(a, b);
    using namespace leh;
    SNum X, Y;
    setFromBig(X, a); setFromBig(Y, b);
    if (X.isZero()) { BigInt r = toBig(Y); r.neg = false; return r; }
    if (Y.isZero()) { BigInt r = toBig(X); r.neg = false; return r; }
    if (magCmp(X.a, Y.a) < 0) X.a.swap(Y.a);
    size_t cap = (X.a.size() > Y.a.size() ? X.a.size() : Y.a.size()) + 3;
    SNum nX, nY;
    nX.a.reserve(cap); nY.a.reserve(cap);
    for (;;) {
        if (Y.isZero()) break;
        size_t by = bitCount(Y.a), bx = bitCount(X.a);
        if (bx < by) { X.a.swap(Y.a); X.neg = Y.neg = false; continue; }
        if (bx <= 62) {
            u64 xv = (u64)lowU128(X.a), yv = (u64)lowU128(Y.a);
            while (yv) { u64 r = xv % yv; xv = yv; yv = r; }
            return BigInt(xv);
        }
        size_t s = (bx > 128) ? (bx - 128) : 0;
        if (by <= s || bx < by) {                        // �������
            BigInt BX = toBig(X), BY = toBig(Y), Q, R;
            divmod(BX, BY, Q, R);
            X.a.swap(Y.a);
            Y.a.assign(R.d.begin(), R.d.end());
            continue;
        }
        u128 Xh, Yh;
        if (bx >= 128) { Xh = extract128(X.a, s); Yh = extract128(Y.a, s); }
        else {
            unsigned lsh = (unsigned)(128 - bx);
            Xh = lowU128(X.a) << lsh;
            Yh = lowU128(Y.a) << lsh;
        }
        i64 m00 = 1, m01 = 0, m10 = 0, m11 = 1;
        int steps = 0;
        { leh::HMat hm{m00, m01, m10, m11}; if (hgcd2_leh((u64)(Xh >> 64), (u64)Xh, (u64)(Yh >> 64), (u64)Yh, hm)) { m00=hm.m00; m01=hm.m01; m10=hm.m10; m11=hm.m11; steps = 1; } }

        if (steps == 0) {                                // �˻�: �����һ��
            BigInt BX = toBig(X), BY = toBig(Y), Q, R;
            divmod(BX, BY, Q, R);
            X.a.swap(Y.a);
            Y.a.assign(R.d.begin(), R.d.end());
            continue;
        }
        nX.neg = false; nY.neg = false;
        combineFast(nX, X, m00, Y, m01);
        combineFast(nY, X, m10, Y, m11);
        if (nX.neg || nY.neg) {                          // ����ʧЧ: �����һ��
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

// ��Ԫ: ����ģ���߶������㷨; Ҫ�� gcd(a,m)=1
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
    BigInt amStorage;
    const BigInt *ap = &a;
    if (a.neg || cmpAbs(a, m) >= 0) { amStorage = modPos(a, m); ap = &amStorage; }
    if (ap->isZero()) return false;
    if (m.d.size() >= 3) {
        BigInt dummy;
        size_t kmx = ap->d.size() > m.d.size() ? ap->d.size() : m.d.size();
        BigInt g;
        if (kmx <= 18) g = leh::egcdLehmerFixed<false, 24>(*ap, m, inv, dummy);
        else if (kmx <= 34) g = leh::egcdLehmerFixed<false, 40>(*ap, m, inv, dummy);
        else if (kmx <= 54) g = leh::egcdLehmerFixed<false, 60>(*ap, m, inv, dummy);
        else if (kmx <= 58) g = leh::egcdLehmerFixed<false, 72>(*ap, m, inv, dummy);
        else g = egcdLehmerT<false>(*ap, m, inv, dummy);
        if (!g.isOne()) return false;
        if (!inv.neg && cmpAbs(inv, m) < 0) return true;
        if (inv.neg && cmpAbs(inv, m) < 0) {
            BigInt t = add(m, inv);
            inv.d.swap(t.d); inv.neg = t.neg;
            return true;
        }
        BigInt t = modPos(inv, m);
        inv.d.swap(t.d); inv.neg = t.neg;
        return true;
    }
    if (m.isOdd()) return invOdd(*ap, m, inv);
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
    BigInt tmpA, tmpB;
    const BigInt *Ap = &aIn, *Bp = &bIn;
    if (na) { tmpA = absVal(aIn); Ap = &tmpA; }
    if (nb) { tmpB = absVal(bIn); Bp = &tmpB; }
    const BigInt &A = *Ap, &B = *Bp;
    if (A.isZero()) {
        x = BigInt(); y = nb ? BigInt(-1LL) : BigInt(1LL);
        return B;
    }
    if (B.isZero()) {
        x = na ? BigInt(-1LL) : BigInt(1LL); y = BigInt();
        return A;
    }
    if (A.d.size() >= 3 && B.d.size() >= 2) {       // ������ Lehmer ����
        BigInt g = egcdLehmer(A, B, x, y);
        if (na) x = negate(x);
        if (nb) y = negate(y);
        return g;
    }
    // �����һ���ʱֱ����һ����ģ�棬ʡ�� gcd ������Լ�ֳ���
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
    // Լȥ gcd ��ѡ��������һ����Ϊģ������
    BigInt Ag, Bg, remTmp;
    divmodAbs(A, g, Ag, remTmp);
    divmodAbs(B, g, Bg, remTmp);
    BigInt xp, yp;
    if (Bg.isOne()) {
        if (Bg.isOne() && Ag.isOne()) { xp = BigInt(1ULL); yp = BigInt(); }
        else { xp = BigInt(); yp = BigInt(1ULL); }
        // A*xp + B*yp = g  => �� Bg==1 �� B=g, yp=1
        xp = BigInt(); yp = BigInt(1ULL);
    } else if (Bg.isOdd()) {
        BigInt inv;
        if (!invOdd(Ag, Bg, inv)) {
            // ������ gcd(Ag,Bg)=1; �����ö����Ƴ������ŷ�����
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
        // A*xp - g = k*B  (k ����)
        BigInt num = subAbs(mul(A, xp), g);
        BigInt kq, kr;
        divmodAbs(num, B, kq, kr);
        if (!kr.isZero()) { // ��Ӧ����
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
    } else { // Ag odd, Bg even => �� Bg ���� Ag ����õ� y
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
//  Montgomery ������ (����ģ��)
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
#if GJ_WIN64_GNU_ASM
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
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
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
"mov edx, 0\n"
"adcx rax, rdx\n"
"adox rax, rdx\n"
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
#endif
extern "C" void gjbin_montmul16u(const u64 *mod, u64 n0, const u64 *a, const u64 *b, u64 *out);
// GJBIN_NT_MONT_ASM_BEGIN
#if GJ_WIN64_GNU_ASM
__asm__(R"XM(
.text
.intel_syntax noprefix
.p2align 4
.weak gjbin_montmul4u
gjbin_montmul4u:
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
sub rsp, 48
mov rbp, qword ptr [rsp+152]
mov r12, rcx
mov r13, rdx
mov r14, r8
mov r15, r9
xor eax, eax
mov rdi, rsp
mov ecx, 6
rep stosq
mov rdx, qword ptr [r14+0]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+32], rax
adc qword ptr [rsp+40], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+32]
add rdx, rax
mov qword ptr [rsp+24], rdx
mov rdx, qword ptr [rsp+40]
adc rdx, 0
mov qword ptr [rsp+32], rdx
mov qword ptr [rsp+40], 0
mov rdx, qword ptr [r14+8]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+32], rax
adc qword ptr [rsp+40], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+32]
add rdx, rax
mov qword ptr [rsp+24], rdx
mov rdx, qword ptr [rsp+40]
adc rdx, 0
mov qword ptr [rsp+32], rdx
mov qword ptr [rsp+40], 0
mov rdx, qword ptr [r14+16]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+32], rax
adc qword ptr [rsp+40], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+32]
add rdx, rax
mov qword ptr [rsp+24], rdx
mov rdx, qword ptr [rsp+40]
adc rdx, 0
mov qword ptr [rsp+32], rdx
mov qword ptr [rsp+40], 0
mov rdx, qword ptr [r14+24]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+32], rax
adc qword ptr [rsp+40], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+32]
add rdx, rax
mov qword ptr [rsp+24], rdx
mov rdx, qword ptr [rsp+40]
adc rdx, 0
mov qword ptr [rsp+32], rdx
mov qword ptr [rsp+40], 0
mov rax, qword ptr [rsp+32]
test rax, rax
jne .Lgjbin_m4_sub
mov ecx, 3
.Lgjbin_m4_cmp:
mov rax, qword ptr [rsp+rcx*8]
mov rdx, qword ptr [r12+rcx*8]
cmp rax, rdx
ja .Lgjbin_m4_sub
jb .Lgjbin_m4_done
dec ecx
jns .Lgjbin_m4_cmp
.Lgjbin_m4_sub:
clc
mov ecx, 4
mov rdi, rsp
mov rsi, r12
.Lgjbin_m4_subloop:
mov rax, qword ptr [rdi]
sbb rax, qword ptr [rsi]
mov qword ptr [rdi], rax
lea rdi, [rdi+8]
lea rsi, [rsi+8]
dec ecx
jnz .Lgjbin_m4_subloop
.Lgjbin_m4_done:
xor ecx, ecx
.Lgjbin_m4_copy:
mov rax, qword ptr [rsp+rcx*8]
mov qword ptr [rbp+rcx*8], rax
inc rcx
cmp rcx, 4
jb .Lgjbin_m4_copy
add rsp, 48
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
.p2align 4
.weak gjbin_montmul8u
gjbin_montmul8u:
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
sub rsp, 80
mov rbp, qword ptr [rsp+184]
mov r12, rcx
mov r13, rdx
mov r14, r8
mov r15, r9
xor eax, eax
mov rdi, rsp
mov ecx, 10
rep stosq
mov rdx, qword ptr [r14+0]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r11, rax, qword ptr [r15+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r9, rax, qword ptr [r15+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r11, rax, qword ptr [r15+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r9, rax, qword ptr [r15+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+64], rax
adc qword ptr [rsp+72], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+48], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+64]
add rdx, rax
mov qword ptr [rsp+56], rdx
mov rdx, qword ptr [rsp+72]
adc rdx, 0
mov qword ptr [rsp+64], rdx
mov qword ptr [rsp+72], 0
mov rdx, qword ptr [r14+8]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r11, rax, qword ptr [r15+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r9, rax, qword ptr [r15+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r11, rax, qword ptr [r15+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r9, rax, qword ptr [r15+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+64], rax
adc qword ptr [rsp+72], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+48], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+64]
add rdx, rax
mov qword ptr [rsp+56], rdx
mov rdx, qword ptr [rsp+72]
adc rdx, 0
mov qword ptr [rsp+64], rdx
mov qword ptr [rsp+72], 0
mov rdx, qword ptr [r14+16]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r11, rax, qword ptr [r15+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r9, rax, qword ptr [r15+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r11, rax, qword ptr [r15+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r9, rax, qword ptr [r15+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+64], rax
adc qword ptr [rsp+72], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+48], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+64]
add rdx, rax
mov qword ptr [rsp+56], rdx
mov rdx, qword ptr [rsp+72]
adc rdx, 0
mov qword ptr [rsp+64], rdx
mov qword ptr [rsp+72], 0
mov rdx, qword ptr [r14+24]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r11, rax, qword ptr [r15+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r9, rax, qword ptr [r15+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r11, rax, qword ptr [r15+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r9, rax, qword ptr [r15+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+64], rax
adc qword ptr [rsp+72], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+48], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+64]
add rdx, rax
mov qword ptr [rsp+56], rdx
mov rdx, qword ptr [rsp+72]
adc rdx, 0
mov qword ptr [rsp+64], rdx
mov qword ptr [rsp+72], 0
mov rdx, qword ptr [r14+32]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r11, rax, qword ptr [r15+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r9, rax, qword ptr [r15+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r11, rax, qword ptr [r15+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r9, rax, qword ptr [r15+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+64], rax
adc qword ptr [rsp+72], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+48], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+64]
add rdx, rax
mov qword ptr [rsp+56], rdx
mov rdx, qword ptr [rsp+72]
adc rdx, 0
mov qword ptr [rsp+64], rdx
mov qword ptr [rsp+72], 0
mov rdx, qword ptr [r14+40]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r11, rax, qword ptr [r15+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r9, rax, qword ptr [r15+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r11, rax, qword ptr [r15+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r9, rax, qword ptr [r15+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+64], rax
adc qword ptr [rsp+72], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+48], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+64]
add rdx, rax
mov qword ptr [rsp+56], rdx
mov rdx, qword ptr [rsp+72]
adc rdx, 0
mov qword ptr [rsp+64], rdx
mov qword ptr [rsp+72], 0
mov rdx, qword ptr [r14+48]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r11, rax, qword ptr [r15+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r9, rax, qword ptr [r15+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r11, rax, qword ptr [r15+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r9, rax, qword ptr [r15+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+64], rax
adc qword ptr [rsp+72], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+48], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+64]
add rdx, rax
mov qword ptr [rsp+56], rdx
mov rdx, qword ptr [rsp+72]
adc rdx, 0
mov qword ptr [rsp+64], rdx
mov qword ptr [rsp+72], 0
mov rdx, qword ptr [r14+56]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r11, rax, qword ptr [r15+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r9, rax, qword ptr [r15+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r11, rax, qword ptr [r15+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r9, rax, qword ptr [r15+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+64], rax
adc qword ptr [rsp+72], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+48], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+64]
add rdx, rax
mov qword ptr [rsp+56], rdx
mov rdx, qword ptr [rsp+72]
adc rdx, 0
mov qword ptr [rsp+64], rdx
mov qword ptr [rsp+72], 0
mov rax, qword ptr [rsp+64]
test rax, rax
jne .Lgjbin_m8_sub
mov ecx, 7
.Lgjbin_m8_cmp:
mov rax, qword ptr [rsp+rcx*8]
mov rdx, qword ptr [r12+rcx*8]
cmp rax, rdx
ja .Lgjbin_m8_sub
jb .Lgjbin_m8_done
dec ecx
jns .Lgjbin_m8_cmp
.Lgjbin_m8_sub:
clc
mov ecx, 8
mov rdi, rsp
mov rsi, r12
.Lgjbin_m8_subloop:
mov rax, qword ptr [rdi]
sbb rax, qword ptr [rsi]
mov qword ptr [rdi], rax
lea rdi, [rdi+8]
lea rsi, [rsi+8]
dec ecx
jnz .Lgjbin_m8_subloop
.Lgjbin_m8_done:
xor ecx, ecx
.Lgjbin_m8_copy:
mov rax, qword ptr [rsp+rcx*8]
mov qword ptr [rbp+rcx*8], rax
inc rcx
cmp rcx, 8
jb .Lgjbin_m8_copy
add rsp, 80
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
.p2align 4
.weak gjbin_montmul32u
gjbin_montmul32u:
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
sub rsp, 272
mov rbp, qword ptr [rsp+376]
mov r12, rcx
mov r13, rdx
mov r14, r8
mov r15, r9
xor eax, eax
mov rdi, rsp
mov ecx, 34
rep stosq
xor r8d, r8d
.Lgjbin_m32_outer:
mov rdx, qword ptr [r14+r8*8]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r15+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mov qword ptr [rsp+0], rax
mulx r9, rax, qword ptr [r15+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+8], rax
mulx r11, rax, qword ptr [r15+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+16], rax
mulx r9, rax, qword ptr [r15+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r11, rax, qword ptr [r15+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r9, rax, qword ptr [r15+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r11, rax, qword ptr [r15+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r9, rax, qword ptr [r15+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mulx r11, rax, qword ptr [r15+64]
adox rax, r9
adcx rax, qword ptr [rsp+64]
mov qword ptr [rsp+64], rax
mulx r9, rax, qword ptr [r15+72]
adox rax, r11
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mulx r11, rax, qword ptr [r15+80]
adox rax, r9
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+80], rax
mulx r9, rax, qword ptr [r15+88]
adox rax, r11
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r11, rax, qword ptr [r15+96]
adox rax, r9
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mulx r9, rax, qword ptr [r15+104]
adox rax, r11
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r11, rax, qword ptr [r15+112]
adox rax, r9
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r9, rax, qword ptr [r15+120]
adox rax, r11
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r11, rax, qword ptr [r15+128]
adox rax, r9
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r9, rax, qword ptr [r15+136]
adox rax, r11
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r11, rax, qword ptr [r15+144]
adox rax, r9
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r9, rax, qword ptr [r15+152]
adox rax, r11
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r11, rax, qword ptr [r15+160]
adox rax, r9
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r9, rax, qword ptr [r15+168]
adox rax, r11
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r11, rax, qword ptr [r15+176]
adox rax, r9
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r9, rax, qword ptr [r15+184]
adox rax, r11
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r11, rax, qword ptr [r15+192]
adox rax, r9
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r9, rax, qword ptr [r15+200]
adox rax, r11
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r11, rax, qword ptr [r15+208]
adox rax, r9
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r9, rax, qword ptr [r15+216]
adox rax, r11
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r11, rax, qword ptr [r15+224]
adox rax, r9
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r9, rax, qword ptr [r15+232]
adox rax, r11
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r11, rax, qword ptr [r15+240]
adox rax, r9
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r9, rax, qword ptr [r15+248]
adox rax, r11
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
add qword ptr [rsp+256], rax
adc qword ptr [rsp+264], 0
mov rdx, qword ptr [rsp]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rsp+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rsp+8]
mov qword ptr [rsp+0], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rsp+16]
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+48], rax
mulx r11, rax, qword ptr [r12+64]
adox rax, r9
adcx rax, qword ptr [rsp+64]
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r12+72]
adox rax, r11
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+64], rax
mulx r11, rax, qword ptr [r12+80]
adox rax, r9
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r12+88]
adox rax, r11
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r12+96]
adox rax, r9
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r12+104]
adox rax, r11
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r12+112]
adox rax, r9
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r12+120]
adox rax, r11
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r12+128]
adox rax, r9
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r12+136]
adox rax, r11
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r12+144]
adox rax, r9
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r12+152]
adox rax, r11
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r12+160]
adox rax, r9
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r12+168]
adox rax, r11
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r12+176]
adox rax, r9
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r12+184]
adox rax, r11
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r12+192]
adox rax, r9
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r12+200]
adox rax, r11
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r12+208]
adox rax, r9
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r12+216]
adox rax, r11
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r12+224]
adox rax, r9
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r12+232]
adox rax, r11
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r12+240]
adox rax, r9
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r12+248]
adox rax, r11
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+240], rax
mov rax, r9
mov edx, 0
adcx rax, rdx
adox rax, rdx
mov rdx, qword ptr [rsp+256]
add rdx, rax
mov qword ptr [rsp+248], rdx
mov rdx, qword ptr [rsp+264]
adc rdx, 0
mov qword ptr [rsp+256], rdx
mov qword ptr [rsp+264], 0
inc r8
cmp r8, 32
jb .Lgjbin_m32_outer
mov rax, qword ptr [rsp+256]
test rax, rax
jne .Lgjbin_m32_sub
mov ecx, 31
.Lgjbin_m32_cmp:
mov rax, qword ptr [rsp+rcx*8]
mov rdx, qword ptr [r12+rcx*8]
cmp rax, rdx
ja .Lgjbin_m32_sub
jb .Lgjbin_m32_done
dec ecx
jns .Lgjbin_m32_cmp
.Lgjbin_m32_sub:
clc
mov ecx, 32
mov rdi, rsp
mov rsi, r12
.Lgjbin_m32_subloop:
mov rax, qword ptr [rdi]
sbb rax, qword ptr [rsi]
mov qword ptr [rdi], rax
lea rdi, [rdi+8]
lea rsi, [rsi+8]
dec ecx
jnz .Lgjbin_m32_subloop
.Lgjbin_m32_done:
xor ecx, ecx
.Lgjbin_m32_copy:
mov rax, qword ptr [rsp+rcx*8]
mov qword ptr [rbp+rcx*8], rax
inc rcx
cmp rcx, 32
jb .Lgjbin_m32_copy
add rsp, 272
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
.p2align 4
.weak gjbin_montsqr4u
gjbin_montsqr4u:
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
sub rsp, 80
mov r12, rcx
mov r13, rdx
mov r14, r8
mov r15, r9
xor edi, edi
mov qword ptr [rsp], 0
mov qword ptr [rsp+56], 0
mov qword ptr [rsp+64], 0
mov qword ptr [rsp+72], 0
mov rdx, qword ptr [r14+0]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+8]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r14+16]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r14+24]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+24], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+32], rax
mov rdx, qword ptr [r14+8]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+16]
adox rax, r9
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r14+24]
adox rax, r11
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+40], rax
mov rdx, qword ptr [r14+16]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+24]
adox rax, r9
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+48], rax
clc
mov rax, qword ptr [rsp+0]
mov rbx, qword ptr [rsp+8]
mov rcx, qword ptr [rsp+16]
mov rdx, qword ptr [rsp+24]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+0], rax
mov qword ptr [rsp+8], rbx
mov qword ptr [rsp+16], rcx
mov qword ptr [rsp+24], rdx
mov rax, qword ptr [rsp+32]
mov rbx, qword ptr [rsp+40]
mov rcx, qword ptr [rsp+48]
mov rdx, qword ptr [rsp+56]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+32], rax
mov qword ptr [rsp+40], rbx
mov qword ptr [rsp+48], rcx
mov qword ptr [rsp+56], rdx
adc qword ptr [rsp+64], 0
mov rbx, rsp
mov r10, r14
mov esi, 4
clc
mov rdx, qword ptr [r14+0]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+0]
adc rcx, rax
mov qword ptr [rsp+0], rcx
mov rcx, qword ptr [rsp+8]
adc rcx, r11
mov qword ptr [rsp+8], rcx
mov rdx, qword ptr [r14+8]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+16]
adc rcx, rax
mov qword ptr [rsp+16], rcx
mov rcx, qword ptr [rsp+24]
adc rcx, r11
mov qword ptr [rsp+24], rcx
mov rdx, qword ptr [r14+16]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+32]
adc rcx, rax
mov qword ptr [rsp+32], rcx
mov rcx, qword ptr [rsp+40]
adc rcx, r11
mov qword ptr [rsp+40], rcx
mov rdx, qword ptr [r14+24]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+48]
adc rcx, rax
mov qword ptr [rsp+48], rcx
mov rcx, qword ptr [rsp+56]
adc rcx, r11
mov qword ptr [rsp+56], rcx
adc qword ptr [rsp+64], 0
mov rbx, rsp
mov r8d, 4
.Lgjbin_sq4_redc:
mov rdx, qword ptr [rbx]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rbx+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rbx+8]
mov qword ptr [rbx+8], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rbx+16]
mov qword ptr [rbx+16], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rbx+24]
mov qword ptr [rbx+24], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
add qword ptr [rbx+32], rax
adc qword ptr [rbx+40], 0
jnc .Lgjbin_sq4_redc_next
lea rsi, [rbx+48]
.Lgjbin_sq4_redc_prop:
adc qword ptr [rsi], 0
jnc .Lgjbin_sq4_redc_next
lea rsi, [rsi+8]
jmp .Lgjbin_sq4_redc_prop
.Lgjbin_sq4_redc_next:
add rbx, 8
dec r8d
jnz .Lgjbin_sq4_redc
mov rax, qword ptr [rsp+64]
test rax, rax
jne .Lgjbin_sq4_sub
mov ecx, 3
.Lgjbin_sq4_cmp:
mov rax, qword ptr [rsp+32+rcx*8]
mov rdx, qword ptr [r12+rcx*8]
cmp rax, rdx
ja .Lgjbin_sq4_sub
jb .Lgjbin_sq4_done
dec ecx
jns .Lgjbin_sq4_cmp
.Lgjbin_sq4_sub:
clc
mov ecx, 4
lea rdi, [rsp+32]
mov rsi, r12
.Lgjbin_sq4_subloop:
mov rax, qword ptr [rdi]
sbb rax, qword ptr [rsi]
mov qword ptr [rdi], rax
lea rdi, [rdi+8]
lea rsi, [rsi+8]
dec ecx
jnz .Lgjbin_sq4_subloop
.Lgjbin_sq4_done:
xor ecx, ecx
lea rdi, [rsp+32]
.Lgjbin_sq4_copy:
mov rax, qword ptr [rdi+rcx*8]
mov qword ptr [r15+rcx*8], rax
inc rcx
cmp rcx, 4
jb .Lgjbin_sq4_copy
add rsp, 80
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
.p2align 4
.weak gjbin_montsqr8u
gjbin_montsqr8u:
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
sub rsp, 144
mov r12, rcx
mov r13, rdx
mov r14, r8
mov r15, r9
xor edi, edi
mov qword ptr [rsp], 0
mov qword ptr [rsp+120], 0
mov qword ptr [rsp+128], 0
mov qword ptr [rsp+136], 0
mov rdx, qword ptr [r14+0]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+8]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r14+16]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r14+24]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r14+32]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r14+40]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r14+48]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+48], rax
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+56], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+64], rax
mov rdx, qword ptr [r14+8]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+16]
adox rax, r9
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r14+24]
adox rax, r11
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r14+32]
adox rax, r9
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r14+40]
adox rax, r11
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r11, rax, qword ptr [r14+48]
adox rax, r9
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r14+56]
adox rax, r11
adcx rax, qword ptr [rsp+64]
mov qword ptr [rsp+64], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+72], rax
mov rdx, qword ptr [r14+16]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+24]
adox rax, r9
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r14+32]
adox rax, r11
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r11, rax, qword ptr [r14+40]
adox rax, r9
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r14+48]
adox rax, r11
adcx rax, qword ptr [rsp+64]
mov qword ptr [rsp+64], rax
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+80], rax
mov rdx, qword ptr [r14+24]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+32]
adox rax, r9
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r14+40]
adox rax, r11
adcx rax, qword ptr [rsp+64]
mov qword ptr [rsp+64], rax
mulx r11, rax, qword ptr [r14+48]
adox rax, r9
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+56]
adox rax, r11
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+80], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+88], rax
mov rdx, qword ptr [r14+32]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+40]
adox rax, r9
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+48]
adox rax, r11
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+96], rax
mov rdx, qword ptr [r14+40]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+48]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+56]
adox rax, r11
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+104], rax
mov rdx, qword ptr [r14+48]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+112], rax
clc
mov rax, qword ptr [rsp+0]
mov rbx, qword ptr [rsp+8]
mov rcx, qword ptr [rsp+16]
mov rdx, qword ptr [rsp+24]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+0], rax
mov qword ptr [rsp+8], rbx
mov qword ptr [rsp+16], rcx
mov qword ptr [rsp+24], rdx
mov rax, qword ptr [rsp+32]
mov rbx, qword ptr [rsp+40]
mov rcx, qword ptr [rsp+48]
mov rdx, qword ptr [rsp+56]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+32], rax
mov qword ptr [rsp+40], rbx
mov qword ptr [rsp+48], rcx
mov qword ptr [rsp+56], rdx
mov rax, qword ptr [rsp+64]
mov rbx, qword ptr [rsp+72]
mov rcx, qword ptr [rsp+80]
mov rdx, qword ptr [rsp+88]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+64], rax
mov qword ptr [rsp+72], rbx
mov qword ptr [rsp+80], rcx
mov qword ptr [rsp+88], rdx
mov rax, qword ptr [rsp+96]
mov rbx, qword ptr [rsp+104]
mov rcx, qword ptr [rsp+112]
mov rdx, qword ptr [rsp+120]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+96], rax
mov qword ptr [rsp+104], rbx
mov qword ptr [rsp+112], rcx
mov qword ptr [rsp+120], rdx
adc qword ptr [rsp+128], 0
mov rbx, rsp
mov r10, r14
mov esi, 8
clc
mov rdx, qword ptr [r14+0]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+0]
adc rcx, rax
mov qword ptr [rsp+0], rcx
mov rcx, qword ptr [rsp+8]
adc rcx, r11
mov qword ptr [rsp+8], rcx
mov rdx, qword ptr [r14+8]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+16]
adc rcx, rax
mov qword ptr [rsp+16], rcx
mov rcx, qword ptr [rsp+24]
adc rcx, r11
mov qword ptr [rsp+24], rcx
mov rdx, qword ptr [r14+16]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+32]
adc rcx, rax
mov qword ptr [rsp+32], rcx
mov rcx, qword ptr [rsp+40]
adc rcx, r11
mov qword ptr [rsp+40], rcx
mov rdx, qword ptr [r14+24]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+48]
adc rcx, rax
mov qword ptr [rsp+48], rcx
mov rcx, qword ptr [rsp+56]
adc rcx, r11
mov qword ptr [rsp+56], rcx
mov rdx, qword ptr [r14+32]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+64]
adc rcx, rax
mov qword ptr [rsp+64], rcx
mov rcx, qword ptr [rsp+72]
adc rcx, r11
mov qword ptr [rsp+72], rcx
mov rdx, qword ptr [r14+40]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+80]
adc rcx, rax
mov qword ptr [rsp+80], rcx
mov rcx, qword ptr [rsp+88]
adc rcx, r11
mov qword ptr [rsp+88], rcx
mov rdx, qword ptr [r14+48]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+96]
adc rcx, rax
mov qword ptr [rsp+96], rcx
mov rcx, qword ptr [rsp+104]
adc rcx, r11
mov qword ptr [rsp+104], rcx
mov rdx, qword ptr [r14+56]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+112]
adc rcx, rax
mov qword ptr [rsp+112], rcx
mov rcx, qword ptr [rsp+120]
adc rcx, r11
mov qword ptr [rsp+120], rcx
adc qword ptr [rsp+128], 0
mov rbx, rsp
mov r8d, 8
.Lgjbin_sq8_redc:
mov rdx, qword ptr [rbx]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rbx+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rbx+8]
mov qword ptr [rbx+8], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rbx+16]
mov qword ptr [rbx+16], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rbx+24]
mov qword ptr [rbx+24], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rbx+32]
mov qword ptr [rbx+32], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rbx+40]
mov qword ptr [rbx+40], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rbx+48]
mov qword ptr [rbx+48], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rbx+56]
mov qword ptr [rbx+56], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
add qword ptr [rbx+64], rax
adc qword ptr [rbx+72], 0
jnc .Lgjbin_sq8_redc_next
lea rsi, [rbx+80]
.Lgjbin_sq8_redc_prop:
adc qword ptr [rsi], 0
jnc .Lgjbin_sq8_redc_next
lea rsi, [rsi+8]
jmp .Lgjbin_sq8_redc_prop
.Lgjbin_sq8_redc_next:
add rbx, 8
dec r8d
jnz .Lgjbin_sq8_redc
mov rax, qword ptr [rsp+128]
test rax, rax
jne .Lgjbin_sq8_sub
mov ecx, 7
.Lgjbin_sq8_cmp:
mov rax, qword ptr [rsp+64+rcx*8]
mov rdx, qword ptr [r12+rcx*8]
cmp rax, rdx
ja .Lgjbin_sq8_sub
jb .Lgjbin_sq8_done
dec ecx
jns .Lgjbin_sq8_cmp
.Lgjbin_sq8_sub:
clc
mov ecx, 8
lea rdi, [rsp+64]
mov rsi, r12
.Lgjbin_sq8_subloop:
mov rax, qword ptr [rdi]
sbb rax, qword ptr [rsi]
mov qword ptr [rdi], rax
lea rdi, [rdi+8]
lea rsi, [rsi+8]
dec ecx
jnz .Lgjbin_sq8_subloop
.Lgjbin_sq8_done:
xor ecx, ecx
lea rdi, [rsp+64]
.Lgjbin_sq8_copy:
mov rax, qword ptr [rdi+rcx*8]
mov qword ptr [r15+rcx*8], rax
inc rcx
cmp rcx, 8
jb .Lgjbin_sq8_copy
add rsp, 144
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
.p2align 4
.weak gjbin_montsqr16u
gjbin_montsqr16u:
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
sub rsp, 272
mov r12, rcx
mov r13, rdx
mov r14, r8
mov r15, r9
xor edi, edi
mov qword ptr [rsp], 0
mov qword ptr [rsp+248], 0
mov qword ptr [rsp+256], 0
mov qword ptr [rsp+264], 0
mov rdx, qword ptr [r14+0]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+8]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r14+16]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r14+24]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r14+32]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r14+40]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r14+48]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+48], rax
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r14+64]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+64], rax
mulx r11, rax, qword ptr [r14+72]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+80]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+120], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+128], rax
mov rdx, qword ptr [r14+8]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+16]
adox rax, r9
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r14+24]
adox rax, r11
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r14+32]
adox rax, r9
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r14+40]
adox rax, r11
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r11, rax, qword ptr [r14+48]
adox rax, r9
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r14+56]
adox rax, r11
adcx rax, qword ptr [rsp+64]
mov qword ptr [rsp+64], rax
mulx r11, rax, qword ptr [r14+64]
adox rax, r9
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+72]
adox rax, r11
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r14+80]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+88]
adox rax, r11
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+136], rax
mov rdx, qword ptr [r14+16]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+24]
adox rax, r9
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r14+32]
adox rax, r11
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r11, rax, qword ptr [r14+40]
adox rax, r9
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r14+48]
adox rax, r11
adcx rax, qword ptr [rsp+64]
mov qword ptr [rsp+64], rax
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+64]
adox rax, r11
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r14+72]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+80]
adox rax, r11
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+144], rax
mov rdx, qword ptr [r14+24]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+32]
adox rax, r9
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r14+40]
adox rax, r11
adcx rax, qword ptr [rsp+64]
mov qword ptr [rsp+64], rax
mulx r11, rax, qword ptr [r14+48]
adox rax, r9
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+56]
adox rax, r11
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r14+64]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+72]
adox rax, r11
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+80]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+88]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+152], rax
mov rdx, qword ptr [r14+32]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+40]
adox rax, r9
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+48]
adox rax, r11
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+64]
adox rax, r11
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+72]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+80]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+160], rax
mov rdx, qword ptr [r14+40]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+48]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+56]
adox rax, r11
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+64]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+72]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+80]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+88]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+168], rax
mov rdx, qword ptr [r14+48]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+64]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+72]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+80]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+176], rax
mov rdx, qword ptr [r14+56]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+64]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+72]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+80]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+88]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+184], rax
mov rdx, qword ptr [r14+64]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+72]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+80]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+192], rax
mov rdx, qword ptr [r14+72]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+80]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+88]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+200], rax
mov rdx, qword ptr [r14+80]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+208], rax
mov rdx, qword ptr [r14+88]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+216], rax
mov rdx, qword ptr [r14+96]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+224], rax
mov rdx, qword ptr [r14+104]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+232], rax
mov rdx, qword ptr [r14+112]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+240], rax
clc
mov rax, qword ptr [rsp+0]
mov rbx, qword ptr [rsp+8]
mov rcx, qword ptr [rsp+16]
mov rdx, qword ptr [rsp+24]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+0], rax
mov qword ptr [rsp+8], rbx
mov qword ptr [rsp+16], rcx
mov qword ptr [rsp+24], rdx
mov rax, qword ptr [rsp+32]
mov rbx, qword ptr [rsp+40]
mov rcx, qword ptr [rsp+48]
mov rdx, qword ptr [rsp+56]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+32], rax
mov qword ptr [rsp+40], rbx
mov qword ptr [rsp+48], rcx
mov qword ptr [rsp+56], rdx
mov rax, qword ptr [rsp+64]
mov rbx, qword ptr [rsp+72]
mov rcx, qword ptr [rsp+80]
mov rdx, qword ptr [rsp+88]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+64], rax
mov qword ptr [rsp+72], rbx
mov qword ptr [rsp+80], rcx
mov qword ptr [rsp+88], rdx
mov rax, qword ptr [rsp+96]
mov rbx, qword ptr [rsp+104]
mov rcx, qword ptr [rsp+112]
mov rdx, qword ptr [rsp+120]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+96], rax
mov qword ptr [rsp+104], rbx
mov qword ptr [rsp+112], rcx
mov qword ptr [rsp+120], rdx
mov rax, qword ptr [rsp+128]
mov rbx, qword ptr [rsp+136]
mov rcx, qword ptr [rsp+144]
mov rdx, qword ptr [rsp+152]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+128], rax
mov qword ptr [rsp+136], rbx
mov qword ptr [rsp+144], rcx
mov qword ptr [rsp+152], rdx
mov rax, qword ptr [rsp+160]
mov rbx, qword ptr [rsp+168]
mov rcx, qword ptr [rsp+176]
mov rdx, qword ptr [rsp+184]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+160], rax
mov qword ptr [rsp+168], rbx
mov qword ptr [rsp+176], rcx
mov qword ptr [rsp+184], rdx
mov rax, qword ptr [rsp+192]
mov rbx, qword ptr [rsp+200]
mov rcx, qword ptr [rsp+208]
mov rdx, qword ptr [rsp+216]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+192], rax
mov qword ptr [rsp+200], rbx
mov qword ptr [rsp+208], rcx
mov qword ptr [rsp+216], rdx
mov rax, qword ptr [rsp+224]
mov rbx, qword ptr [rsp+232]
mov rcx, qword ptr [rsp+240]
mov rdx, qword ptr [rsp+248]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+224], rax
mov qword ptr [rsp+232], rbx
mov qword ptr [rsp+240], rcx
mov qword ptr [rsp+248], rdx
adc qword ptr [rsp+256], 0
mov rbx, rsp
mov r10, r14
mov esi, 16
clc
mov rdx, qword ptr [r14+0]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+0]
adc rcx, rax
mov qword ptr [rsp+0], rcx
mov rcx, qword ptr [rsp+8]
adc rcx, r11
mov qword ptr [rsp+8], rcx
mov rdx, qword ptr [r14+8]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+16]
adc rcx, rax
mov qword ptr [rsp+16], rcx
mov rcx, qword ptr [rsp+24]
adc rcx, r11
mov qword ptr [rsp+24], rcx
mov rdx, qword ptr [r14+16]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+32]
adc rcx, rax
mov qword ptr [rsp+32], rcx
mov rcx, qword ptr [rsp+40]
adc rcx, r11
mov qword ptr [rsp+40], rcx
mov rdx, qword ptr [r14+24]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+48]
adc rcx, rax
mov qword ptr [rsp+48], rcx
mov rcx, qword ptr [rsp+56]
adc rcx, r11
mov qword ptr [rsp+56], rcx
mov rdx, qword ptr [r14+32]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+64]
adc rcx, rax
mov qword ptr [rsp+64], rcx
mov rcx, qword ptr [rsp+72]
adc rcx, r11
mov qword ptr [rsp+72], rcx
mov rdx, qword ptr [r14+40]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+80]
adc rcx, rax
mov qword ptr [rsp+80], rcx
mov rcx, qword ptr [rsp+88]
adc rcx, r11
mov qword ptr [rsp+88], rcx
mov rdx, qword ptr [r14+48]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+96]
adc rcx, rax
mov qword ptr [rsp+96], rcx
mov rcx, qword ptr [rsp+104]
adc rcx, r11
mov qword ptr [rsp+104], rcx
mov rdx, qword ptr [r14+56]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+112]
adc rcx, rax
mov qword ptr [rsp+112], rcx
mov rcx, qword ptr [rsp+120]
adc rcx, r11
mov qword ptr [rsp+120], rcx
mov rdx, qword ptr [r14+64]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+128]
adc rcx, rax
mov qword ptr [rsp+128], rcx
mov rcx, qword ptr [rsp+136]
adc rcx, r11
mov qword ptr [rsp+136], rcx
mov rdx, qword ptr [r14+72]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+144]
adc rcx, rax
mov qword ptr [rsp+144], rcx
mov rcx, qword ptr [rsp+152]
adc rcx, r11
mov qword ptr [rsp+152], rcx
mov rdx, qword ptr [r14+80]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+160]
adc rcx, rax
mov qword ptr [rsp+160], rcx
mov rcx, qword ptr [rsp+168]
adc rcx, r11
mov qword ptr [rsp+168], rcx
mov rdx, qword ptr [r14+88]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+176]
adc rcx, rax
mov qword ptr [rsp+176], rcx
mov rcx, qword ptr [rsp+184]
adc rcx, r11
mov qword ptr [rsp+184], rcx
mov rdx, qword ptr [r14+96]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+192]
adc rcx, rax
mov qword ptr [rsp+192], rcx
mov rcx, qword ptr [rsp+200]
adc rcx, r11
mov qword ptr [rsp+200], rcx
mov rdx, qword ptr [r14+104]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+208]
adc rcx, rax
mov qword ptr [rsp+208], rcx
mov rcx, qword ptr [rsp+216]
adc rcx, r11
mov qword ptr [rsp+216], rcx
mov rdx, qword ptr [r14+112]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+224]
adc rcx, rax
mov qword ptr [rsp+224], rcx
mov rcx, qword ptr [rsp+232]
adc rcx, r11
mov qword ptr [rsp+232], rcx
mov rdx, qword ptr [r14+120]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+240]
adc rcx, rax
mov qword ptr [rsp+240], rcx
mov rcx, qword ptr [rsp+248]
adc rcx, r11
mov qword ptr [rsp+248], rcx
adc qword ptr [rsp+256], 0
mov rbx, rsp
mov r8d, 16
.Lgjbin_sq16_redc:
mov rdx, qword ptr [rbx]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rbx+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rbx+8]
mov qword ptr [rbx+8], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rbx+16]
mov qword ptr [rbx+16], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rbx+24]
mov qword ptr [rbx+24], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rbx+32]
mov qword ptr [rbx+32], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rbx+40]
mov qword ptr [rbx+40], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rbx+48]
mov qword ptr [rbx+48], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rbx+56]
mov qword ptr [rbx+56], rax
mulx r11, rax, qword ptr [r12+64]
adox rax, r9
adcx rax, qword ptr [rbx+64]
mov qword ptr [rbx+64], rax
mulx r9, rax, qword ptr [r12+72]
adox rax, r11
adcx rax, qword ptr [rbx+72]
mov qword ptr [rbx+72], rax
mulx r11, rax, qword ptr [r12+80]
adox rax, r9
adcx rax, qword ptr [rbx+80]
mov qword ptr [rbx+80], rax
mulx r9, rax, qword ptr [r12+88]
adox rax, r11
adcx rax, qword ptr [rbx+88]
mov qword ptr [rbx+88], rax
mulx r11, rax, qword ptr [r12+96]
adox rax, r9
adcx rax, qword ptr [rbx+96]
mov qword ptr [rbx+96], rax
mulx r9, rax, qword ptr [r12+104]
adox rax, r11
adcx rax, qword ptr [rbx+104]
mov qword ptr [rbx+104], rax
mulx r11, rax, qword ptr [r12+112]
adox rax, r9
adcx rax, qword ptr [rbx+112]
mov qword ptr [rbx+112], rax
mulx r9, rax, qword ptr [r12+120]
adox rax, r11
adcx rax, qword ptr [rbx+120]
mov qword ptr [rbx+120], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
add qword ptr [rbx+128], rax
adc qword ptr [rbx+136], 0
jnc .Lgjbin_sq16_redc_next
lea rsi, [rbx+144]
.Lgjbin_sq16_redc_prop:
adc qword ptr [rsi], 0
jnc .Lgjbin_sq16_redc_next
lea rsi, [rsi+8]
jmp .Lgjbin_sq16_redc_prop
.Lgjbin_sq16_redc_next:
add rbx, 8
dec r8d
jnz .Lgjbin_sq16_redc
mov rax, qword ptr [rsp+256]
test rax, rax
jne .Lgjbin_sq16_sub
mov ecx, 15
.Lgjbin_sq16_cmp:
mov rax, qword ptr [rsp+128+rcx*8]
mov rdx, qword ptr [r12+rcx*8]
cmp rax, rdx
ja .Lgjbin_sq16_sub
jb .Lgjbin_sq16_done
dec ecx
jns .Lgjbin_sq16_cmp
.Lgjbin_sq16_sub:
clc
mov ecx, 16
lea rdi, [rsp+128]
mov rsi, r12
.Lgjbin_sq16_subloop:
mov rax, qword ptr [rdi]
sbb rax, qword ptr [rsi]
mov qword ptr [rdi], rax
lea rdi, [rdi+8]
lea rsi, [rsi+8]
dec ecx
jnz .Lgjbin_sq16_subloop
.Lgjbin_sq16_done:
xor ecx, ecx
lea rdi, [rsp+128]
.Lgjbin_sq16_copy:
mov rax, qword ptr [rdi+rcx*8]
mov qword ptr [r15+rcx*8], rax
inc rcx
cmp rcx, 16
jb .Lgjbin_sq16_copy
add rsp, 272
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
.p2align 4
.weak gjbin_montsqr32u
gjbin_montsqr32u:
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
sub rsp, 528
mov r12, rcx
mov r13, rdx
mov r14, r8
mov r15, r9
xor edi, edi
mov qword ptr [rsp], 0
mov qword ptr [rsp+504], 0
mov qword ptr [rsp+512], 0
mov qword ptr [rsp+520], 0
mov rdx, qword ptr [r14+0]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+8]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+8], rax
mulx r9, rax, qword ptr [r14+16]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+16], rax
mulx r11, rax, qword ptr [r14+24]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r14+32]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r14+40]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r14+48]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+48], rax
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r14+64]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+64], rax
mulx r11, rax, qword ptr [r14+72]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+80]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+128]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+136]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+144]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+152]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+160]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+168]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+176]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, rdi
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, rdi
mov qword ptr [rsp+248], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+256], rax
mov rdx, qword ptr [r14+8]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+16]
adox rax, r9
adcx rax, qword ptr [rsp+24]
mov qword ptr [rsp+24], rax
mulx r9, rax, qword ptr [r14+24]
adox rax, r11
adcx rax, qword ptr [rsp+32]
mov qword ptr [rsp+32], rax
mulx r11, rax, qword ptr [r14+32]
adox rax, r9
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r14+40]
adox rax, r11
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r11, rax, qword ptr [r14+48]
adox rax, r9
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r14+56]
adox rax, r11
adcx rax, qword ptr [rsp+64]
mov qword ptr [rsp+64], rax
mulx r11, rax, qword ptr [r14+64]
adox rax, r9
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+72]
adox rax, r11
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r14+80]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+88]
adox rax, r11
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+128]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+136]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+144]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+152]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+160]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+168]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+176]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+184]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+264], rax
mov rdx, qword ptr [r14+16]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+24]
adox rax, r9
adcx rax, qword ptr [rsp+40]
mov qword ptr [rsp+40], rax
mulx r9, rax, qword ptr [r14+32]
adox rax, r11
adcx rax, qword ptr [rsp+48]
mov qword ptr [rsp+48], rax
mulx r11, rax, qword ptr [r14+40]
adox rax, r9
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r14+48]
adox rax, r11
adcx rax, qword ptr [rsp+64]
mov qword ptr [rsp+64], rax
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+64]
adox rax, r11
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r14+72]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+80]
adox rax, r11
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+128]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+136]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+144]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+152]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+160]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+168]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+176]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+272], rax
mov rdx, qword ptr [r14+24]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+32]
adox rax, r9
adcx rax, qword ptr [rsp+56]
mov qword ptr [rsp+56], rax
mulx r9, rax, qword ptr [r14+40]
adox rax, r11
adcx rax, qword ptr [rsp+64]
mov qword ptr [rsp+64], rax
mulx r11, rax, qword ptr [r14+48]
adox rax, r9
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+56]
adox rax, r11
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r14+64]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+72]
adox rax, r11
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+80]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+88]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+128]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+136]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+144]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+152]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+160]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+168]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+176]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+184]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+280], rax
mov rdx, qword ptr [r14+32]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+40]
adox rax, r9
adcx rax, qword ptr [rsp+72]
mov qword ptr [rsp+72], rax
mulx r9, rax, qword ptr [r14+48]
adox rax, r11
adcx rax, qword ptr [rsp+80]
mov qword ptr [rsp+80], rax
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+64]
adox rax, r11
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+72]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+80]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+128]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+136]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+144]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+152]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+160]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+168]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+176]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+288], rax
mov rdx, qword ptr [r14+40]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+48]
adox rax, r9
adcx rax, qword ptr [rsp+88]
mov qword ptr [rsp+88], rax
mulx r9, rax, qword ptr [r14+56]
adox rax, r11
adcx rax, qword ptr [rsp+96]
mov qword ptr [rsp+96], rax
mulx r11, rax, qword ptr [r14+64]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+72]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+80]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+88]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+128]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+136]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+144]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+152]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+160]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+168]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+176]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+184]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+296], rax
mov rdx, qword ptr [r14+48]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+56]
adox rax, r9
adcx rax, qword ptr [rsp+104]
mov qword ptr [rsp+104], rax
mulx r9, rax, qword ptr [r14+64]
adox rax, r11
adcx rax, qword ptr [rsp+112]
mov qword ptr [rsp+112], rax
mulx r11, rax, qword ptr [r14+72]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+80]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+128]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+136]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+144]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+152]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+160]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+168]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+176]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+304], rax
mov rdx, qword ptr [r14+56]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+64]
adox rax, r9
adcx rax, qword ptr [rsp+120]
mov qword ptr [rsp+120], rax
mulx r9, rax, qword ptr [r14+72]
adox rax, r11
adcx rax, qword ptr [rsp+128]
mov qword ptr [rsp+128], rax
mulx r11, rax, qword ptr [r14+80]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+88]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+128]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+136]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+144]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+152]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+160]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+168]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+176]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+184]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+312], rax
mov rdx, qword ptr [r14+64]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+72]
adox rax, r9
adcx rax, qword ptr [rsp+136]
mov qword ptr [rsp+136], rax
mulx r9, rax, qword ptr [r14+80]
adox rax, r11
adcx rax, qword ptr [rsp+144]
mov qword ptr [rsp+144], rax
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+128]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+136]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+144]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+152]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+160]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+168]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+176]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+320], rax
mov rdx, qword ptr [r14+72]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+80]
adox rax, r9
adcx rax, qword ptr [rsp+152]
mov qword ptr [rsp+152], rax
mulx r9, rax, qword ptr [r14+88]
adox rax, r11
adcx rax, qword ptr [rsp+160]
mov qword ptr [rsp+160], rax
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+128]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+136]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+144]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+152]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+160]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+168]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+176]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+184]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+320]
mov qword ptr [rsp+320], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+328], rax
mov rdx, qword ptr [r14+80]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+88]
adox rax, r9
adcx rax, qword ptr [rsp+168]
mov qword ptr [rsp+168], rax
mulx r9, rax, qword ptr [r14+96]
adox rax, r11
adcx rax, qword ptr [rsp+176]
mov qword ptr [rsp+176], rax
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+128]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+136]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+144]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+152]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+160]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+168]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+176]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+320]
mov qword ptr [rsp+320], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+328]
mov qword ptr [rsp+328], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+336], rax
mov rdx, qword ptr [r14+88]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+96]
adox rax, r9
adcx rax, qword ptr [rsp+184]
mov qword ptr [rsp+184], rax
mulx r9, rax, qword ptr [r14+104]
adox rax, r11
adcx rax, qword ptr [rsp+192]
mov qword ptr [rsp+192], rax
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+128]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+136]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+144]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+152]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+160]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+168]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+176]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+184]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+320]
mov qword ptr [rsp+320], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+328]
mov qword ptr [rsp+328], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+336]
mov qword ptr [rsp+336], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+344], rax
mov rdx, qword ptr [r14+96]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+104]
adox rax, r9
adcx rax, qword ptr [rsp+200]
mov qword ptr [rsp+200], rax
mulx r9, rax, qword ptr [r14+112]
adox rax, r11
adcx rax, qword ptr [rsp+208]
mov qword ptr [rsp+208], rax
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+128]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+136]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+144]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+152]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+160]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+168]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+176]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+320]
mov qword ptr [rsp+320], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+328]
mov qword ptr [rsp+328], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+336]
mov qword ptr [rsp+336], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+344]
mov qword ptr [rsp+344], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+352], rax
mov rdx, qword ptr [r14+104]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+112]
adox rax, r9
adcx rax, qword ptr [rsp+216]
mov qword ptr [rsp+216], rax
mulx r9, rax, qword ptr [r14+120]
adox rax, r11
adcx rax, qword ptr [rsp+224]
mov qword ptr [rsp+224], rax
mulx r11, rax, qword ptr [r14+128]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+136]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+144]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+152]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+160]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+168]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+176]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+184]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+320]
mov qword ptr [rsp+320], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+328]
mov qword ptr [rsp+328], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+336]
mov qword ptr [rsp+336], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+344]
mov qword ptr [rsp+344], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+352]
mov qword ptr [rsp+352], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+360], rax
mov rdx, qword ptr [r14+112]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+120]
adox rax, r9
adcx rax, qword ptr [rsp+232]
mov qword ptr [rsp+232], rax
mulx r9, rax, qword ptr [r14+128]
adox rax, r11
adcx rax, qword ptr [rsp+240]
mov qword ptr [rsp+240], rax
mulx r11, rax, qword ptr [r14+136]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+144]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+152]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+160]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+168]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+176]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+320]
mov qword ptr [rsp+320], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+328]
mov qword ptr [rsp+328], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+336]
mov qword ptr [rsp+336], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+344]
mov qword ptr [rsp+344], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+352]
mov qword ptr [rsp+352], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+360]
mov qword ptr [rsp+360], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+368], rax
mov rdx, qword ptr [r14+120]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+128]
adox rax, r9
adcx rax, qword ptr [rsp+248]
mov qword ptr [rsp+248], rax
mulx r9, rax, qword ptr [r14+136]
adox rax, r11
adcx rax, qword ptr [rsp+256]
mov qword ptr [rsp+256], rax
mulx r11, rax, qword ptr [r14+144]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+152]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+160]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+168]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+176]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+184]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+320]
mov qword ptr [rsp+320], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+328]
mov qword ptr [rsp+328], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+336]
mov qword ptr [rsp+336], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+344]
mov qword ptr [rsp+344], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+352]
mov qword ptr [rsp+352], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+360]
mov qword ptr [rsp+360], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+368]
mov qword ptr [rsp+368], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+376], rax
mov rdx, qword ptr [r14+128]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+136]
adox rax, r9
adcx rax, qword ptr [rsp+264]
mov qword ptr [rsp+264], rax
mulx r9, rax, qword ptr [r14+144]
adox rax, r11
adcx rax, qword ptr [rsp+272]
mov qword ptr [rsp+272], rax
mulx r11, rax, qword ptr [r14+152]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+160]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+168]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+176]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, qword ptr [rsp+320]
mov qword ptr [rsp+320], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+328]
mov qword ptr [rsp+328], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+336]
mov qword ptr [rsp+336], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+344]
mov qword ptr [rsp+344], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+352]
mov qword ptr [rsp+352], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+360]
mov qword ptr [rsp+360], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+368]
mov qword ptr [rsp+368], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+376]
mov qword ptr [rsp+376], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+384], rax
mov rdx, qword ptr [r14+136]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+144]
adox rax, r9
adcx rax, qword ptr [rsp+280]
mov qword ptr [rsp+280], rax
mulx r9, rax, qword ptr [r14+152]
adox rax, r11
adcx rax, qword ptr [rsp+288]
mov qword ptr [rsp+288], rax
mulx r11, rax, qword ptr [r14+160]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+168]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mulx r11, rax, qword ptr [r14+176]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mulx r9, rax, qword ptr [r14+184]
adox rax, r11
adcx rax, qword ptr [rsp+320]
mov qword ptr [rsp+320], rax
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+328]
mov qword ptr [rsp+328], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+336]
mov qword ptr [rsp+336], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+344]
mov qword ptr [rsp+344], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+352]
mov qword ptr [rsp+352], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+360]
mov qword ptr [rsp+360], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+368]
mov qword ptr [rsp+368], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+376]
mov qword ptr [rsp+376], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+384]
mov qword ptr [rsp+384], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+392], rax
mov rdx, qword ptr [r14+144]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+152]
adox rax, r9
adcx rax, qword ptr [rsp+296]
mov qword ptr [rsp+296], rax
mulx r9, rax, qword ptr [r14+160]
adox rax, r11
adcx rax, qword ptr [rsp+304]
mov qword ptr [rsp+304], rax
mulx r11, rax, qword ptr [r14+168]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mulx r9, rax, qword ptr [r14+176]
adox rax, r11
adcx rax, qword ptr [rsp+320]
mov qword ptr [rsp+320], rax
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, qword ptr [rsp+328]
mov qword ptr [rsp+328], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, qword ptr [rsp+336]
mov qword ptr [rsp+336], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+344]
mov qword ptr [rsp+344], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+352]
mov qword ptr [rsp+352], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+360]
mov qword ptr [rsp+360], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+368]
mov qword ptr [rsp+368], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+376]
mov qword ptr [rsp+376], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+384]
mov qword ptr [rsp+384], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+392]
mov qword ptr [rsp+392], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+400], rax
mov rdx, qword ptr [r14+152]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+160]
adox rax, r9
adcx rax, qword ptr [rsp+312]
mov qword ptr [rsp+312], rax
mulx r9, rax, qword ptr [r14+168]
adox rax, r11
adcx rax, qword ptr [rsp+320]
mov qword ptr [rsp+320], rax
mulx r11, rax, qword ptr [r14+176]
adox rax, r9
adcx rax, qword ptr [rsp+328]
mov qword ptr [rsp+328], rax
mulx r9, rax, qword ptr [r14+184]
adox rax, r11
adcx rax, qword ptr [rsp+336]
mov qword ptr [rsp+336], rax
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+344]
mov qword ptr [rsp+344], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+352]
mov qword ptr [rsp+352], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+360]
mov qword ptr [rsp+360], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+368]
mov qword ptr [rsp+368], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+376]
mov qword ptr [rsp+376], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+384]
mov qword ptr [rsp+384], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+392]
mov qword ptr [rsp+392], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+400]
mov qword ptr [rsp+400], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+408], rax
mov rdx, qword ptr [r14+160]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+168]
adox rax, r9
adcx rax, qword ptr [rsp+328]
mov qword ptr [rsp+328], rax
mulx r9, rax, qword ptr [r14+176]
adox rax, r11
adcx rax, qword ptr [rsp+336]
mov qword ptr [rsp+336], rax
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, qword ptr [rsp+344]
mov qword ptr [rsp+344], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, qword ptr [rsp+352]
mov qword ptr [rsp+352], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+360]
mov qword ptr [rsp+360], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+368]
mov qword ptr [rsp+368], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+376]
mov qword ptr [rsp+376], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+384]
mov qword ptr [rsp+384], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+392]
mov qword ptr [rsp+392], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+400]
mov qword ptr [rsp+400], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+408]
mov qword ptr [rsp+408], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+416], rax
mov rdx, qword ptr [r14+168]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+176]
adox rax, r9
adcx rax, qword ptr [rsp+344]
mov qword ptr [rsp+344], rax
mulx r9, rax, qword ptr [r14+184]
adox rax, r11
adcx rax, qword ptr [rsp+352]
mov qword ptr [rsp+352], rax
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+360]
mov qword ptr [rsp+360], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+368]
mov qword ptr [rsp+368], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+376]
mov qword ptr [rsp+376], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+384]
mov qword ptr [rsp+384], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+392]
mov qword ptr [rsp+392], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+400]
mov qword ptr [rsp+400], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+408]
mov qword ptr [rsp+408], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+416]
mov qword ptr [rsp+416], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+424], rax
mov rdx, qword ptr [r14+176]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+184]
adox rax, r9
adcx rax, qword ptr [rsp+360]
mov qword ptr [rsp+360], rax
mulx r9, rax, qword ptr [r14+192]
adox rax, r11
adcx rax, qword ptr [rsp+368]
mov qword ptr [rsp+368], rax
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+376]
mov qword ptr [rsp+376], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+384]
mov qword ptr [rsp+384], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+392]
mov qword ptr [rsp+392], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+400]
mov qword ptr [rsp+400], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+408]
mov qword ptr [rsp+408], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+416]
mov qword ptr [rsp+416], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+424]
mov qword ptr [rsp+424], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+432], rax
mov rdx, qword ptr [r14+184]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+192]
adox rax, r9
adcx rax, qword ptr [rsp+376]
mov qword ptr [rsp+376], rax
mulx r9, rax, qword ptr [r14+200]
adox rax, r11
adcx rax, qword ptr [rsp+384]
mov qword ptr [rsp+384], rax
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+392]
mov qword ptr [rsp+392], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+400]
mov qword ptr [rsp+400], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+408]
mov qword ptr [rsp+408], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+416]
mov qword ptr [rsp+416], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+424]
mov qword ptr [rsp+424], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+432]
mov qword ptr [rsp+432], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+440], rax
mov rdx, qword ptr [r14+192]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+200]
adox rax, r9
adcx rax, qword ptr [rsp+392]
mov qword ptr [rsp+392], rax
mulx r9, rax, qword ptr [r14+208]
adox rax, r11
adcx rax, qword ptr [rsp+400]
mov qword ptr [rsp+400], rax
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+408]
mov qword ptr [rsp+408], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+416]
mov qword ptr [rsp+416], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+424]
mov qword ptr [rsp+424], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+432]
mov qword ptr [rsp+432], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+440]
mov qword ptr [rsp+440], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+448], rax
mov rdx, qword ptr [r14+200]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+208]
adox rax, r9
adcx rax, qword ptr [rsp+408]
mov qword ptr [rsp+408], rax
mulx r9, rax, qword ptr [r14+216]
adox rax, r11
adcx rax, qword ptr [rsp+416]
mov qword ptr [rsp+416], rax
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+424]
mov qword ptr [rsp+424], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+432]
mov qword ptr [rsp+432], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+440]
mov qword ptr [rsp+440], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+448]
mov qword ptr [rsp+448], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+456], rax
mov rdx, qword ptr [r14+208]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+216]
adox rax, r9
adcx rax, qword ptr [rsp+424]
mov qword ptr [rsp+424], rax
mulx r9, rax, qword ptr [r14+224]
adox rax, r11
adcx rax, qword ptr [rsp+432]
mov qword ptr [rsp+432], rax
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+440]
mov qword ptr [rsp+440], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+448]
mov qword ptr [rsp+448], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+456]
mov qword ptr [rsp+456], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+464], rax
mov rdx, qword ptr [r14+216]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+224]
adox rax, r9
adcx rax, qword ptr [rsp+440]
mov qword ptr [rsp+440], rax
mulx r9, rax, qword ptr [r14+232]
adox rax, r11
adcx rax, qword ptr [rsp+448]
mov qword ptr [rsp+448], rax
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+456]
mov qword ptr [rsp+456], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+464]
mov qword ptr [rsp+464], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+472], rax
mov rdx, qword ptr [r14+224]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+232]
adox rax, r9
adcx rax, qword ptr [rsp+456]
mov qword ptr [rsp+456], rax
mulx r9, rax, qword ptr [r14+240]
adox rax, r11
adcx rax, qword ptr [rsp+464]
mov qword ptr [rsp+464], rax
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+472]
mov qword ptr [rsp+472], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+480], rax
mov rdx, qword ptr [r14+232]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+240]
adox rax, r9
adcx rax, qword ptr [rsp+472]
mov qword ptr [rsp+472], rax
mulx r9, rax, qword ptr [r14+248]
adox rax, r11
adcx rax, qword ptr [rsp+480]
mov qword ptr [rsp+480], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+488], rax
mov rdx, qword ptr [r14+240]
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r14+248]
adox rax, r9
adcx rax, qword ptr [rsp+488]
mov qword ptr [rsp+488], rax
mov rax, r11
adcx rax, rdi
adox rax, rdi
mov qword ptr [rsp+496], rax
clc
mov rax, qword ptr [rsp+0]
mov rbx, qword ptr [rsp+8]
mov rcx, qword ptr [rsp+16]
mov rdx, qword ptr [rsp+24]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+0], rax
mov qword ptr [rsp+8], rbx
mov qword ptr [rsp+16], rcx
mov qword ptr [rsp+24], rdx
mov rax, qword ptr [rsp+32]
mov rbx, qword ptr [rsp+40]
mov rcx, qword ptr [rsp+48]
mov rdx, qword ptr [rsp+56]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+32], rax
mov qword ptr [rsp+40], rbx
mov qword ptr [rsp+48], rcx
mov qword ptr [rsp+56], rdx
mov rax, qword ptr [rsp+64]
mov rbx, qword ptr [rsp+72]
mov rcx, qword ptr [rsp+80]
mov rdx, qword ptr [rsp+88]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+64], rax
mov qword ptr [rsp+72], rbx
mov qword ptr [rsp+80], rcx
mov qword ptr [rsp+88], rdx
mov rax, qword ptr [rsp+96]
mov rbx, qword ptr [rsp+104]
mov rcx, qword ptr [rsp+112]
mov rdx, qword ptr [rsp+120]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+96], rax
mov qword ptr [rsp+104], rbx
mov qword ptr [rsp+112], rcx
mov qword ptr [rsp+120], rdx
mov rax, qword ptr [rsp+128]
mov rbx, qword ptr [rsp+136]
mov rcx, qword ptr [rsp+144]
mov rdx, qword ptr [rsp+152]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+128], rax
mov qword ptr [rsp+136], rbx
mov qword ptr [rsp+144], rcx
mov qword ptr [rsp+152], rdx
mov rax, qword ptr [rsp+160]
mov rbx, qword ptr [rsp+168]
mov rcx, qword ptr [rsp+176]
mov rdx, qword ptr [rsp+184]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+160], rax
mov qword ptr [rsp+168], rbx
mov qword ptr [rsp+176], rcx
mov qword ptr [rsp+184], rdx
mov rax, qword ptr [rsp+192]
mov rbx, qword ptr [rsp+200]
mov rcx, qword ptr [rsp+208]
mov rdx, qword ptr [rsp+216]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+192], rax
mov qword ptr [rsp+200], rbx
mov qword ptr [rsp+208], rcx
mov qword ptr [rsp+216], rdx
mov rax, qword ptr [rsp+224]
mov rbx, qword ptr [rsp+232]
mov rcx, qword ptr [rsp+240]
mov rdx, qword ptr [rsp+248]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+224], rax
mov qword ptr [rsp+232], rbx
mov qword ptr [rsp+240], rcx
mov qword ptr [rsp+248], rdx
mov rax, qword ptr [rsp+256]
mov rbx, qword ptr [rsp+264]
mov rcx, qword ptr [rsp+272]
mov rdx, qword ptr [rsp+280]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+256], rax
mov qword ptr [rsp+264], rbx
mov qword ptr [rsp+272], rcx
mov qword ptr [rsp+280], rdx
mov rax, qword ptr [rsp+288]
mov rbx, qword ptr [rsp+296]
mov rcx, qword ptr [rsp+304]
mov rdx, qword ptr [rsp+312]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+288], rax
mov qword ptr [rsp+296], rbx
mov qword ptr [rsp+304], rcx
mov qword ptr [rsp+312], rdx
mov rax, qword ptr [rsp+320]
mov rbx, qword ptr [rsp+328]
mov rcx, qword ptr [rsp+336]
mov rdx, qword ptr [rsp+344]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+320], rax
mov qword ptr [rsp+328], rbx
mov qword ptr [rsp+336], rcx
mov qword ptr [rsp+344], rdx
mov rax, qword ptr [rsp+352]
mov rbx, qword ptr [rsp+360]
mov rcx, qword ptr [rsp+368]
mov rdx, qword ptr [rsp+376]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+352], rax
mov qword ptr [rsp+360], rbx
mov qword ptr [rsp+368], rcx
mov qword ptr [rsp+376], rdx
mov rax, qword ptr [rsp+384]
mov rbx, qword ptr [rsp+392]
mov rcx, qword ptr [rsp+400]
mov rdx, qword ptr [rsp+408]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+384], rax
mov qword ptr [rsp+392], rbx
mov qword ptr [rsp+400], rcx
mov qword ptr [rsp+408], rdx
mov rax, qword ptr [rsp+416]
mov rbx, qword ptr [rsp+424]
mov rcx, qword ptr [rsp+432]
mov rdx, qword ptr [rsp+440]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+416], rax
mov qword ptr [rsp+424], rbx
mov qword ptr [rsp+432], rcx
mov qword ptr [rsp+440], rdx
mov rax, qword ptr [rsp+448]
mov rbx, qword ptr [rsp+456]
mov rcx, qword ptr [rsp+464]
mov rdx, qword ptr [rsp+472]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+448], rax
mov qword ptr [rsp+456], rbx
mov qword ptr [rsp+464], rcx
mov qword ptr [rsp+472], rdx
mov rax, qword ptr [rsp+480]
mov rbx, qword ptr [rsp+488]
mov rcx, qword ptr [rsp+496]
mov rdx, qword ptr [rsp+504]
adc rax, rax
adc rbx, rbx
adc rcx, rcx
adc rdx, rdx
mov qword ptr [rsp+480], rax
mov qword ptr [rsp+488], rbx
mov qword ptr [rsp+496], rcx
mov qword ptr [rsp+504], rdx
adc qword ptr [rsp+512], 0
mov rbx, rsp
mov r10, r14
mov esi, 32
clc
mov rdx, qword ptr [r14+0]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+0]
adc rcx, rax
mov qword ptr [rsp+0], rcx
mov rcx, qword ptr [rsp+8]
adc rcx, r11
mov qword ptr [rsp+8], rcx
mov rdx, qword ptr [r14+8]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+16]
adc rcx, rax
mov qword ptr [rsp+16], rcx
mov rcx, qword ptr [rsp+24]
adc rcx, r11
mov qword ptr [rsp+24], rcx
mov rdx, qword ptr [r14+16]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+32]
adc rcx, rax
mov qword ptr [rsp+32], rcx
mov rcx, qword ptr [rsp+40]
adc rcx, r11
mov qword ptr [rsp+40], rcx
mov rdx, qword ptr [r14+24]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+48]
adc rcx, rax
mov qword ptr [rsp+48], rcx
mov rcx, qword ptr [rsp+56]
adc rcx, r11
mov qword ptr [rsp+56], rcx
mov rdx, qword ptr [r14+32]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+64]
adc rcx, rax
mov qword ptr [rsp+64], rcx
mov rcx, qword ptr [rsp+72]
adc rcx, r11
mov qword ptr [rsp+72], rcx
mov rdx, qword ptr [r14+40]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+80]
adc rcx, rax
mov qword ptr [rsp+80], rcx
mov rcx, qword ptr [rsp+88]
adc rcx, r11
mov qword ptr [rsp+88], rcx
mov rdx, qword ptr [r14+48]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+96]
adc rcx, rax
mov qword ptr [rsp+96], rcx
mov rcx, qword ptr [rsp+104]
adc rcx, r11
mov qword ptr [rsp+104], rcx
mov rdx, qword ptr [r14+56]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+112]
adc rcx, rax
mov qword ptr [rsp+112], rcx
mov rcx, qword ptr [rsp+120]
adc rcx, r11
mov qword ptr [rsp+120], rcx
mov rdx, qword ptr [r14+64]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+128]
adc rcx, rax
mov qword ptr [rsp+128], rcx
mov rcx, qword ptr [rsp+136]
adc rcx, r11
mov qword ptr [rsp+136], rcx
mov rdx, qword ptr [r14+72]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+144]
adc rcx, rax
mov qword ptr [rsp+144], rcx
mov rcx, qword ptr [rsp+152]
adc rcx, r11
mov qword ptr [rsp+152], rcx
mov rdx, qword ptr [r14+80]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+160]
adc rcx, rax
mov qword ptr [rsp+160], rcx
mov rcx, qword ptr [rsp+168]
adc rcx, r11
mov qword ptr [rsp+168], rcx
mov rdx, qword ptr [r14+88]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+176]
adc rcx, rax
mov qword ptr [rsp+176], rcx
mov rcx, qword ptr [rsp+184]
adc rcx, r11
mov qword ptr [rsp+184], rcx
mov rdx, qword ptr [r14+96]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+192]
adc rcx, rax
mov qword ptr [rsp+192], rcx
mov rcx, qword ptr [rsp+200]
adc rcx, r11
mov qword ptr [rsp+200], rcx
mov rdx, qword ptr [r14+104]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+208]
adc rcx, rax
mov qword ptr [rsp+208], rcx
mov rcx, qword ptr [rsp+216]
adc rcx, r11
mov qword ptr [rsp+216], rcx
mov rdx, qword ptr [r14+112]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+224]
adc rcx, rax
mov qword ptr [rsp+224], rcx
mov rcx, qword ptr [rsp+232]
adc rcx, r11
mov qword ptr [rsp+232], rcx
mov rdx, qword ptr [r14+120]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+240]
adc rcx, rax
mov qword ptr [rsp+240], rcx
mov rcx, qword ptr [rsp+248]
adc rcx, r11
mov qword ptr [rsp+248], rcx
mov rdx, qword ptr [r14+128]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+256]
adc rcx, rax
mov qword ptr [rsp+256], rcx
mov rcx, qword ptr [rsp+264]
adc rcx, r11
mov qword ptr [rsp+264], rcx
mov rdx, qword ptr [r14+136]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+272]
adc rcx, rax
mov qword ptr [rsp+272], rcx
mov rcx, qword ptr [rsp+280]
adc rcx, r11
mov qword ptr [rsp+280], rcx
mov rdx, qword ptr [r14+144]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+288]
adc rcx, rax
mov qword ptr [rsp+288], rcx
mov rcx, qword ptr [rsp+296]
adc rcx, r11
mov qword ptr [rsp+296], rcx
mov rdx, qword ptr [r14+152]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+304]
adc rcx, rax
mov qword ptr [rsp+304], rcx
mov rcx, qword ptr [rsp+312]
adc rcx, r11
mov qword ptr [rsp+312], rcx
mov rdx, qword ptr [r14+160]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+320]
adc rcx, rax
mov qword ptr [rsp+320], rcx
mov rcx, qword ptr [rsp+328]
adc rcx, r11
mov qword ptr [rsp+328], rcx
mov rdx, qword ptr [r14+168]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+336]
adc rcx, rax
mov qword ptr [rsp+336], rcx
mov rcx, qword ptr [rsp+344]
adc rcx, r11
mov qword ptr [rsp+344], rcx
mov rdx, qword ptr [r14+176]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+352]
adc rcx, rax
mov qword ptr [rsp+352], rcx
mov rcx, qword ptr [rsp+360]
adc rcx, r11
mov qword ptr [rsp+360], rcx
mov rdx, qword ptr [r14+184]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+368]
adc rcx, rax
mov qword ptr [rsp+368], rcx
mov rcx, qword ptr [rsp+376]
adc rcx, r11
mov qword ptr [rsp+376], rcx
mov rdx, qword ptr [r14+192]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+384]
adc rcx, rax
mov qword ptr [rsp+384], rcx
mov rcx, qword ptr [rsp+392]
adc rcx, r11
mov qword ptr [rsp+392], rcx
mov rdx, qword ptr [r14+200]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+400]
adc rcx, rax
mov qword ptr [rsp+400], rcx
mov rcx, qword ptr [rsp+408]
adc rcx, r11
mov qword ptr [rsp+408], rcx
mov rdx, qword ptr [r14+208]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+416]
adc rcx, rax
mov qword ptr [rsp+416], rcx
mov rcx, qword ptr [rsp+424]
adc rcx, r11
mov qword ptr [rsp+424], rcx
mov rdx, qword ptr [r14+216]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+432]
adc rcx, rax
mov qword ptr [rsp+432], rcx
mov rcx, qword ptr [rsp+440]
adc rcx, r11
mov qword ptr [rsp+440], rcx
mov rdx, qword ptr [r14+224]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+448]
adc rcx, rax
mov qword ptr [rsp+448], rcx
mov rcx, qword ptr [rsp+456]
adc rcx, r11
mov qword ptr [rsp+456], rcx
mov rdx, qword ptr [r14+232]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+464]
adc rcx, rax
mov qword ptr [rsp+464], rcx
mov rcx, qword ptr [rsp+472]
adc rcx, r11
mov qword ptr [rsp+472], rcx
mov rdx, qword ptr [r14+240]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+480]
adc rcx, rax
mov qword ptr [rsp+480], rcx
mov rcx, qword ptr [rsp+488]
adc rcx, r11
mov qword ptr [rsp+488], rcx
mov rdx, qword ptr [r14+248]
mulx r11, rax, rdx
mov rcx, qword ptr [rsp+496]
adc rcx, rax
mov qword ptr [rsp+496], rcx
mov rcx, qword ptr [rsp+504]
adc rcx, r11
mov qword ptr [rsp+504], rcx
adc qword ptr [rsp+512], 0
mov rbx, rsp
mov r8d, 32
.Lgjbin_sq32_redc:
mov rdx, qword ptr [rbx]
imul rdx, r13
xor eax, eax
xor r9d, r9d
mulx r11, rax, qword ptr [r12+0]
adox rax, r9
adcx rax, qword ptr [rbx+0]
mulx r9, rax, qword ptr [r12+8]
adox rax, r11
adcx rax, qword ptr [rbx+8]
mov qword ptr [rbx+8], rax
mulx r11, rax, qword ptr [r12+16]
adox rax, r9
adcx rax, qword ptr [rbx+16]
mov qword ptr [rbx+16], rax
mulx r9, rax, qword ptr [r12+24]
adox rax, r11
adcx rax, qword ptr [rbx+24]
mov qword ptr [rbx+24], rax
mulx r11, rax, qword ptr [r12+32]
adox rax, r9
adcx rax, qword ptr [rbx+32]
mov qword ptr [rbx+32], rax
mulx r9, rax, qword ptr [r12+40]
adox rax, r11
adcx rax, qword ptr [rbx+40]
mov qword ptr [rbx+40], rax
mulx r11, rax, qword ptr [r12+48]
adox rax, r9
adcx rax, qword ptr [rbx+48]
mov qword ptr [rbx+48], rax
mulx r9, rax, qword ptr [r12+56]
adox rax, r11
adcx rax, qword ptr [rbx+56]
mov qword ptr [rbx+56], rax
mulx r11, rax, qword ptr [r12+64]
adox rax, r9
adcx rax, qword ptr [rbx+64]
mov qword ptr [rbx+64], rax
mulx r9, rax, qword ptr [r12+72]
adox rax, r11
adcx rax, qword ptr [rbx+72]
mov qword ptr [rbx+72], rax
mulx r11, rax, qword ptr [r12+80]
adox rax, r9
adcx rax, qword ptr [rbx+80]
mov qword ptr [rbx+80], rax
mulx r9, rax, qword ptr [r12+88]
adox rax, r11
adcx rax, qword ptr [rbx+88]
mov qword ptr [rbx+88], rax
mulx r11, rax, qword ptr [r12+96]
adox rax, r9
adcx rax, qword ptr [rbx+96]
mov qword ptr [rbx+96], rax
mulx r9, rax, qword ptr [r12+104]
adox rax, r11
adcx rax, qword ptr [rbx+104]
mov qword ptr [rbx+104], rax
mulx r11, rax, qword ptr [r12+112]
adox rax, r9
adcx rax, qword ptr [rbx+112]
mov qword ptr [rbx+112], rax
mulx r9, rax, qword ptr [r12+120]
adox rax, r11
adcx rax, qword ptr [rbx+120]
mov qword ptr [rbx+120], rax
mulx r11, rax, qword ptr [r12+128]
adox rax, r9
adcx rax, qword ptr [rbx+128]
mov qword ptr [rbx+128], rax
mulx r9, rax, qword ptr [r12+136]
adox rax, r11
adcx rax, qword ptr [rbx+136]
mov qword ptr [rbx+136], rax
mulx r11, rax, qword ptr [r12+144]
adox rax, r9
adcx rax, qword ptr [rbx+144]
mov qword ptr [rbx+144], rax
mulx r9, rax, qword ptr [r12+152]
adox rax, r11
adcx rax, qword ptr [rbx+152]
mov qword ptr [rbx+152], rax
mulx r11, rax, qword ptr [r12+160]
adox rax, r9
adcx rax, qword ptr [rbx+160]
mov qword ptr [rbx+160], rax
mulx r9, rax, qword ptr [r12+168]
adox rax, r11
adcx rax, qword ptr [rbx+168]
mov qword ptr [rbx+168], rax
mulx r11, rax, qword ptr [r12+176]
adox rax, r9
adcx rax, qword ptr [rbx+176]
mov qword ptr [rbx+176], rax
mulx r9, rax, qword ptr [r12+184]
adox rax, r11
adcx rax, qword ptr [rbx+184]
mov qword ptr [rbx+184], rax
mulx r11, rax, qword ptr [r12+192]
adox rax, r9
adcx rax, qword ptr [rbx+192]
mov qword ptr [rbx+192], rax
mulx r9, rax, qword ptr [r12+200]
adox rax, r11
adcx rax, qword ptr [rbx+200]
mov qword ptr [rbx+200], rax
mulx r11, rax, qword ptr [r12+208]
adox rax, r9
adcx rax, qword ptr [rbx+208]
mov qword ptr [rbx+208], rax
mulx r9, rax, qword ptr [r12+216]
adox rax, r11
adcx rax, qword ptr [rbx+216]
mov qword ptr [rbx+216], rax
mulx r11, rax, qword ptr [r12+224]
adox rax, r9
adcx rax, qword ptr [rbx+224]
mov qword ptr [rbx+224], rax
mulx r9, rax, qword ptr [r12+232]
adox rax, r11
adcx rax, qword ptr [rbx+232]
mov qword ptr [rbx+232], rax
mulx r11, rax, qword ptr [r12+240]
adox rax, r9
adcx rax, qword ptr [rbx+240]
mov qword ptr [rbx+240], rax
mulx r9, rax, qword ptr [r12+248]
adox rax, r11
adcx rax, qword ptr [rbx+248]
mov qword ptr [rbx+248], rax
mov rax, r9
adcx rax, rdi
adox rax, rdi
add qword ptr [rbx+256], rax
adc qword ptr [rbx+264], 0
jnc .Lgjbin_sq32_redc_next
lea rsi, [rbx+272]
.Lgjbin_sq32_redc_prop:
adc qword ptr [rsi], 0
jnc .Lgjbin_sq32_redc_next
lea rsi, [rsi+8]
jmp .Lgjbin_sq32_redc_prop
.Lgjbin_sq32_redc_next:
add rbx, 8
dec r8d
jnz .Lgjbin_sq32_redc
mov rax, qword ptr [rsp+512]
test rax, rax
jne .Lgjbin_sq32_sub
mov ecx, 31
.Lgjbin_sq32_cmp:
mov rax, qword ptr [rsp+256+rcx*8]
mov rdx, qword ptr [r12+rcx*8]
cmp rax, rdx
ja .Lgjbin_sq32_sub
jb .Lgjbin_sq32_done
dec ecx
jns .Lgjbin_sq32_cmp
.Lgjbin_sq32_sub:
clc
mov ecx, 32
lea rdi, [rsp+256]
mov rsi, r12
.Lgjbin_sq32_subloop:
mov rax, qword ptr [rdi]
sbb rax, qword ptr [rsi]
mov qword ptr [rdi], rax
lea rdi, [rdi+8]
lea rsi, [rsi+8]
dec ecx
jnz .Lgjbin_sq32_subloop
.Lgjbin_sq32_done:
xor ecx, ecx
lea rdi, [rsp+256]
.Lgjbin_sq32_copy:
mov rax, qword ptr [rdi+rcx*8]
mov qword ptr [r15+rcx*8], rax
inc rcx
cmp rcx, 32
jb .Lgjbin_sq32_copy
add rsp, 528
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
.att_syntax prefix
)XM");
extern "C" void gjbin_montmul4u(const u64 *mod, u64 n0, const u64 *a, const u64 *b, u64 *out);
extern "C" void gjbin_montmul8u(const u64 *mod, u64 n0, const u64 *a, const u64 *b, u64 *out);
extern "C" void gjbin_montmul32u(const u64 *mod, u64 n0, const u64 *a, const u64 *b, u64 *out);
extern "C" void gjbin_montsqr4u(const u64 *mod, u64 n0, const u64 *a, u64 *out);
extern "C" void gjbin_montsqr8u(const u64 *mod, u64 n0, const u64 *a, u64 *out);
extern "C" void gjbin_montsqr16u(const u64 *mod, u64 n0, const u64 *a, u64 *out);
extern "C" void gjbin_montsqr32u(const u64 *mod, u64 n0, const u64 *a, u64 *out);
#endif
// GJBIN_NT_MONT_ASM_END














#endif

// 16 limb (1024-bit) ר�� CIOS��������չ��
template<int N>
inline void montMulCIOS(const MontCtx &ctx, const u64 *a, const u64 *b, u64 *out) {
    u64 t[N + 2];
    const u64 *mod = ctx.mod.data();
    const u64 n0 = ctx.n0inv;
    for (int i = 0; i < N + 2; i++) t[i] = 0;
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

// 16-limb �Գ�ƽ�� + SOS Montgomery Լ�� (a == b ʱʹ��)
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

// 16-limb �Գ�ƽ�� + SOS Montgomery Լ����ʽ������ + ���巭�� + �Խ���ƽ����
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
#if GJ_WIN64_GNU_ASM
    if (gjcpu::hasBmi2() && gjcpu::hasAdx()) {
        if (n == 16) { gjbin_montmul16u(ctx.mod.data(), ctx.n0inv, a, b, out); return; }
        if (n == 4)  { gjbin_montmul4u(ctx.mod.data(), ctx.n0inv, a, b, out); return; }
        if (n == 8)  { gjbin_montmul8u(ctx.mod.data(), ctx.n0inv, a, b, out); return; }
        if (n == 32) { gjbin_montmul32u(ctx.mod.data(), ctx.n0inv, a, b, out); return; }
    }
#endif
    if (n == 16) {
        montMulCIOS<16>(ctx, a, b, out);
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

// �� BigInt ȡ mod n �� limb ���̶�����
inline void toLimbsN(const BigInt &x, u64 *out, int n) {
    for (int i = 0; i < n; i++) out[i] = (size_t)i < x.d.size() ? x.d[(size_t)i] : 0;
}

// 16 limb ר����ƽ�����ԳƳ˷���120+16 mulq��+ ���� REDC��256 mulq��= 392 mulq
inline void montSqr16sos(const MontCtx &ctx, const u64 *a, u64 *out) {
    const int N = 16;
    u64 t[36];
    for (int i = 0; i < 36; i++) t[i] = 0;
    for (int i = 0; i < N; i++) {                       // �����ǣ������Խǣ�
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
    u64 sh = 0;                                         // ����� 2
    for (int i = 0; i < 2 * N; i++) {
        u64 v = t[i];
        t[i] = (v << 1) | sh;
        sh = v >> 63;
    }
    for (int i = 0; i < N; i++) {                       // �ӶԽ��� a[i]^2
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
#if GJ_WIN64_GNU_ASM
    if (gjcpu::hasBmi2() && gjcpu::hasAdx()) {
        const int n = ctx.n;
        if (n == 16) { gjbin_montsqr16u(ctx.mod.data(), ctx.n0inv, a, out); return; }
        if (n == 4)  { gjbin_montsqr4u(ctx.mod.data(), ctx.n0inv, a, out); return; }
        if (n == 8)  { gjbin_montsqr8u(ctx.mod.data(), ctx.n0inv, a, out); return; }
        if (n == 32) { gjbin_montsqr32u(ctx.mod.data(), ctx.n0inv, a, out); return; }
    }
#endif
    if (ctx.n == 16) {
        montSqr16sos(ctx, a, out);
        return;
    }
    montMulRaw(ctx, a, a, out, tmp);
}

// ����ģ��ģ��, ���� Montgomery ���� (���� n)
inline GjVec powModMontVec(const BigInt &base, const BigInt &exp,
                                      const MontCtx &ctx, const BigInt &m) {
    const int n = ctx.n;
    if (exp.isZero()) return ctx.oneM;
    BigInt br = modPos(base, m);
    GjVec scratch((size_t)(2 * n + 8), 0);
    GjVec aM((size_t)n, 0), cur((size_t)n, 0), buf((size_t)n, 0);
    toLimbsN(br, aM.data(), n);
    montMulRaw(ctx, aM.data(), ctx.R2.data(), aM.data(), scratch.data());
    const int W = 6;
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
    const u64 *ew = exp.d.empty() ? nullptr : exp.d.data();
    int ebits = (int)exp.bitLength();
    int i = ebits - 1;
    while (i >= 0) {
        if (!((ew[(size_t)(i >> 6)] >> (i & 63)) & 1ULL)) {
            montSqrRaw(ctx, cur.data(), buf.data(), scratch.data());
            cur.swap(buf);
            i--;
            continue;
        }
        int l = i - (W - 1);
        if (l < 0) l = 0;
        while (!((ew[(size_t)(l >> 6)] >> (l & 63)) & 1ULL)) l++;
        unsigned val = 0;
        for (int k = i; k >= l; k--) val = (val << 1) | (unsigned)((ew[(size_t)(k >> 6)] >> (k & 63)) & 1ULL);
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
        // ͬһģ����������ʱ���� Montgomery Ԥ���㣨mod / n0inv / R / R2����
        // ����ÿ���������� 2^(128n) mod m �Ĵ������
        static thread_local MontCtx cachedCtx;
        static thread_local BigInt cachedM;
        static thread_local bool hasCache = false;
        if (!hasCache || cmpAbs(cachedM, m) != 0) {
            cachedCtx.init(m);
            cachedM = m;
            hasCache = true;
        }
        return powModWithCtx(base, exp, cachedCtx, m);
    }
    // ż��ģ��: ��� 2^k * odd���ֱ���� CRT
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
    // mod 2^k: base/exp; �õ�λ�ضϳ�
    if (k == 0) return rOdd;
    if (k >= 64) {
        // ͨ�ö�����ƽ����, ģ 2^k (ֻ������ k λ)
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
        // CRT: x �� rOdd (mod odd), x �� r2k (mod 2^k)
        BigInt inv, tmp;
        // inv = odd^{-1} mod 2^k
        if (k == 64) {
            u64 od = odd.d.empty() ? 0 : odd.d[0];
            u64 x = 1;
            for (int it = 0; it < 6; it++) x *= 2ULL - od * x;
            inv = BigInt(x);
        } else {
            // ��ţ�ٵ������������; odd Ϊ����
            BigInt modpow2(1ULL); modpow2.shlBitsInPlace((size_t)k);
            // ��: modInverse ��żģ��ݹ�; ��������ţ���� BigInt ��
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
//  �����־��̳߳� (���� for: fn(tid, nt))
// ------------------------------------------------------------
inline bool &inPoolFlag() { static thread_local bool v = false; return v; }

class WorkerPool {
public:
    std::vector<std::thread> ws;
    std::mutex mu;
    std::mutex runMu;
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
        // һ�������̳߳е�, �����ⴴ��ȫ��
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
        std::lock_guard<std::mutex> runLk(runMu);
        int maxw = (int)ws.size() + 1;
        int waves = (total + maxw - 1) / maxw;
        int n = (total + waves - 1) / waves; // ���ȷ�̯�����ⳬ�̹߳�������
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
//  �����ж� / ��������
// ------------------------------------------------------------
inline const std::vector<unsigned> &smallTrialPrimes() {
    static std::vector<unsigned> sp;
    if (sp.empty()) {
        const int LIM = 5000;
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

// ---------- BPSW ǿ Lucas ������n Ϊ������ > С��������Χ�� ----------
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
    int qSign = 1; // Q==-1 ʱ��ǰ Q^k �ķ���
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

// С�����Գ�: �����������ĳ˻� P ѹ��һ�� u64��ÿ��ֻ��һ�� n mod P��
// �ټ�������Ƿ�������һ�������������������ȡģ�������Լ 15-20 �δ���ȡģ��
inline bool hasSmallPrimeFactor(const BigInt &n) {
    const std::vector<unsigned> &sp = smallTrialPrimes();
    // �Գ�ֻ���� 2000������ 2000 ���ϵ��������� nextPrime ��ɸ��ʹ�á�
    size_t iEnd = 1;
    while (iEnd < sp.size() && sp[iEnd] <= 2000u) iEnd++;
    size_t i = 1; // ���� 2������ǰ����ż
    while (i < iEnd) {
        u64 P = 1;
        size_t j = i;
        while (j < iEnd) {
            u64 p = sp[j];
            if (P > (~0ULL) / p) break;
            P *= p;
            j++;
        }
        u64 r = modSmall(n, P);
        for (size_t k = i; k < j; k++) {
            if (r % sp[k] == 0) return true;
        }
        i = j;
    }
    return false;
}

// �� c+2k (k=0..B-1) ��С����ɸ��bad[k]!=0 ��ʾ��С�����ӡ�
inline void sieveSmallPrimeOffsets(const BigInt &c, const std::vector<unsigned> &sp,
                                   int B, unsigned char *bad) {
    std::memset(bad, 0, (size_t)B);
    size_t i = 1; // ���� 2����ѡ��Ϊ����
    while (i < sp.size()) {
        u64 P = 1;
        size_t j = i;
        while (j < sp.size()) {
            u64 p = sp[j];
            if (P > (~0ULL) / p) break;
            P *= p;
            j++;
        }
        u64 r = modSmall(c, P);
        for (size_t k = i; k < j; k++) {
            u64 p = sp[k];
            u64 rp = r % p;
            u64 inv2 = (p + 1) >> 1;
            u64 k0 = ((p - rp) % p) * inv2 % p;
            for (u64 idx = k0; idx < (u64)B; idx += p) bad[(size_t)idx] = 1;
        }
        i = j;
    }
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
    if (hasSmallPrimeFactor(n)) return false;
    BigInt nm1 = subAbs(n, BigInt(1ULL));
    u64 tz = nm1.ctz();
    int s = (int)tz;
    BigInt d = nm1; d.shrBitsInPlace((size_t)s);

    // BPSW��base-2 MR + ǿ Lucas����ף�rounds>24 ʱ�ٲ� rounds-24 �� MR���� GMP ����һ��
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
            // oneM==0 ������; ������ Montgomery ת�� nm1
            GjVec tmp((size_t)(2 * nn + 8), 0), nm((size_t)nn, 0);
            toLimbsN(nm1, nm.data(), nn);
            montMulRaw(ctx, nm.data(), ctx.R2.data(), negOneM.data(), tmp.data());
        }
    }
    int nMR = (int)bases.size();
    // С/�й�ģ���и���: �̳߳�һ�ο��ɷ�Լ 60-85us��Զ���� 256/512/1024 λ���ֿ�����
    if (n.d.size() < 64) {
        for (int i = 0; i < nMR; i++) {
            if (!mrPassOne(ctx, n, d, s, bases[(size_t)i], negOneM)) return false;
        }
        return strongLucasPass(ctx, n);
    }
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
    if (n.d.empty() || (n.d.size() == 1 && n.d[0] < 2)) return BigInt(2ULL);
    BigInt c = addSmall(n, 1);
    if (c.isEven()) c = addSmall(c, 1);
    // ��ѡС��С����������ʱ������ɸ������Ѻ�ѡ��������ɸ������ֱ������ԡ�
    if (c.d.size() <= 1 && c.d[0] <= 5000ULL) {
        while (!isProbablePrime(c, 20)) c = addSmall(c, 2);
        return c;
    }
    const std::vector<unsigned> &sp = smallTrialPrimes();
    const int B = 1024;
    const bool usePar = c.bitLength() >= 768;
    if (!usePar) {
        unsigned char bad[1024];
        for (;;) {
            sieveSmallPrimeOffsets(c, sp, B, bad);
            for (int k = 0; k < B; k++) {
                if (bad[k]) continue;
                BigInt cc = addSmall(c, (u64)(2 * k));
                if (cc.d.size() == 1) {
                    if (isProbablePrime(cc, 20)) return cc;
                    continue;
                }
                BigInt nm1 = subAbs(cc, BigInt(1ULL));
                u64 tz = nm1.ctz();
                int s = (int)tz;
                BigInt d = nm1; d.shrBitsInPlace((size_t)s);
                MontCtx ctx; ctx.init(cc);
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
                if (mrPassOne(ctx, cc, d, s, BigInt(2ULL), negOneM)) {
                    if (strongLucasPass(ctx, cc)) return cc;
                }
            }
            c = addSmall(c, (u64)(2 * B));
        }
    }
    const int CHUNK = 16;
    for (;;) {
        std::vector<unsigned char> bad((size_t)B, 0);
        sieveSmallPrimeOffsets(c, sp, B, bad.data());
        std::vector<BigInt> cand;
        cand.reserve((size_t)B / 4);
        for (int k = 0; k < B; k++) {
            if (!bad[(size_t)k]) cand.push_back(addSmall(c, (u64)(2 * k)));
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
        c = addSmall(c, (u64)(2 * B));
    }
}

// ���ݱ���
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
//  ����ʽ��ֵ  Eval / EvalStr / EvalFrac
// ------------------------------------------------------------
//  Eval("2^100 * 3! - gcd(12,18)")   -> BigInt  (�������������, �������쳣)
//  EvalStr("(2^100 + 1) / 3")        -> string  (С��, Ĭ�� 50 λ, �������� "ERR: ...")
//  EvalFrac("1/3 + 1/6")             -> "1/2"   (����ԭ��, ��������)
//
//  �﷨ (�ɵ͵���):
//    expr    := add
//    add     := mul (('+'|'-') mul)*
//    mul     := unary (('*'|'/'|'%') unary)*
//    unary   := ('+'|'-') unary | power
//    power   := postfix (('^'|'**') unary)?     �ҽ��: 2^3^2 = 2^9
//    postfix := primary ('!' | '!!')*
//    primary := ���� | ����(...) | '(' expr ')'
//  ����: ʮ���Ʋ���λ; 0x ʮ������ / 0b ������ / 0o �˽���; �м�ɲ� '_'
//  ����: gcd lcm pow fac comb isqrt sqrt abs min max mod div powmod isprime digits
//  ����: div ����ض�, % ���������汻����; ȫ�Ƿ����Զ���һΪ ASCII
// ============================================================
namespace expr {

struct Rat {
    BigInt n;
    BigInt d;
};

inline Rat ratInt(BigInt v) {
    Rat r; r.n = std::move(v); r.d = BigInt(1ULL); return r;
}

inline Rat ratMake(BigInt n, BigInt d) {
    if (d.isZero()) throw std::runtime_error("GJBIN Eval: division by zero");
    if (d.neg) { n = negate(n); d = negate(d); }
    if (n.isZero()) return ratInt(BigInt());
    if (d.isOne()) return ratInt(n);
    BigInt g = gcd(n, d);
    if (g.neg) g = negate(g);
    if (!g.isOne()) {
        BigInt q, rr;
        bool nn = n.neg;
        divmodAbs(absVal(n), g, q, rr); q.neg = nn && !q.isZero(); n = q;
        divmodAbs(d, g, q, rr); d = q;
    }
    Rat r; r.n = n; r.d = d; return r;
}

inline Rat ratAdd(const Rat &a, const Rat &b) {
    if (a.d.isOne() && b.d.isOne()) return ratInt(add(a.n, b.n));
    if (a.d == b.d) return ratMake(add(a.n, b.n), a.d);
    return ratMake(add(mul(a.n, b.d), mul(b.n, a.d)), mul(a.d, b.d));
}
inline Rat ratSub(const Rat &a, const Rat &b) {
    if (a.d.isOne() && b.d.isOne()) return ratInt(sub(a.n, b.n));
    if (a.d == b.d) return ratMake(sub(a.n, b.n), a.d);
    return ratMake(sub(mul(a.n, b.d), mul(b.n, a.d)), mul(a.d, b.d));
}
inline void ratAddAssign(Rat &a, const Rat &b) {
    if (a.d.isOne() && b.d.isOne()) {
        if (!a.n.isNeg() && !b.n.isNeg()) { a.n.addAbsInPlace(b.n); return; }
        if (a.n.isNeg() && b.n.isNeg()) { a.n.addAbsInPlace(b.n); a.n.neg = !a.n.isZero(); return; }
    }
    a = ratAdd(a, b);
}
inline void ratSubAssign(Rat &a, const Rat &b) {
    if (a.d.isOne() && b.d.isOne() && !a.n.isNeg() && !b.n.isNeg()) {
        if (cmpAbs(a.n, b.n) >= 0) {
            if (b.n.d.size() == 1 && !b.n.d.empty()) a.n.subSmallAbsInPlace(b.n.d[0]);
            else a.n.subAbsInPlace(b.n);
        } else {
            BigInt t = subAbs(b.n, a.n);
            t.neg = true;
            a.n = std::move(t);
        }
        return;
    }
    a = ratSub(a, b);
}
inline Rat ratMul(const Rat &a, const Rat &b) {
    if (a.d.isOne() && b.d.isOne()) return ratInt(mul(a.n, b.n));
    return ratMake(mul(a.n, b.n), mul(a.d, b.d));
}
inline Rat ratDivv(const Rat &a, const Rat &b) {
    if (b.n.isZero()) throw std::runtime_error("GJBIN Eval: division by zero");
    if (a.d.isOne() && b.d.isOne()) return ratMake(a.n, b.n);
    return ratMake(mul(a.n, b.d), mul(a.d, b.n));
}
inline Rat ratNeg(const Rat &a) { Rat r; r.n = negate(a.n); r.d = a.d; return r; }
inline Rat ratAbs(const Rat &a) { Rat r; r.n = absVal(a.n); r.d = a.d; return r; }
inline bool ratIsInt(const Rat &a) { return a.d.isOne(); }
inline int ratCmp(const Rat &a, const Rat &b) { return cmp(mul(a.n, b.d), mul(b.n, a.d)); }

inline Rat ratMod(const Rat &a, const Rat &b) {
    if (!ratIsInt(a) || !ratIsInt(b)) throw std::runtime_error("GJBIN Eval: % ֻ��������Ч");
    if (b.n.isZero()) throw std::runtime_error("GJBIN Eval: division by zero");
    BigInt q, rr; divmod(a.n, b.n, q, rr);
    return ratInt(rr);
}

inline BigInt powU(const BigInt &b, u64 e);

inline void appendPadDigits(std::string &out, u64 v, int width) {
    char buf[24];
    for (int k = width - 1; k >= 0; k--) { buf[k] = (char)('0' + (v % 10ULL)); v /= 10ULL; }
    out.append(buf, buf + width);
}
inline std::string ratFormat(const Rat &v, int maxDec) {
    if (v.d.isOne()) return v.n.toDec();
    if (maxDec < 0) maxDec = 0;
    bool ng = v.n.isNeg();
    // Single-limb denominator: long division in base 10^18, avoids constructing
    // 10^maxDec and converting a huge integer back to decimal.
    if (v.d.d.size() == 1) {
        u64 den = v.d.d[0];
        const BigInt &an = v.n;
        u64 intPart = 0;
        u64 rem64 = 0;
        std::string intDigits;
        if (an.d.size() <= 1) {
            u64 num = an.d.empty() ? 0ULL : an.d[0];
            intPart = num / den;
            rem64 = num % den;
            intDigits = std::to_string(intPart);
        } else {
            BigInt q;
            u64 r64 = 0;
            divmodSmall(an, den, q, r64);
            intDigits = q.toDec();
            rem64 = r64;
        }
        if (maxDec == 0) {
            if ((u128)rem64 * 2 >= den) {
                int k = (int)intDigits.size() - 1;
                while (k >= 0 && intDigits[k] == '9') { intDigits[k] = '0'; k--; }
                if (k >= 0) intDigits[k]++; else intDigits.insert(intDigits.begin(), '1');
            }
            std::string out; if (ng) out.push_back('-'); out += intDigits; return out;
        }
        std::string frac;
        frac.reserve((size_t)maxDec);
        int full = maxDec / 18;
        int tail = maxDec % 18;
        static const u64 POW10T[19] = {1ULL,10ULL,100ULL,1000ULL,10000ULL,100000ULL,1000000ULL,10000000ULL,100000000ULL,1000000000ULL,10000000000ULL,100000000000ULL,1000000000000ULL,10000000000000ULL,100000000000000ULL,1000000000000000ULL,10000000000000000ULL,100000000000000000ULL,1000000000000000000ULL};
        if (rem64) {
            for (int k = 0; k < full; k++) {
                u128 cur = (u128)rem64 * 1000000000000000000ULL;
                u64 chunk = (u64)(cur / den);
                rem64 = (u64)(cur % den);
                appendPadDigits(frac, chunk, 18);
                if (!rem64) break;
            }
        }
        if ((int)frac.size() < maxDec) {
            if (rem64 && tail) {
                u128 cur = (u128)rem64 * POW10T[tail];
                u64 chunk = (u64)(cur / den);
                rem64 = (u64)(cur % den);
                appendPadDigits(frac, chunk, tail);
            }
        }
        if ((int)frac.size() < maxDec) frac.append((size_t)maxDec - frac.size(), '0');
        if ((u128)rem64 * 2 >= den) {
            int k = (int)frac.size() - 1;
            while (k >= 0 && frac[k] == '9') { frac[k] = '0'; k--; }
            if (k >= 0) frac[k]++;
            else {
                int k2 = (int)intDigits.size() - 1;
                while (k2 >= 0 && intDigits[k2] == '9') { intDigits[k2] = '0'; k2--; }
                if (k2 >= 0) intDigits[k2]++; else intDigits.insert(intDigits.begin(), '1');
            }
        }
        while (!frac.empty() && frac.back() == '0') frac.pop_back();
        std::string out;
        if (ng) out.push_back('-');
        out += intDigits;
        if (!frac.empty()) { out.push_back('.'); out += frac; }
        return out;
    }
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
    if (b.isZero()) return BigInt();
    if (b.d.size() == 1 && b.d[0] == 1) {
        BigInt r(1ULL);
        if (b.neg && (e & 1ULL)) r.neg = true;
        return r;
    }
    if (!b.isZero() && b.bitLength() > 1) {
        double est = (double)b.bitLength() * (double)e;
        if (est > 6.0e7) throw std::runtime_error("GJBIN Eval: ���̫��");
    }
    // 2 ���ݣ��� -2^k����ֱ�ӹ��쵥����λ limb��2^1000000 ����������ƽ����
    if (b.d.size() == 1 && (b.d[0] & (b.d[0] - 1ULL)) == 0) {
        u64 bit = (u64)ctz64(b.d[0]);
        u64 total = bit * e;
        BigInt r;
        size_t ws = (size_t)(total >> 6);
        unsigned bs = (unsigned)(total & 63ULL);
        r.d.resize(ws + 1);
        std::memset(r.d.data(), 0, (ws + 1) * sizeof(u64));
        r.d[ws] = 1ULL << bs;
        if (b.neg && (e & 1ULL)) r.neg = true;
        return r;
    }
    // ���Ҷ������ݣ�ƽ��ռ��ͷ���˵���ֻ����λʱ������
    // ����Ϊ�� limb ʱ�˻�Ϊ mulSmallInPlace��3^300000 ֻ��ƽ����
    BigInt base = absVal(b);
    bool smallBase = (base.d.size() == 1);
    u64 smallMul = smallBase ? base.d[0] : 0;
    int top = 63 - (int)clz64(e);
    BigInt r = base;
    for (int k = top - 1; k >= 0; k--) {
        r = mul(r, r);
        if ((e >> k) & 1ULL) {
            if (smallBase) r.mulSmallInPlace(smallMul);
            else r = mul(r, base);
        }
    }
    if (b.neg && (e & 1ULL)) r.neg = true;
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
// GMP dc_sqrtrem ˼·��np ָ�� 2n �� limb����� limb >= B/4����
// �� floor(sqrt) д�� sp[0..n)�������� n limb д�� np[0..n)������������� limb��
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
// �����������汾������ƽ����ʱʡ�����һ�� l^2 ƽ����������
// ���������� n����ʱ l = n/2 < h���ض���ֱ�Ӹ�����ȷ floor(sqrt)����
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
    if (n.isNeg()) throw std::runtime_error("GJBIN Eval: �������ܿ�ƽ��");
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
        // ԭ�����ƣ�������д��Դ�±� >= Ŀ���±꣬��δ������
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
    if (!ratIsInt(e)) throw std::runtime_error("GJBIN Eval: ָ������������");
    bool negE = e.n.isNeg();
    BigInt ea = absVal(e.n);
    if (ea.bitLength() > 24) throw std::runtime_error("GJBIN Eval: ָ��̫��");
    u64 k = ea.d.empty() ? 0 : ea.d[0];
    if (k > 10000000ULL) throw std::runtime_error("GJBIN Eval: ָ��̫��");
    if (!negE && base.d.isOne()) return ratInt(powU(base.n, k));
    BigInt num = powU(base.n, k);
    BigInt den = powU(base.d, k);
    if (negE) {
        if (num.isZero()) throw std::runtime_error("GJBIN Eval: 0 ����ȡ��ָ��");
        return ratMake(den, num);
    }
    return ratMake(num, den);
}

struct PrimeTable {
    std::vector<unsigned> primes;
    std::vector<double> inv;
    unsigned limit;
    PrimeTable() : limit(0) {}
    void ensure(unsigned n) {
        if (n <= limit) return;
        unsigned nl = n < 131072U ? 131072U : n;
        std::vector<unsigned char> comp((size_t)nl + 1, 0);
        for (unsigned i = 2; (unsigned long long)i * i <= nl; i++) {
            if (!comp[i]) {
                for (unsigned j = i * i; j <= nl; j += i) comp[j] = 1;
            }
        }
        primes.clear();
        primes.reserve(nl / 10);
        for (unsigned i = 2; i <= nl; i++) if (!comp[i]) primes.push_back(i);
        inv.resize(primes.size());
        for (size_t i = 0; i < primes.size(); i++) inv[i] = 1.0 / (double)primes[i];
        limit = nl;
    }
};
inline PrimeTable &primeTable() {
    static PrimeTable t;
    return t;
}
inline unsigned legExpoU(unsigned n, unsigned p) {
    unsigned e = 0;
    while (n) { n /= p; e += n; }
    return e;
}
inline unsigned swingExpoU(unsigned n, unsigned p) {
    return legExpoU(n, p) - 2U * legExpoU(n / 2U, p);
}
inline unsigned qdivU(unsigned n, double inv, unsigned p) {
    unsigned q = (unsigned)((double)n * inv);
    unsigned long long r = (unsigned long long)q * p;
    if (r > n) q--;
    else if (r + p <= n) q++;
    return q;
}
struct FacCollector {
    std::vector<BigInt> nodes;
    BigInt acc;
    unsigned accBits;
    unsigned targetBits;
    u128 chunk;
    unsigned chunkBits;
    explicit FacCollector(unsigned tb = 1024U)
        : acc(1ULL), accBits(1), targetBits(tb), chunk(1), chunkBits(0) {
        nodes.reserve(64);
        acc.d.reserve(tb / 64 + 4);
    }
    static inline unsigned bitlenU(u64 v) { return 64U - (unsigned)clz64(v); }
    static inline void mulSmall2(BigInt &x, u64 lo, u64 hi) {
        if (hi == 0) { x.mulSmallInPlace(lo); return; }
        u64 tmp[64];
        size_t n = x.d.size();
        for (size_t i = 0; i < n + 2; i++) tmp[i] = 0;
        u64 carry = 0;
        for (size_t i = 0; i < n; i++) {
            u128 cur = (u128)x.d[i] * lo + carry;
            tmp[i] = (u64)cur;
            carry = (u64)(cur >> 64);
        }
        tmp[n] = carry;
        carry = 0;
        for (size_t i = 0; i < n; i++) {
            u128 cur = (u128)tmp[i + 1] + (u128)x.d[i] * hi + carry;
            tmp[i + 1] = (u64)cur;
            carry = (u64)(cur >> 64);
        }
        size_t k = n + 1;
        while (carry) {
            u128 cur = (u128)tmp[k] + carry;
            tmp[k] = (u64)cur;
            carry = (u64)(cur >> 64);
            k++;
        }
        if (k < n + 2) k = n + 2;
        x.d.assign(tmp, tmp + k);
        x.norm();
    }
    void flushAcc() {
        if (accBits > 1) {
            nodes.push_back(BigInt());
            nodes.back().d.swap(acc.d);
            nodes.back().neg = false;
        }
        acc.d.clear();
        acc.neg = false;
        accBits = 1;
        acc.d.reserve(targetBits / 64 + 4);
        acc.d.push_back(1ULL);
    }
    void flushChunk() {
        if (!chunkBits) return;
        u64 lo = (u64)chunk, hi = (u64)(chunk >> 64);
        unsigned cb = hi ? bitlenU(hi) + 64U : bitlenU(lo);
        if (accBits > 1 && accBits + cb > targetBits) flushAcc();
        if (accBits <= 1) {
            acc.d.clear();
            acc.d.reserve(targetBits / 64 + 4);
            if (lo) acc.d.push_back(lo);
            if (hi) acc.d.push_back(hi);
            accBits = cb;
        } else {
            mulSmall2(acc, lo, hi);
            accBits = (unsigned)acc.bitLength();
        }
        chunk = 1;
        chunkBits = 0;
        if (accBits >= targetBits) flushAcc();
    }
    inline void addSmall(u64 f) {
        unsigned fb = bitlenU(f);
        if (chunkBits && chunkBits + fb > 120U) flushChunk();
        chunk *= f;
        chunkBits += fb;
        if (chunkBits >= 116U) flushChunk();
    }
    void addBig(BigInt f) {
        flushChunk();
        unsigned fb = (unsigned)f.bitLength();
        if (fb >= targetBits) {
            flushAcc();
            nodes.push_back(BigInt());
            nodes.back().d.swap(f.d);
            nodes.back().neg = false;
            return;
        }
        if (accBits > 1 && accBits + fb > targetBits) flushAcc();
        if (accBits <= 1) {
            acc.d.swap(f.d);
            acc.neg = false;
            accBits = fb;
        } else {
            acc = mul(acc, f);
            accBits = (unsigned)acc.bitLength();
        }
        if (accBits >= targetBits) flushAcc();
    }
    static BigInt rec(std::vector<BigInt> &v, const std::vector<unsigned> &pref, size_t l, size_t r) {
        if (l + 1 == r) return v[l];
        unsigned total = pref[r] - pref[l], half = pref[l] + total / 2;
        size_t lo = l + 1, hi = r - 1, mid = r - 1;
        while (lo <= hi) {
            size_t m = (lo + hi) / 2;
            if (pref[m] >= half) { mid = m; hi = m - 1; }
            else lo = m + 1;
        }
        if (mid <= l) mid = l + 1;
        if (mid >= r) mid = r - 1;
        BigInt a = rec(v, pref, l, mid);
        BigInt b = rec(v, pref, mid, r);
        return mul(a, b);
    }
    BigInt finish() {
        flushChunk();
        flushAcc();
        std::vector<BigInt> &v = nodes;
        size_t m = v.size();
        if (m == 0) return BigInt(1ULL);
        if (m == 1) return v[0];
        if (m <= 8) {
            while (m > 1) {
                size_t w = 0;
                for (size_t i = 0; i < m; i += 2) {
                    if (i + 1 < m) v[w++] = mul(v[i], v[i + 1]);
                    else {
                        if (w != i) { v[w].d.swap(v[i].d); v[w].neg = v[i].neg; }
                        w++;
                    }
                }
                m = w;
                v.resize(m);
            }
            return v[0];
        }
        std::vector<unsigned> pref(m + 1, 0);
        for (size_t i = 0; i < m; i++) pref[i + 1] = pref[i] + (unsigned)(v[i].bitLength() ? v[i].bitLength() : 1);
        return rec(v, pref, 0, m);
    }
};
inline void addPrimePower(FacCollector &C, unsigned p, unsigned e) {
    if (e == 1) { C.addSmall((u64)p); return; }
    if (p < 65536U && e < 64U) {
        u128 r = 1, b = p;
        unsigned ee = e;
        bool ok = true;
        while (ee) {
            if (ee & 1U) {
                if (r > (~(u128)0) / b) { ok = false; break; }
                r *= b;
            }
            ee >>= 1;
            if (ee) {
                if (b > (~(u128)0) / b) { ok = false; break; }
                b *= b;
            }
        }
        if (ok) { C.addSmall((u64)r); return; }
    }
    BigInt f = powU(BigInt((u64)p), e);
    C.addBig(f);
}
inline BigInt swingProdU(unsigned n) {
    if (n < 2U) return BigInt(1ULL);
    PrimeTable &pt = primeTable();
    pt.ensure(n);
    FacCollector C(1024U);
    unsigned half = n / 2U;
    for (size_t i = 0; i < pt.primes.size(); i++) {
        unsigned p = pt.primes[i];
        if (p > n) break;
        unsigned e;
        if (p > half) e = 1U;
        else if ((unsigned long long)p * p > n) {
            double inv = pt.inv[i];
            e = qdivU(n, inv, p) - 2U * qdivU(half, inv, p);
        } else {
            e = swingExpoU(n, p);
        }
        if (e) {
            if (e == 1U) C.addSmall((u64)p);
            else addPrimePower(C, p, e);
        }
    }
    return C.finish();
}
inline const std::vector<BigInt> &facSmallTable() {
    static std::vector<BigInt> tbl;
    if (tbl.empty()) {
        const unsigned lim = 4096U;
        tbl.resize(lim + 1);
        tbl[0] = BigInt(1ULL);
        for (unsigned i = 1; i <= lim; i++) {
            tbl[i] = tbl[i - 1];
            tbl[i].mulSmallInPlace((u64)i);
        }
    }
    return tbl;
}
inline BigInt facSwingU(unsigned n) {
    if (n <= 4096U) return facSmallTable()[n];
    BigInt s = swingProdU(n);
    BigInt h = facSwingU(n / 2U);
    BigInt sq = mul(h, h);
    return mul(s, sq);
}
inline BigInt prodArithRec(u64 first, u64 step, size_t count) {
    if (count == 0) return BigInt(1ULL);
    if (count == 1) return BigInt(first);
    size_t h = count >> 1;
    BigInt a = prodArithRec(first, step, h);
    BigInt b = prodArithRec(first + (u64)h * step, step, count - h);
    return mul(a, b);
}
inline BigInt facU(u64 n) {
    if (n < 2) return BigInt(1ULL);
    if (n <= 4096ULL) return facSmallTable()[(size_t)n];
    if (n <= 4000000ULL) return facSwingU((unsigned)n);
    return prodArithRec(2, 1, (size_t)(n - 1));
}
inline BigInt doubleFacU(u64 n) {
    if (n < 2) return BigInt(1ULL);
    if ((n & 1ULL) == 0) {
        u64 m = n >> 1;
        BigInt r = facU(m);
        r.shlBitsInPlace((size_t)m);
        return r;
    }
    if (n <= 4000001ULL) {
        unsigned nn = (unsigned)n;
        unsigned m = nn / 2U;
        BigInt s = swingProdU(nn);
        BigInt fm = facU((u64)m);
        BigInt r = mul(s, fm);
        r.shrBitsInPlace((size_t)m);
        return r;
    }
    BigInt r(1ULL);
    for (u64 k = n; k > 1; k -= 2) r.mulSmallInPlace(k);
    return r;
}
inline BigInt combU(u64 n, u64 k) {
    if (k > n) return BigInt();
    if (k > n - k) k = n - k;
    if (k == 0) return BigInt(1ULL);
    if (n <= 4000000ULL) {
        unsigned nn = (unsigned)n, kk = (unsigned)k, nk = nn - kk;
        PrimeTable &pt = primeTable();
        pt.ensure(nn);
        FacCollector C(1024U);
        unsigned half = nn / 2U;
        bool symHalf = (kk == nk);
        for (size_t i = 0; i < pt.primes.size(); i++) {
            unsigned p = pt.primes[i];
            if (p > nn) break;
            unsigned e;
            if (symHalf && p > half) e = 1U;
            else if ((unsigned long long)p * p > nn) {
                double inv = pt.inv[i];
                if (symHalf) {
                    // C(2k,k): floor(2k/p)-2*floor(k/p) is 0 or 1, decided by remainder.
                    unsigned q = qdivU(kk, inv, p);
                    unsigned rem = kk - q * p;
                    e = ((unsigned long long)rem * 2ULL >= p) ? 1U : 0U;
                } else e = qdivU(nn, inv, p) - qdivU(kk, inv, p) - qdivU(nk, inv, p);
            } else {
                if (symHalf) e = legExpoU(nn, p) - 2U * legExpoU(kk, p);
                else e = legExpoU(nn, p) - legExpoU(kk, p) - legExpoU(nk, p);
            }
            if (e) {
                if (e == 1U) C.addSmall((u64)p);
                else addPrimePower(C, p, e);
            }
        }
        return C.finish();
    }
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
        if (i_ < s_.size()) fail("ʽ�����ж�����ַ�");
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
        throw std::runtime_error("GJBIN Eval: " + msg + " (�� " + std::to_string((long long)i_ + 1) + " ���ַ���)");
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
            if (s_[i_] == '+') { i_++; Rat rhs = parseMul(); ratAddAssign(v, rhs); }
            else if (s_[i_] == '-') { i_++; Rat rhs = parseMul(); ratSubAssign(v, rhs); }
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
                if (!ratIsInt(v) || v.n.isNeg()) fail("!! ֻ�ԷǸ�������Ч");
                if (v.n.bitLength() > 24) fail("!! �Ĳ���̫��");
                u64 n = v.n.d.empty() ? 0 : v.n.d[0];
                if (n > 20000ULL) fail("!! �Ĳ���̫��");
                v = ratInt(doubleFacU(n));
            } else if (i_ < s_.size() && s_[i_] == '!') {
                i_++;
                if (!ratIsInt(v) || v.n.isNeg()) fail("! ֻ�ԷǸ�������Ч");
                if (v.n.bitLength() > 24) fail("�׳˲���̫��");
                u64 n = v.n.d.empty() ? 0 : v.n.d[0];
                if (n > 20000ULL) fail("�׳˲���̫��");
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
        if (!any) { i_ = st; fail("����д������"); }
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
            if (!any2) fail("С�������Ҫ������");
            return ratMake(add(mul(v, pw), fr), pw);
        }
        return ratInt(v);
    }
    Rat parsePrimary() {
        skipWs();
        if (i_ >= s_.size()) fail("ʽ�Ӳ�����");
        char c = s_[i_];
        if (c == '(' || c == '[' || c == '{') {
            char close = (c == '(') ? ')' : ((c == '[') ? ']' : '}');
            i_++;
            Rat v = parseAdd();
            skipWs();
            if (i_ >= s_.size() || s_[i_] != close) fail("���Ų�ƥ��");
            i_++;
            return v;
        }
        if ((c >= '0' && c <= '9') || c == '.') return parseNumber();
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') return parseCall();
        fail("����ֻ��д���֡�����������");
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
        if (i_ >= s_.size() || s_[i_] != '(') fail("���� " + name + " ����Ҫ��������");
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
                fail("���������б�ûд��");
            }
        }
        return callFunc(name, args);
    }
    BigInt wantInt(const Rat &v, const std::string &fn) {
        if (!ratIsInt(v)) fail(fn + " �Ĳ�������������");
        return v.n;
    }
    u64 wantSmall(const Rat &v, const std::string &fn) {
        if (!ratIsInt(v)) fail(fn + " �Ĳ�������������");
        const BigInt &x = v.n;
        if (x.isNeg()) fail(fn + " �Ĳ���̫��");
        if (x.d.size() > 1 || (!x.d.empty() && x.d[0] >= (1ULL << 24))) fail(fn + " �Ĳ���̫��");
        return x.d.empty() ? 0ULL : x.d[0];
    }
    Rat callFunc(const std::string &name, const std::vector<Rat> &a) {
        if (name == "gcd" || name == "lcm" || name == "pow" || name == "powmod") {
            if (a.size() != 2 && a.size() != 3) fail(name + " ��Ҫ 2 ���� 3 ������");
        } else if (name == "min" || name == "max" || name == "mod" || name == "div" || name == "comb") {
            if (a.size() != 2) fail(name + " ��Ҫ 2 ������");
        } else if (name == "fac" || name == "isqrt" || name == "sqrt" || name == "abs" ||
                   name == "isprime" || name == "digits") {
            if (a.size() != 1) fail(name + " ��Ҫ 1 ������");
        } else {
            fail("����ʶ���� " + name);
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
            if (a.size() != 3) fail("powmod ��Ҫ 3 ������");
            BigInt b = wantInt(a[0], name), e = wantInt(a[1], name), m = wantInt(a[2], name);
            if (e.isNeg()) fail("powmod ��ָ������Ϊ��");
            if (m.isZero() || m.isNeg()) fail("powmod ��ģ����Ϊ��");
            return ratInt(powMod(b, e, m));
        }
        if (name == "fac") {
            u64 n = wantSmall(a[0], name);
            if (n > 20000ULL) fail("�׳˲���̫��");
            return ratInt(facU(n));
        }
        if (name == "comb") {
            u64 n = wantSmall(a[0], name), k = wantSmall(a[1], name);
            if (n > 1000000ULL) fail("comb �Ĳ���̫��");
            return ratInt(combU(n, k));
        }
        if (name == "isqrt") return ratInt(isqrtBig(wantInt(a[0], name)));
        if (name == "sqrt") {
            BigInt x = wantInt(a[0], name);
            if (x.isNeg()) fail("sqrt �Ĳ�������Ϊ��");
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
            if (y.isZero()) fail("div �ĳ���Ϊ 0");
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
        fail("����ʶ���� " + name);
        return Rat();
    }
};

struct SmallQ {
    u64 n, d;
    bool neg;
    SmallQ() : n(0), d(1), neg(false) {}
};
inline u64 gcdU64S(u64 a, u64 b) {
    while (b) { u64 t = a % b; a = b; b = t; }
    return a;
}
inline void smallQNorm(SmallQ &x) {
    if (x.n == 0) { x.d = 1; x.neg = false; return; }
    u64 g = gcdU64S(x.n, x.d);
    if (g > 1) { x.n /= g; x.d /= g; }
}
struct SmallQParser {
    const char *s;
    size_t len;
    size_t i;
    bool bad;
    SmallQParser(const char *str, size_t n) : s(str), len(n), i(0), bad(false) {}
    inline void ws() { while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++; }
    bool addSub(bool neg, SmallQ &out) {
        SmallQ a, b;
        if (!mulDiv(a)) return false;
        for (;;) {
            ws();
            if (i >= len) break;
            char c = s[i];
            if (c != '+' && c != '-') break;
            i++;
            if (!mulDiv(b)) return false;
            bool sa = a.neg, sb = b.neg ^ (c == '-');
            u64 g = gcdU64S(a.d, b.d);
            u64 ad = a.d / g, bd = b.d / g;
            u128 t1 = (u128)a.n * bd;
            u128 t2 = (u128)b.n * ad;
            u128 den = (u128)ad * b.d;
            if (den > (u128)~0ULL || t1 > (u128)~0ULL || t2 > (u128)~0ULL) return false;
            u128 num;
            bool sn;
            if (sa == sb) { num = t1 + t2; sn = sa; }
            else if (t1 >= t2) { num = t1 - t2; sn = sa; }
            else { num = t2 - t1; sn = sb; }
            if (num > (u128)~0ULL) return false;
            u64 nn = (u64)num, dd = (u64)den;
            if (nn == 0) { a = SmallQ(); continue; }
            u64 g2 = gcdU64S(nn, g);
            if (g2 > 1) { nn /= g2; dd /= g2; }
            a.n = nn; a.d = dd; a.neg = sn;
        }
        out = a;
        return true;
    }
    bool mulDiv(SmallQ &out) {
        SmallQ a;
        if (!unary(a)) return false;
        for (;;) {
            ws();
            if (i >= len) break;
            char c = s[i];
            if (c != '*' && c != '/') break;
            i++;
            SmallQ b;
            if (!unary(b)) return false;
            if (c == '/') {
                if (b.n == 0) return false;
                u64 g1 = gcdU64S(a.n, b.n), g2 = gcdU64S(a.d, b.d);
                u64 an = a.n / g1, bn = b.n / g1, ad = a.d / g2, bd = b.d / g2;
                u128 nn = (u128)an * bd, dd = (u128)ad * bn;
                if (nn > (u128)~0ULL || dd > (u128)~0ULL) return false;
                a.n = (u64)nn; a.d = (u64)dd; a.neg = a.neg ^ b.neg;
            } else {
                if (a.n == 0 || b.n == 0) { a.n = 0; a.d = 1; a.neg = false; continue; }
                u64 g1 = gcdU64S(a.n, b.d), g2 = gcdU64S(b.n, a.d);
                u64 an = a.n / g1, bd = b.d / g1, bn = b.n / g2, ad = a.d / g2;
                u128 nn = (u128)an * bn, dd = (u128)ad * bd;
                if (nn > (u128)~0ULL || dd > (u128)~0ULL) return false;
                a.n = (u64)nn; a.d = (u64)dd; a.neg = a.neg ^ b.neg;
            }
            smallQNorm(a);
        }
        out = a;
        return true;
    }
    bool unary(SmallQ &out) {
        ws();
        if (i < len && (s[i] == '+' || s[i] == '-')) {
            char c = s[i++];
            if (!unary(out)) return false;
            if (c == '-' && out.n != 0) out.neg = !out.neg;
            return true;
        }
        return primary(out);
    }
    bool primary(SmallQ &out) {
        ws();
        if (i >= len) return false;
        char c = s[i];
        if (c == '(' || c == '[' || c == '{') {
            char close = (c == '(') ? ')' : ((c == '[') ? ']' : '}');
            i++;
            if (!addSub(false, out)) return false;
            ws();
            if (i >= len || s[i] != close) return false;
            i++;
            return true;
        }
        if (c < '0' || c > '9') return false;
        u64 v = 0;
        bool any = false;
        while (i < len) {
            char ch = s[i];
            if (ch == '_') { i++; continue; }
            if (ch < '0' || ch > '9') break;
            u64 dv = (u64)(ch - '0');
            if (v > ((~(u64)0) - dv) / 10ULL) return false;
            v = v * 10ULL + dv;
            any = true;
            i++;
        }
        if (!any) return false;
        ws();
        if (i < len) {
            char ch = s[i];
            if (ch == '*' && i + 1 < len && s[i + 1] == '*') return false;
            if (ch == '.' || ch == '^' || ch == '!' || ch == '%' ||
                (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_') return false;
        }
        out.n = v; out.d = 1; out.neg = false;
        return true;
    }
};
inline bool parseSmallQ(const char *s, size_t len, SmallQ &out) {
    if (len == 0) return false;
    SmallQParser p(s, len);
    if (!p.addSub(false, out)) return false;
    p.ws();
    if (p.i != len) return false;
    smallQNorm(out);
    return true;
}
inline bool parseSmallQ(const std::string &s, SmallQ &out) {
    return parseSmallQ(s.data(), s.size(), out);
}
inline bool parseSmallQ(const char *s, SmallQ &out) {
    if (!s) return false;
    size_t n = 0;
    while (s[n]) n++;
    return parseSmallQ(s, n, out);
}
inline std::string smallQStr(const SmallQ &q) {
    char buf[48];
    char *p = buf;
    if (q.neg && q.n != 0) *p++ = '-';
    char tmpn[24]; int ln = 0; u64 v = q.n;
    do { tmpn[ln++] = (char)('0' + (v % 10ULL)); v /= 10ULL; } while (v);
    while (ln) *p++ = tmpn[--ln];
    if (q.d != 1) {
        *p++ = '/';
        char tmpd[24]; int ld = 0; v = q.d;
        do { tmpd[ld++] = (char)('0' + (v % 10ULL)); v /= 10ULL; } while (v);
        while (ld) *p++ = tmpd[--ld];
    }
    return std::string(buf, p - buf);
}
inline Rat smallQToRat(const SmallQ &q) {
    BigInt n(q.n);
    n.neg = q.neg && q.n != 0;
    Rat r; r.n = std::move(n); r.d = BigInt(q.d);
    return r;
}

} // namespace expr

// �������������, ������ std::runtime_error
inline bool exprPlainAscii(const std::string &s) {
    for (size_t i = 0; i < s.size(); i++) if ((unsigned char)s[i] >= 0x80) return false;
    return true;
}
inline BigInt Eval(const std::string &expression) {
    std::string norm;
    const std::string *sp = &expression;
    if (!exprPlainAscii(expression)) { norm = expr::exprNormalize(expression); sp = &norm; }
    if (sp->empty()) return BigInt();
    expr::Parser p(*sp, 50);
    expr::Rat v = p.run();
    if (!expr::ratIsInt(v))
        throw std::runtime_error("GJBIN Eval: �����������, �� EvalStr ȡС���� EvalFrac ȡ����");
    return std::move(v.n);
}
inline BigInt Eval(const char *expression) { return Eval(std::string(expression ? expression : "")); }

// С����ʽ (Ĭ�� 50 λ), �������� "ERR: ..."
inline std::string EvalStr(const std::string &expression, int maxDec) {
    try {
        std::string norm;
        const std::string *sp = &expression;
        if (!exprPlainAscii(expression)) { norm = expr::exprNormalize(expression); sp = &norm; }
        if (sp->empty()) return std::string("0");
        expr::SmallQ sq;
        if (expr::parseSmallQ(*sp, sq)) return expr::ratFormat(expr::smallQToRat(sq), maxDec);
        expr::Parser p(*sp, maxDec);
        expr::Rat v = p.run();
        return expr::ratFormat(v, maxDec);
    } catch (const std::exception &ex) {
        return std::string("ERR: ") + ex.what();
    }
}
inline std::string EvalStr(const std::string &expression) { return EvalStr(expression, 50); }
inline std::string EvalStr(const char *expression) { return EvalStr(std::string(expression ? expression : ""), 50); }

// ������ʽ: "3" �� "-1/2", ����������
inline std::string EvalFrac(const std::string &expression) {
    try {
        std::string norm;
        const std::string *sp = &expression;
        if (!exprPlainAscii(expression)) { norm = expr::exprNormalize(expression); sp = &norm; }
        if (sp->empty()) return std::string("0");
        expr::SmallQ sq;
        if (expr::parseSmallQ(*sp, sq)) return expr::smallQStr(sq);
        expr::Parser p(*sp, 50);
        expr::Rat v = p.run();
        return expr::ratFrac(v);
    } catch (const std::exception &ex) {
        return std::string("ERR: ") + ex.what();
    }
}
inline std::string EvalFrac(const char *expression) {
    if (expression) {
        expr::SmallQ sq;
        if (expr::parseSmallQ(expression, sq)) return expr::smallQStr(sq);
    }
    return EvalFrac(std::string(expression ? expression : ""));
}

// ============================================================
//  GPU ���нӿڣ��� GJBIN_ENABLE_CUDA ���ƣ�Ĭ�ϲ����ã�
//    �����ڣ�-DGJBIN_ENABLE_CUDA=1 ���� dashu_bin_cuda.cu һ�����/���ӡ�
//    �����ڣ�Ĭ�Ϲرգ�Enabled() Ϊ false ʱ������ͨ���㶼�� CPU��
//            Enable() �󣬹�ģ�ﵽ GJBIN_CUDA_MIN_LIMBS �ĳ�/ƽ���Ż�
//            �Զ����� GPU��Disable() ��ʱ�ػ� CPU��
//    ��ʽ��� Gpu::Mul / Gpu::MulBatch �����Զ�����Ӱ�죨ֻҪ�����ã���
// ============================================================
#if GJBIN_ENABLE_CUDA
namespace Gpu {

// ��û�п��õ� NVIDIA �豸������ĳ�ʼ��һ�� CUDA��
inline bool Available() { return gjbin_cuda_probe() == 0; }
// �Զ�������ǰ�Ƿ�����Ĭ�� false�����ú���ʱ������ GPU��
inline bool Enabled() { return gjbin_cuda_enabled() != 0; }
// �ֶ�����
inline void SetEnabled(bool on) { gjbin_cuda_set_enabled(on ? 1 : 0); }
inline void Enable() { gjbin_cuda_set_enabled(1); }
inline void Disable() { gjbin_cuda_set_enabled(0); }
// �ͷű��߳�ռ���Դ棨���� + ��ת���ӱ������´��õ����Զ�������
inline void Release() { gjbin_cuda_release(); }

// һ������ɶ����Կ���Ϣ��û�п��� GPU ʱ���� "GPU: none"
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

// ��ʽ GPU �˷����ɹ����� true ��д out�������ţ���ʧ�ܷ��� false���ɵ��÷����� CPU��
inline bool Mul(const BigInt &a, const BigInt &b, BigInt &out) {
    if (!gpu_detail::deviceOk()) return false;
    bool square = (&a == &b);
    BigInt r;
    if (!gpu_detail::callMul(a, b, square, true, r)) return false;
    r.neg = (a.neg != b.neg) && !r.isZero();
    out = r;
    return true;
}
// ��ʽ GPU �˷���ֵ���ذ棺ʧ���Զ����� CPU�������֤��ȷ��
inline BigInt Mul(const BigInt &a, const BigInt &b) {
    BigInt r;
    if (Mul(a, b, r)) return r;
    return mul(a, b);
}

// һ���˷���out[i] = A[i] * B[i], i < min(A.size(), B.size())
//   ���任���ȷ����������� gjbin_cuda_batch_mul��GPU ʧ�ܵ�������� CPU��
//   ���سɹ�����ĸ�����-1 ��ʾ���Ϊ�ա�
inline int MulBatch(const std::vector<BigInt> &A, const std::vector<BigInt> &B,
                    std::vector<BigInt> &out, int maxJobs = 0) {
    int m = (int)(A.size() < B.size() ? A.size() : B.size());
    if (m <= 0) return -1;
    out.resize((size_t)m);
    int chunk = (maxJobs > 0) ? maxJobs : GJBIN_CUDA_BATCH_MAX;
    if (chunk < 1) chunk = 1;
    if (chunk > 64) chunk = 64;
    const bool gpu = gpu_detail::deviceOk();

    // ���任���� n ����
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
    // ���ף��㡢��ģ���ޡ�GPU ʧ�ܵ�����һ�� CPU ��
    for (int i = 0; i < m; i++) {
        if (got[(size_t)i]) continue;
        out[(size_t)i] = mul(A[(size_t)i], B[(size_t)i]);
    }
    return m;
}

} // namespace Gpu
#endif

// ============================================================
//  ���ݾ�ʮ���ư棨dashu.h���ĳ��ô�д / ������
//    ȫ���Ǳ���װ��ֱ��ת����ͷ����ʵ�֣��������߼���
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

// ============================================================
// K3: GJ_Radix<BASE> -- thin character/chunk/I/O adapter over
// the one generic BigInt small-mul / small-div arithmetic.
// No per-base arithmetic kernel is copied.  Base 10 uses the
// existing BigInt decimal parser/toDec path unchanged; base 2..36
// share one runtime-parameterized implementation.
// ============================================================
namespace gjradix {
inline int digitOf(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'z') return c - 'a' + 10;
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    return -1;
}
inline char charOf(int d) { return d < 10 ? (char)('0' + d) : (char)('a' + d - 10); }
inline void chunkInfo(int base, u64 &mul, int &digits) {
    u64 p = 1; int k = 0;
    while (p <= 0xFFFFFFFFULL / (u64)base) { p *= (u64)base; k++; }
    mul = p; digits = k;
}
inline bool parseBig(const std::string &text, int base, BigInt &out, std::string *err) {
    if (err) err->clear();
    out = BigInt();
    if (base < 2 || base > 36) { if (err) *err = "base must be in 2..36"; return false; }
    size_t i = 0, j = text.size();
    while (i < j && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) i++;
    while (j > i && (text[j-1] == ' ' || text[j-1] == '\t' || text[j-1] == '\r' || text[j-1] == '\n')) j--;
    if (i >= j) { if (err) *err = "empty number"; return false; }
    int sign = 1;
    if (text[i] == '+' || text[i] == '-') { if (text[i] == '-') sign = -1; i++; if (i >= j) { if (err) *err = "empty number"; return false; } }
    while (i < j && text[i] == '0') i++;
    bool any = (i < j) || (j > 0 && i >= j);
    // any must reflect at least one digit existed, including zeros
    size_t digitStart = i;
    (void)digitStart;
    // Re-scan to verify zeros-only text still returns zero.
    // (i advanced past leading zeros; if i == j there was at least one '0' before sign? verify below)
    if (i == j) {
        if (text[i-1] == '+' || text[i-1] == '-') { if (err) *err = "empty number"; return false; }
        out = BigInt(); return true;
    }
    any = false;
    u64 M = 1; int K = 0; chunkInfo(base, M, K);
    while (i < j) {
        u64 chunk = 0; int cnt = 0;
        while (i < j && cnt < K) {
            int d = digitOf(text[i]);
            if (d < 0 || d >= base) { if (err) *err = "illegal digit"; return false; }
            chunk = chunk * (u64)base + (u64)d;
            i++; cnt++; any = true;
        }
        if (cnt == 0) break;
        u64 mul = 1;
        for (int t = 0; t < cnt; t++) mul *= (u64)base;
        if (out.isZero()) { if (chunk) { out.d.push_back(chunk); } }
        else { out.mulSmallInPlace(mul); out.addSmallInPlace(chunk); }
    }
    if (!any) { if (err) *err = "empty number"; return false; }
    out.norm();
    out.neg = (sign < 0) && !out.isZero();
    return true;
}
inline std::string formatBig(const BigInt &x, int base, std::string *err) {
    if (err) err->clear();
    if (base < 2 || base > 36) { if (err) *err = "base must be in 2..36"; return "ERR: base must be in 2..36"; }
    if (base == 10) return x.toDec();
    if (x.isZero()) return "0";
    BigInt cur = x;
    bool neg = cur.neg && !cur.isZero();
    cur.neg = false;
    u64 D = 1; int K = 0; chunkInfo(base, D, K);
    std::string rev;
    while (!cur.isZero()) {
        BigInt q; u64 rem = 0;
        divmodSmall(cur, D, q, rem);
        for (int t = 0; t < K; t++) {
            rev.push_back(charOf((int)(rem % (u64)base)));
            rem /= (u64)base;
            if (q.isZero() && rem == 0) break;
        }
        cur = q;
    }
    while (rev.size() > 1 && rev.back() == '0') rev.pop_back();
    std::string out;
    if (neg) out.push_back('-');
    for (size_t i = rev.size(); i-- > 0;) out.push_back(rev[i]);
    return out;
}
} // namespace gjradix

template <int BASE>
struct GJ_Radix {
    static_assert(BASE >= 2 && BASE <= 36, "GJ_Radix: base must be in 2..36");
    static bool parse(const std::string &text, BigInt &out, std::string *err = 0) {
        if (BASE == 10) {
            if (err) err->clear();
            size_t a = 0, b = text.size();
            while (a < b && (text[a] == ' ' || text[a] == '\t' || text[a] == '\r' || text[a] == '\n')) a++;
            while (b > a && (text[b-1] == ' ' || text[b-1] == '\t' || text[b-1] == '\r' || text[b-1] == '\n')) b--;
            if (a >= b) { if (err) *err = "empty number"; return false; }
            std::string norm;
            size_t i = a;
            if (text[i] == '+' || text[i] == '-') { if (text[i] == '-') norm.push_back('-'); i++; }
            if (i >= b) { if (err) *err = "empty number"; return false; }
            for (; i < b; i++) {
                if (text[i] < '0' || text[i] > '9') { if (err) *err = "bad decimal"; return false; }
                norm.push_back(text[i]);
            }
            try { out = BigInt(norm); return true; }
            catch (const std::exception &e) { if (err) *err = e.what(); return false; }
        }
        return gjradix::parseBig(text, BASE, out, err);
    }
    static BigInt fromString(const std::string &text) {
        BigInt out; std::string err;
        if (!parse(text, out, &err)) throw std::invalid_argument("GJ_Radix: " + err);
        return out;
    }
    static std::string format(const BigInt &x) {
        if (BASE == 10) return x.toDec();
        std::string err;
        std::string r = gjradix::formatBig(x, BASE, &err);
        if (!err.empty()) throw std::invalid_argument("GJ_Radix: " + err);
        return r;
    }
};

inline std::string ToBase(const BigInt &x, int base) {
    std::string err;
    std::string r = gjradix::formatBig(x, base, &err);
    return err.empty() ? r : std::string("ERR: ") + err;
}
inline BigInt FromBase(const std::string &s, int base) {
    BigInt out; std::string err;
    if (!gjradix::parseBig(s, base, out, &err)) throw std::invalid_argument("GJ_Radix: " + err);
    return out;
}
inline std::string dec_to_base(const std::string &dec, int base) {
    try { return ToBase(BigInt(dec), base); } catch (const std::exception &e) { return std::string("ERR: ") + e.what(); }
}
inline std::string base_to_dec(const std::string &s, int base) {
    try { return FromBase(s, base).toDec(); } catch (const std::exception &e) { return std::string("ERR: ") + e.what(); }
}


} // namespace gjbin
#endif

#endif // GJDJF_BIN_H
