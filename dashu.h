// ============================================================
//  dashu.h (大数)  —— 单文件高精度四则运算库 + 类型转换 + 常用小工具
//
//  版本     : v5.0  (1e9 打包 + 缺陷修复 + 成员封装 + 命名空间)
//  ------------------------------------------------------------------
//  v5.0 相对 v4.1: 三项结构性改造, 数值行为一字未改
//  1) 内部表示封装: d / len / neg 从 public 收成 private, 库内算法统一
//     走 BigInt::Priv::D / L / N 取值。外部拿不到内部数组, 于是
//     "每格 < 1e9、高位非 0、没有 -0"这条不变量只有本文件能破坏。
//     旧代码若直写 .d / .len / .neg: #define GJ_OPEN_MEMBERS 1 退回 public。
//  2) 命名空间: 全库收进 namespace gjdjf, Split / Join / Min / Max /
//     Sub / Mul 这类通用名不再散落全局。默认在文件末尾 using 一次,
//     老写法不用改; 要彻底隔离: #define GJ_NO_GLOBAL_USING 1,
//     之后写 gjdjf::BigInt / gjdjf::Mul。
//  3) 每个 BigInt 一次堆分配这条没动: 实测默认构造 29.5 ns、100 万位
//     乘法 40.8 ms, 即便一次乘法内部构造 1000 个对象, 构造开销也只占
//     0.07%; 换成 SBO 小对象容器要重写全部 vector 访问点, 收益不足 1%,
//     判断为不做 (要做得单独一版, 配同一套对拍)。
//  ------------------------------------------------------------------
//  v4.1 相对 v4.0: 只修问题, 没改算法, 也没改对外 API 的用法。
//  1) IsPrime 假阳性: 12 个固定底只保证 n < 318665857834031151167461
//     (24 位) 内是确定性的, 更大的数会放过强伪素数。例:
//         318665857834031151167461   = 399165290221 * 798330580441
//         3317044064679887385961981  = 1287836182261 * 2575672364521
//     两个都被 v4.0 判成素数。现在 24 位以上再加一道强 Lucas,
//     构成 BPSW 级别判定 (至今无已知反例)。24 位以内结果不变。
//  2) 线程安全: NTT 的 4 个全局静态工作缓冲改成调用内局部变量,
//     旋转因子表改成 thread_local, CRT 常量改用 C++11 的线程安全
//     静态初始化。v4.0 并发 mul() 会互相踩内存 (实测 4 线程 1600 次
//     乘法错 175 次), 现在并发调用安全。
//  3) 上限自洽: 原来 GJ_CAP (5,000,000 limb = 4500 万位) 和
//     GJ_CAP_DIGITS (4000 万位) 两个口径打架, 而且 checkResult() 从未
//     被调用。现在 GJ_CAP 由 GJ_CAP_DIGITS 推出 (4,444,445 limb),
//     三者由 static_assert 锁死, 并在 mul / mulSqr 入口用"结果位数
//     下界"调用 checkResult (用下界, 不会误伤合法结果)。
//  4) ldouble_to_bigint 静默截断: 原来 char buf[512] 装 long double,
//     1e600L 会被截成 511 位且不报错。改为按 snprintf 返回值扩容,
//     并显式拒绝 inf / nan。
//  5) operator>> 遇脏输入不再抛异常, 改为置 failbit 且不修改原值。
//  6) FromBase("") 与 BigInt("") 统一为抛异常 (原来静默返回 0)。
//  7) 可移植性: 去掉 <bits/stdc++.h> 和 __builtin_clzll, 改为显式
//     标准头 + 手写位长; 新增 BigInt::valid() 供调试自检内部不变量。
//  ------------------------------------------------------------------
//  v4.0 相对 v3.0 干的三件事 (都是"换算法/换表示", 不是调参数):
//
//  1. 内部表示从"一位十进制存一个 int"换成"9 位十进制打包进一个 u32"
//     (base = 1,000,000,000)。这是全局性的:
//        - 向量长度缩到 1/9, 缓存命中率、内存带宽一并改善;
//        - str() 仍然 O(n) 直出 (每 limb 固定 9 个字符);
//        - 乘法、除法、取模、开方全部同步受益。
//     代价: 对外 API 一字未改, 但内部字段 d[1..len] 现在是"每格 9 位"。
//     想知道十进制位数, 用 x.digits() 或 DigitCount(x), 不要再用 x.len。
//
//  2. 乘法换 3 模数 NTT (CRT 合并)。
//     base=1e9 之后单次卷积系数上界 = min(len) * (1e9)^2, 一个模数
//     (1e9 量级) 装不下, 所以要 3 个 NTT 友好素数联立:
//        998244353 = 119*2^23+1
//        469762049 =   7*2^26+1
//        167772161 =   5*2^25+1      乘积 7.87e25 > 系数上界
//     变换仍是 DIF/DIT 成对, 免位反转; 平方只做一次正向变换。
//     旋转因子表只在 n <= GJ_NTT_CACHE_LIMIT 时缓存, 超过就边算边取,
//     峰值内存从 12n 字节降到 8n 字节 (只留两个工作缓冲)。
//
//  3. 不再依赖 __int128。全部 64 位中间量都做过上界核算, 32 位
//     MinGW (Dev-C++ 5.11 自带的那套) 也能直接编译。
//
//  4. 除法换成 Burnikel-Ziegler 分治除法。v2/v3 的大数除法在除数
//     很大时是 O(n^2), v4 递归折半、每层只用一次乘法, 复杂度和乘法
//     同步掉到 O(M(n) log n), 于是 100 万位 ÷ 100 万位 从 73.5 秒
//     降到 0.49 秒。分治结果末尾带一次恒等式校验 (商×除数+余 == 被除数),
//     万一失配自动回退到 Knuth 精确算法, 正确性不留缺口。
//
//  另外保留并沿用 v3.0 的三项算法: Lehmer 最大公约、定精度倒数平方根
//  开方 (全程只用乘法)、4 位滑动窗口快速幂。
//  ------------------------------------------------------------------
//  运算上限 : 单个数值最大 4000 万位十进制 (GJ_CAP_DIGITS = 4e7)。
//             结果超过该位数会抛 std::overflow_error (checkResult 强制)。
//             2^100000000 = 30,103,000 位, 在能力范围内。
//  编译     : C++11 及以上; GCC / Clang / MSVC 均可, 不依赖编译器内置函数。
//  编码     : GBK / ANSI (中文 Windows 代码页 936), 换行 CRLF
//  线程安全 : 不同线程可以同时调用任意运算, 没有共享的可写全局状态。
//             旋转因子表是 thread_local, 每个真正参与过大数乘法的线程
//             各占一份, 单个线程的上限见 GJ_NTT_CACHE_LIMIT。
//  ------------------------------------------------------------------
//  实测 (同上机器, MinGW-W64 16.2.0, -O2, 单位毫秒):
//
//     项目                     v2.0      v4.0    倍数
//     乘法 10 万位              46.4      6.5     7x
//     乘法 50 万位             209.0     18.9    11x
//     乘法 100 万位            438.9     46.8     9x
//     平方 50 万位             186.6     15.4    12x
//     除法 50 万位 / 50 万位  4396.9    222.7    20x
//     除法 100 万 / 100 万位  73506.1    493.4   149x
//     开方 20 万位             10369.2     95.8   108x
//     gcd 2 万位                5237.4    164.5    32x
//     模幂 1000 位             13522.1    328.1    41x
//     阶乘 100000!              824.2     84.3    10x
//     转 36 进制 100 万位      36910.0    734.7    50x
//
//     2^100000000 = 30,103,000 位: 算 2.9 秒, 转字符串 0.05 秒
//     (-O2, 64 位 16.2.0)。换 Dev-C++ 5.11 自带的 TDM64 4.9.2:
//     -O2 下 4.9 秒, 完全不开优化 10.3 秒, 都远在 1 分钟以内。
//     峰值内存约 70 MB (NTT 长度 2^22, 四个 u32 工作缓冲)。
//  ------------------------------------------------------------------
//  用法 : #include "dashu.h"
//         BigInt a("123456789012345678901234567890"), b("98765432109876543210");
//         cout << a + b << endl;          // 对象 + 运算符
//         cout << jia("1", "2") << endl;  // 拼音别名, 字符串直算
// ============================================================
#ifndef GJDJF_BIGINT_SINGLE_HEADER
#define GJDJF_BIGINT_SINGLE_HEADER
#pragma once

// 只依赖标准库, 不依赖 <bits/stdc++.h> 和任何编译器内置函数,
// 因此 GCC / Clang / MSVC 都能直接吃 (v4.1)。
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

// ------------------------------------------------------------
//  可调上限
// ------------------------------------------------------------
// GJ_CAP_DIGITS : 单个数值允许的最大十进制位数。这是唯一的"真上限",
//                 下面三个数值口径必须和它自洽 (v4.1 起由 static_assert 约束)。
// GJ_INPUT_CAP  : 用户输入的单个数值最大位数
// GJ_RESULT_CAP : 运算结果的最大位数 (由 checkResult 在各运算入口强制)
// GJ_CAP        : 同一个上限的 limb 表述 (1 limb = 9 位十进制), 内部数组容量用。
//                 默认由 GJ_CAP_DIGITS 推出: 4e7 位 => 4,444,445 limb (= 40,000,005 位)。
//                 2^1e8 有 30,103,000 位 = 3,344,778 limb, 仍在范围内。
// 内存按需分配, 只有真的算到那个规模才占用。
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
#define GJ_CAP (((GJ_CAP_DIGITS) + 8) / 9)   /* 向上取整: 4e7 -> 4,444,445 */
#endif

static_assert(GJ_CAP_DIGITS > 0 && GJ_INPUT_CAP > 0 && GJ_RESULT_CAP > 0,
              "GJDJF: caps must be positive");
// limb 容量必须装得下宣称的十进制位数
static_assert((long long)GJ_CAP * 9 >= (long long)GJ_CAP_DIGITS,
              "GJDJF: GJ_CAP (limbs) is too small for GJ_CAP_DIGITS");
// 也不能大得离谱, 否则同一个上限出现两个口径
static_assert((long long)GJ_CAP * 9 <= (long long)GJ_CAP_DIGITS + 9,
              "GJDJF: GJ_CAP (limbs) is inconsistent with GJ_CAP_DIGITS");

// ------------------------------------------------------------
//  功能开关
// ------------------------------------------------------------
// GJ_ENABLE_EXTENDED : 附加功能总开关, 默认 1 (全开)。
//   包含 素性判定 / Gcd / Lcm / Fac / Sqrt / ModPow / Comb /
//         进制转换 / 排序查找 / 长整数小整数重载。
//   置 0 时这些函数的"声明和定义"一起被裁掉。
#ifndef GJ_ENABLE_EXTENDED
#define GJ_ENABLE_EXTENDED 1
#endif

// 竖式乘法门槛 (limb)。低于这个规模 NTT 的固定开销不划算。
// 1 limb = 9 位十进制。v6 实测 (融合两级 + 2 素数之后) 分界在 160~192 limb:
//   160 limb 竖式 0.042ms / NTT 0.034ms, 176 竖式 0.050 / NTT 0.045,
//   192 竖式 0.055 / NTT 0.035, 224 竖式 0.077 / NTT 0.035,
//   256 竖式 0.101 / NTT 0.036。取 176。
#ifndef GJ_NTT_THRESHOLD
#define GJ_NTT_THRESHOLD 176
#endif
// 旋转因子表缓存上限 (变换长度 n, 2 的幂)。n 超过它就不建表, 边算边取,
// 用多一次模乘换掉 4n 字节的表。2^20 的表在 3 个模数下一共约 12MB。
#ifndef GJ_NTT_CACHE_LIMIT
#define GJ_NTT_CACHE_LIMIT 16777216
#endif

// ------------------------------------------------------------
//  CUDA / GPU 并行 (v6.0 新增, 默认关闭)
// ------------------------------------------------------------
// GJ_ENABLE_CUDA  : 置 1 才启用 GPU 卷积。启用后必须把 dashu_v6_cuda.cu
//                  一起编译进程序 (或链上它编出来的 obj), 否则链接期报
//                  找不到 gjcuda_* 符号。
// GJ_CUDA_MIN_LIMBS: 变换长度 n (2 的幂, 约等于结果 limb 数向上取 2 的幂)
//                  达到该值才上 GPU。小规模在 GPU 上反而慢 (启动 + 传输开销)。
//                  RTX 5060 实测 (sm_120, 30 SM, 单个乘法 best-of-5):
//                    n=1024 (4千位 x 4千位)   CPU 0.08ms / GPU 0.16ms -> CPU
//                    n=2048 (8千位 x 8千位)   CPU 0.16ms / GPU 0.16ms -> 打平
//                    n=4096 (1.2万位)         CPU 0.35ms / GPU 0.19ms -> GPU 1.8x
//                    n=8192 (3.2万位)         CPU 0.77ms / GPU 0.17ms -> GPU 4.7x
//                    n=2^18  (25万位)         CPU 7.9ms  / GPU 0.60ms -> GPU 13x
//                    n=2^20  (100万位)        CPU 36ms   / GPU 1.4ms  -> GPU 26x
//                  门槛因此取 2048: 再往上 GPU 稳定领先, 往下 CPU 稳定领先。
//                  换卡之后可以改这个宏重新标定 (或调 Gpu::SetEnabled 关掉)。
// GJ_CUDA_BATCH_MAX: 批量接口一次提交的最大任务数 (受显存约束)。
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
// GPU 后端只暴露纯 C 接口 (POD + 裸指针), 由 dashu_v6_cuda.cu 实现。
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
extern int gjcuda_g_enabled;      // 全局开关 (唯一定义在 .cu 里)
int  gjcuda_set_enabled(int on);
int  gjcuda_enabled(void);
}
#endif

// ============================================================
//  BigInt 声明
// ============================================================
// ------------------------------------------------------------
//  v5.0: 全库收进 namespace gjdjf
//  Split / Join / Min / Max / Sub / Mul 这类通用名从此不再直接落在全局;
//  默认在文件末尾 using 一次以保持老写法, 想彻底隔离就
//  #define GJ_NO_GLOBAL_USING 1 再 include, 之后写 gjdjf::BigInt / gjdjf::Split。
// ------------------------------------------------------------
namespace gjdjf {

// 内部表示 d / len / neg:
//   v5.0 起不再 public。库内算法一律经 BigInt::Priv 访问, 外部拿不到,
//   于是"d[1..len] 每格 < 1e9、d[len] != 0 除非 len == 1、没有 -0"这条
//   不变量只有本文件能破坏, 用户代码不会无意中把它弄坏。
//   要自检调 valid(); 要十进制位数用 digits() / DigitCount()。
//   若确有旧代码直接写 .d / .len / .neg, 在 include 之前
//   #define GJ_OPEN_MEMBERS 1 即可退回 public 形态。
#ifndef GJ_OPEN_MEMBERS
#define GJ_OPEN_MEMBERS 0
#endif

// ---- u32 vector pooling allocator (reduces repeated large allocation/page-fault cost) ----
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

struct BigInt {
    static const int CAP = GJ_CAP;
#if GJ_OPEN_MEMBERS
public:
#else
private:
#endif
    u32vec d;   // d[1..len], 每格 9 位十进制, 低位在前; d[0] 不用
    int  len;                      // limb 个数 (不是十进制位数!)
    bool neg;

public:
    // 库内算法的受控访问口 (v5.0)。只给本文件用, 不是用户 API。
    // 嵌套类可以访问外层类的私有成员, 所以这里不需要 friend。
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

    bool isZero() const { return len == 1 && d[1] == 0; }
    int  isOdd() const  { return (int)(d[1] & 1u); }   // 1e9 是偶数, 余数就是奇偶
    int  isOne() const  { return len == 1 && d[1] == 1; }
    int  digits() const;                               // 十进制位数 (不含符号)
    std::string str() const;
    void dump() const { std::cout << str() << std::endl; }

    // 不变量自检。只在调试/断言里调用 (O(len)); 返回 false 说明有人直接改了字段。
    bool valid() const {
        if (len < 1) return false;
        if ((int)d.size() <= len) return false;
        for (int i = 1; i <= len; i++)
            if (d[(std::size_t)i] >= 1000000000u) return false;   // 1e9 = BASE
        if (len > 1 && d[(std::size_t)len] == 0) return false;    // 高 limb 不该是 0
        if (neg && isZero()) return false;                        // 没有 -0
        return true;
    }
};

// ---------- 基本运算 (函数形式) ----------
inline int    cmpAbs(const BigInt &a, const BigInt &b);
inline int    cmp   (const BigInt &a, const BigInt &b);
inline BigInt add   (const BigInt &a, const BigInt &b);
inline BigInt sub   (const BigInt &a, const BigInt &b);
inline BigInt mul   (const BigInt &a, const BigInt &b);
inline BigInt mulSqr(const BigInt &a);
inline BigInt div   (const BigInt &a, const BigInt &b);
inline BigInt mod   (const BigInt &a, const BigInt &b);
inline BigInt pow   (const BigInt &a, const BigInt &b);

// ---------- 运算符 ----------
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

// ---------- 复合赋值 / 自增自减 / 一元正号 ----------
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
inline BigInt  operator+(const BigInt &a)           { return a; }   // 一元正号

// ---------- 小查询 / 小工具 ----------
inline bool IsZero(const BigInt &x)     { return x.isZero(); }
inline bool IsOne(const BigInt &x)      { return x.isOne(); }
inline bool IsEven(const BigInt &x)     { return !x.isOdd(); }
inline bool IsOdd(const BigInt &x)      { return x.isOdd() != 0; }
inline bool IsPositive(const BigInt &x) { return !BigInt::Priv::N(x) && !x.isZero(); }
inline bool IsNegative(const BigInt &x) { return BigInt::Priv::N(x)  && !x.isZero(); }
inline int  Sign(const BigInt &x)       { return x.isZero() ? 0 : (BigInt::Priv::N(x) ? -1 : 1); }
inline int  DigitCount(const BigInt &x) { return x.digits(); }   // 十进制位数 (不含符号)
inline int  DigitSum(const BigInt &x);                           // 数位和 (不含符号)
inline BigInt Abs(const BigInt &x) { return abs(x); }
inline BigInt Min(const BigInt &a, const BigInt &b) { return cmp(a, b) <= 0 ? a : b; }
inline BigInt Max(const BigInt &a, const BigInt &b) { return cmp(a, b) >= 0 ? a : b; }
inline void   Swap(BigInt &a, BigInt &b) { std::swap(a, b); }
inline std::string ToString(const BigInt &x) { return x.str(); }
inline BigInt ToBigInt(const std::string &s) { return BigInt(s); }

// 容错解析: 不抛异常, 成功返回 true 并把结果写入 out
inline bool TryParse(const std::string &s, BigInt &out) {
    try { out = BigInt(s); return true; } catch (...) { return false; }
}
// 解析失败时用 def 兜底
inline BigInt ParseOr(const std::string &s, const BigInt &def) {
    BigInt v;
    return TryParse(s, v) ? v : def;
}

// 字面量: "123456789012345678901234567890"_bi
inline BigInt operator""_bi(const char *s, std::size_t) { return BigInt(std::string(s)); }

inline std::ostream &operator<<(std::ostream &os, const BigInt &x);
inline std::istream &operator>>(std::istream &is, BigInt &x);

// ---------- 字符串接口 (出错时返回 "ERR: ..." 而不抛异常) ----------
inline std::string Plu(const std::string &a, const std::string &b);
inline std::string Sub(const std::string &a, const std::string &b);
inline std::string Mul(const std::string &a, const std::string &b);
inline std::string Div(const std::string &a, const std::string &b);
inline std::string Mod(const std::string &a, const std::string &b);
inline std::string Pow(const std::string &a, const std::string &b);

// ---------- 拼音别名 ----------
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

// ---------- 附加数论 / 组合工具 (受 GJ_ENABLE_EXTENDED 控制) ----------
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
#endif   // GJ_ENABLE_EXTENDED
// 一次同时得到商和余数 (比分别调用 div / mod 快一倍)
inline std::pair<BigInt, BigInt> DivMod(const BigInt &a, const BigInt &b);
inline bool DivMod(const std::string &a, const std::string &b,
                   std::string &q, std::string &r);

// ============================================================
//  内部基础工具
// ============================================================
namespace GJ_ {

typedef long long          i64;
typedef unsigned long long u64;
typedef unsigned int       u32;

const u32 BASE     = 1000000000u;   // 1e9: 每格 9 位十进制
const int BASEDIG  = 9;

// 把 d 扩容到至少 need 个元素 (下标 0..need-1)
inline void ensure(u32vec &d, int need) {
    if ((int)d.size() < need) d.resize((std::size_t)need, 0);
}
inline void ensureRaw(u32vec &d, int need) {
    if ((int)d.size() < need) d.resize((std::size_t)need);
}

// 去掉高位多余的 0
inline void trim(BigInt &x) {
    while (BigInt::Priv::L(x) > 1 && BigInt::Priv::D(x)[BigInt::Priv::L(x)] == 0) BigInt::Priv::L(x)--;
    if (x.isZero()) BigInt::Priv::N(x) = false;
}

inline BigInt absVal(const BigInt &a) { BigInt r = a; BigInt::Priv::N(r) = false; return r; }

inline BigInt zero() { return BigInt(); }
inline BigInt one()  { return BigInt(1); }
inline BigInt two()  { return BigInt(2); }

// 溢出检查: 需要 need 个 limb 时确认不超过 CAP
inline void checkCap(int need, const char *what) {
    if (need + 2 >= BigInt::CAP)
        throw std::overflow_error(std::string("GJDJF: overflow (") + what + ")");
}

// 面向用户的结果上限检查 (单位: 十进制位)。v4.1 起在 mul / pow 等入口真正调用。
inline void checkResult(long long needDigits, const char *what) {
    if (needDigits > (long long)GJ_RESULT_CAP)
        throw std::overflow_error(std::string("GJDJF: result exceeds ")
                                  + std::to_string((long long)GJ_RESULT_CAP)
                                  + " digits (" + what + ")");
}

// 单个 limb 的十进制位数 (1..9)
inline int limbDigits(u32 v) {
    int k = 1;
    while (v >= 10u) { v /= 10u; k++; }
    return k;
}

// 10^0 .. 10^9
inline u32 pow10u(int k) {
    static const u32 t[10] = {1u,10u,100u,1000u,10000u,100000u,
                              1000000u,10000000u,100000000u,1000000000u};
    return t[k];
}

// BASE^k
inline BigInt powBaseLimb(int k) {
    BigInt r;
    GJ_::ensure(BigInt::Priv::D(r), k + 2);
    BigInt::Priv::L(r) = k + 1;
    BigInt::Priv::D(r)[k + 1] = 1;
    return r;
}

// x * 10^k
inline BigInt shiftL10(const BigInt &x, int k);
// x / 10^k (向零截断)
inline BigInt shiftR10(const BigInt &x, int k);
// x % 10^k
inline BigInt lowDigits(const BigInt &x, int k);
// x * 小整数 (|m| < 2^63)
inline BigInt mulSmall(const BigInt &a, i64 m);
// 取最高 t 位十进制数字 (t <= 18), sh 返回被截掉的位数
inline u64 topDigits(const BigInt &x, int t, int &sh);
// x 能否安全放进 u64
inline bool fitsU64(const BigInt &x, u64 &out);
// 单 limb 除数 (< 1e9) 的长除
inline void divmodSmall(const BigInt &a, u32 m, BigInt &q, u32 &rem);

} // namespace GJ_

// ============================================================
//  构造 / 输出
// ============================================================
inline int BigInt::digits() const {
    if (len == 1 && d[1] == 0) return 1;
    return (len - 1) * GJ_::BASEDIG + GJ_::limbDigits(d[len]);
}

inline BigInt::BigInt(long long v) : len(1), neg(false) {
    // v6: 先算需要的 limb 数再一次性分配, 免掉 v5 的 "assign(2,0) + ensure 扩容"
    // 两次分配 (每个 BigInt 少一次 realloc/memmove)。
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
    d.assign((std::size_t)m + 2, 0);      // v6: 一次性分配到位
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

// str(): O(n) 直出 —— 每格固定补 9 位, 不需要任何除法
inline std::string BigInt::str() const {
    std::string r;
    r.reserve((std::size_t)digits() + 2);
    if (neg && !isZero()) r += '-';
    char buf[16];
    {   // 最高一格不带前导 0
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

// ============================================================
//  比较 / 加减
// ============================================================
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

// BigInt * 小整数 (O(n))。乘法器按两个 limb 拆开, |m| < 1e18 都不会溢出:
// 每个 limb 乘 m_lo / m_hi 都 < 1e18, 加进位仍 < 2^64。
inline BigInt mulSmall(const BigInt &a, i64 m) {
    if (m == 0 || a.isZero()) return BigInt();
    bool mneg = m < 0;
    u64 um = mneg ? (u64)(-(m + 1)) + 1ULL : (u64)m;
    u32 lo = (u32)(um % (u64)BASE);
    u32 hi = (u32)(um / (u64)BASE);          // um < 1e18 -> hi < 1e9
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
    BigInt::Priv::N(r) = (BigInt::Priv::N(a) != mneg) && !r.isZero();
    return r;
}

// x * 10^k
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

// x / 10^k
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

// x % 10^k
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
    if (q + 1 > BigInt::Priv::L(x)) return x;          // 全部位都在 10^k 以内
    BigInt r;
    ensure(BigInt::Priv::D(r), q + 4);
    BigInt::Priv::L(r) = q + 1;
    for (int i = 1; i <= q; i++) BigInt::Priv::D(r)[i] = BigInt::Priv::D(x)[i];
    BigInt::Priv::D(r)[q + 1] = BigInt::Priv::D(x)[q + 1] % pow10u(sft);
    trim(r);
    BigInt::Priv::N(r) = BigInt::Priv::N(x) && !r.isZero();
    return r;
}

// 取最高 t 位十进制数字 (t <= 18)。用于 Lehmer 与浮点估算。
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

// x 能否放进 u64 (非负, 最多 2 个 limb = 18 位)
inline bool fitsU64(const BigInt &x, u64 &out) {
    if (BigInt::Priv::N(x) || BigInt::Priv::L(x) > 2) return false;
    u64 v = 0;
    for (int i = BigInt::Priv::L(x); i >= 1; i--) v = v * (u64)BASE + (u64)BigInt::Priv::D(x)[i];
    out = v;
    return true;
}

} // namespace GJ_
// ============================================================
//  乘法
//    小规模: 竖式 (u64 累加, 边乘边进位)
//    大规模: 3 模数 NTT + CRT
//      base = 1e9 之后单个卷积系数可达 min(len)*1e18,
//      一个 1e9 量级的模数装不下, 必须三个素数联立:
//          998244353 (2^23) / 469762049 (2^26) / 167772161 (2^25)
//      乘积 7.87e25, 能容纳 5e7 个 limb 的卷积 (即 4.5 亿位),
//      远超本库的 5e6 limb 上限。
//      v6: minlen <= 468 时 P1*P2 已经够装下所有系数, 只用两个素数,
//          省掉 1/3 的变换量 (这一段正是 4 千位以内大数乘法的主场)。
// ============================================================
namespace GJ_NTT {

typedef unsigned int       u32;
typedef unsigned long long u64;

const u32 P1 = 2013265921u;     // 15*2^27+1, 原根 31
const u32 P2 = 2281701377u;     // 17*2^27+1, 原根 3
const u32 P3 = 3489660929u;     // 13*2^28+1, 原根 3
const u32 PRIMITIVE_ROOT = 3u;  // 兼容旧引用
const u32 P1_ROOT = 31u;
const u32 P2_ROOT = 3u;
const u32 P3_ROOT = 3u;
const int MAX_NTT_LOG = 27;      // 三素数均支持到 2^27

template<u32 P>
inline u32 pwmod(u64 a, u64 e) {
    u64 r = 1 % (u64)P;
    a %= (u64)P;
    while (e) { if (e & 1) r = r * a % P; a = a * a % P; e >>= 1; }
    return (u32)r;
}

// ------------------------------------------------------------
//  变换引擎
//    正向 DIF (自然序 -> 位反序), 逆向 DIT (位反序 -> 自然序),
//    中间的点乘在位反序域里做, 全程不需要位反转置换。
//    旋转因子表只在 n <= GJ_NTT_CACHE_LIMIT 时缓存;
//    更大的 n 不建表 (省 4n 字节), 代价是每个蝶形多一次模乘。
//
//  v6.0 的两处改动 (结果与 v5 逐位相同, 只是更快):
//  1) 相邻两级融合成一次访存 (等价 radix-4)。读数/写数各从 2n 次降到 n 次,
//     模乘次数完全不变, 等于把访存流量砍一半。
//  2) 最内层循环改成"指针随 k 步进", 顺序访问旋转因子, 不再跨 stride 跳。
// ------------------------------------------------------------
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

    // 单级 DIF: len = n >> s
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

    // 融合两级: 本级 len = L = 2^logL, 下一级 len = L/2 (要求 logL >= 2)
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

    // 单级 DIT: len = 2^s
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

    // 融合两级 DIT: 本级 len = L = 2^logL, 下一级 len = 2L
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
    // 四级融合 radix-16 DIF: 同时处理 len=L, L/2, L/4, L/8 (要求 logL >= 4)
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

    // 负向 DIT: 从 s 开始连续 4 级 (要求 logn-s+1 >= 4)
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
    // 正向 DIF: 输入自然序, 输出位反序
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

    // 逆向 DIT: 输入位反序, 输出自然序, 未乘 1/n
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

// v4.1 线程安全: 旋转因子表按线程各缓存一份 (thread_local)。
// 原来是一个全局 static Engine, 多线程同时 build() 会互相破坏。
// 代价是每个参与大数乘法的线程各占一份表 (上限见 GJ_NTT_CACHE_LIMIT)。
template<u32 P, u32 G>
inline Engine<P, G> &engine() { static thread_local Engine<P, G> e; return e; }

// v6: 每次 mul 的工作缓冲池 (线程各一份, 容量只增不减)。
// 用 busy 标记防止同线程重入时两处同时用同一批缓冲。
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

// v4.1: 原来这里还有 bufA/bufB/res1/res2 四个全局静态工作缓冲, 多线程并发
// mul() 会互相踩内存 (实测 4 线程 1600 次乘法错 175 次)。已删除,
// 改为 mulCore 内部的局部 vector, 每次调用独立分配、返回即释放。

// ------------------------------------------------------------
//  CRT 常数 (用 Garner 三步合并, 全程 64 位, 不需要 128 位)
// ------------------------------------------------------------
struct Crt {
    u32 p12lo;          // P1*P2 mod 1e9
    u64 p12hi;          // floor(P1*P2 / 1e9), 可能超过 u32
    u32 inv1_2;         // P1^-1 mod P2
    u32 inv12;          // (P1*P2)^-1 mod P3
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

// v4.1: C++11 起函数内 static 的初始化本身是线程安全的,
// 原来的 "static bool inited" 手写懒初始化是数据竞争, 已去掉。
inline const Crt &crt() {
    static const Crt c = makeCrt();
    return c;
}

// ------------------------------------------------------------
//  装载: limb 值域是 [0,1e9), 而 P2/P3 都小于 1e9,
//  不取模会让蝶形里的"加一次减一次"失效, 必须逐个规约。
// ------------------------------------------------------------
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

} // namespace GJ_NTT

// 竖式乘法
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
// ------------------------------------------------------------
//  CUDA 运行时接线
//    只在 GJ_ENABLE_CUDA=1 且 gjcuda_* 已链接进程序时才有意义。
//    设计原则: 任何一步出问题 (没有 GPU / 显存不够 / 驱动报错) 都
//    静默回退 CPU, 绝不让 GPU 变成正确性或稳定性的风险点。
// ------------------------------------------------------------
namespace GJ_ {

// 进程级开关: 1 = 允许用 GPU (默认), 0 = 强制全 CPU。
// 状态放在 .cu 里 (gjcuda_g_enabled), 这里一律通过函数读写:
// 头文件里的 inline 代码每个 TU 一份, 直接摸外部变量的写法在 MSVC 下
// 偶尔会被优化成读一份陈旧的值, 走函数调用最稳。
inline bool cudaSwitchOn() { return gjcuda_enabled() != 0; }
inline void cudaSetSwitch(bool on) { gjcuda_set_enabled(on ? 1 : 0); }

// 每线程一份可用性缓存, 免得每次乘法都试一次 cudaGetDeviceCount
struct CudaState {
    int probed;     // 是否已探过设备
    int usable;     // 1 = 可用
    int fails;      // 连续失败次数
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

// 用 GPU 算一次乘法。成功返回 true; 任何失败都返回 false 让调用方回退,
// 连续失败 3 次就彻底熄火 (之后整条线程都走 CPU, 不再浪费探测时间)。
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


// 高半积: 只返回 highLimbs(a*b, drop) 的部分, 减少 D2H 与主机侧拷贝。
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
}} // namespace GJ_
#endif

inline BigInt mulCore(const BigInt &a, const BigInt &b, bool square);
// 超大数乘法: 按 limb 分块, 每块卷积仍走现有 NTT 上限内的 GPU 乘法, 结果按块移位累加。
inline BigInt mulSplitChunks(const BigInt &a, const BigInt &b, bool square) {
    using namespace GJ_;
    const int la = BigInt::Priv::L(a), lb = BigInt::Priv::L(b);
    int need = la + lb;
    checkCap(need + 4, "mulSplit");
    const int B = 1 << 22;                 // 每块 4,194,304 limb, 两块卷积正好 2^23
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
// ------------------------------------------------------------
//  CPU 2 素数路径: base=10^6 系数, P1*P2 足够覆盖卷积系数
//    minlen <= 4,500,000 时 minlen*(1e6)^2 < P1*P2 (4.59e18)
//    相比 base=1e9 的 3 素数, NTT 次数从 9 降到 6 (非平方)
// ------------------------------------------------------------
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
// ------------------------------------------------------------
//  单 64 位素数 NTT: P64 = k*2^25+1 > 4.5e18, 一次 NTT 直接覆盖
//  base=10^6 的全部卷积系数 (minlen<=4.5M), 仅需 3 次变换。
//  全程 Montgomery 64 位模乘, 输出转普通域后直接做 base 1e6 进位。
// ------------------------------------------------------------
static const u64 P64 = 9223372034170421249ULL;  // 34359738358*2^28+1
static const u64 W64 = 3311948905571585934ULL;   // 阶 2^28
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
    // radix-32 融合 5 级 (低寄存器实现: 第一级后拆成两个 16 点块)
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
    // radix-8 融合 3 级 (logL >= 3)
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

    // radix-4 融合 2 级 (logL >= 2)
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

    // 素数 1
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

    // 素数 2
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

    // Garner 两素数合成 + base 1e6 进位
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
// NTT 主体。square = true 表示 a 与 b 是同一串, 只做一次正向变换。
inline BigInt mulCore(const BigInt &a, const BigInt &b, bool square) {
    using namespace GJ_NTT;
    int need = BigInt::Priv::L(a) + BigInt::Priv::L(b);
    GJ_::checkCap(need + 1, "mul");
    int n = 1;
    while (n < need) n <<= 1;
    // 防御性检查: 单次卷积系数上界 = min(len) * (1e9-1)^2。
    // 默认 GJ_CAP = 4,444,445 limb 时上界约 4.45e24, 而 P1*P2*P3 约 7.87e25,
    // 三个模数必然够用 —— 所以这条在默认配置下不可能触发。保留它只是为了
    // 有人把 GJ_CAP 调大到 7.8e7 limb 以上时能立刻报错, 而不是静默算错。
    int mn = std::min(BigInt::Priv::L(a), BigInt::Priv::L(b));
    {
        long double bound = (long double)mn * 1e18L;
        long double lim = (long double)P1 * (long double)P2 * (long double)P3;
        if (bound >= lim) throw std::overflow_error("GJDJF: NTT coefficient overflow");
    }

#if GJ_ENABLE_CUDA
    // v6: 规模够大就交给 GPU (失败则静默回退 CPU)
    if (n >= GJ_CUDA_MIN_LIMBS) {
        BigInt g;
        if (GJ_::cudaMulLimbs(a, b, square, g)) return g;
    }
#endif
    // v6: 两个素数够装下全部系数? (minlen * (1e9-1)^2 < P1*P2, 即 minlen <= 468)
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

    // v6: 工作缓冲按线程复用。v4.1~v5 每次 mul 都新建 4 个 vector
    // (大 n 时是 4 次 malloc + 4 次 memset)。池子容量只增不减, 同一线程里
    // 反复做大数乘法时分配开销降到 0; 万一同线程重入 (理论上不该发生),
    // 自动退回局部缓冲, 不会互相踩。
    Pool &pl = pool();
    bool usePool = !pl.busy;
    if (usePool) pl.busy = true;
    PoolRelease::Guard guard(usePool ? &pl.busy : 0);
    u32vec lA, lB, lR1, lR2;
    u32vec &A  = usePool ? pl.A  : lA;
    u32vec &B  = usePool ? pl.B  : lB;
    u32vec &R1 = usePool ? pl.R1 : lR1;
    u32vec &R2 = usePool ? pl.R2 : lR2;

    // ---- 素数 1 ----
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

    // ---- 素数 2 ----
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

    // ---- 素数 3 (v6: minlen <= 468 时不需要, 算完直接参与合并, 不再另存) ----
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

    // ---- Garner 合并 + 进位 (一趟走完) ----
    // 注: 这里原来的写法是先算低位、再算中位、再算高位, 一个进位链要
    // 把 x12 和 p12*t2 各拆两半, 用 4 次除法。v6 改成先拼出完整的
    // "低 9 位、中 9 位、高 9 位"三个数字 (c0/c1/c2), 再统一进位:
    // 每系数只有 2 次除法加 1 次比较, 比原来少一半的除法。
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
        u64 x12 = (u64)r1 + (u64)P1 * t1;               // < 4.69e17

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
            u64 lo = (u64)c.p12lo * t2;                 // < 1.67e17
            u64 hi = (u64)c.p12hi * t2;                 // < 7.87e16
            u64 v  = x12 + lo;                          // < 6.36e17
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
    // v4.1: 结果位数下界 = digits(a)+digits(b)-1, 超过 GJ_RESULT_CAP 直接拒绝。
    // 用下界而不是上界, 保证不会把合法的结果误判成溢出。
    GJ_::checkResult((long long)a.digits() + (long long)b.digits() - 1, "mul");
    if (&a == &b) return mulSqr(a);                 // 同一个对象, 走平方路径
    if (std::min(BigInt::Priv::L(a), BigInt::Priv::L(b)) < GJ_NTT_THRESHOLD) return mulSchool(a, b);
    return mulCore(a, b, false);
}

// 平方: 只做一次正向变换, 比 mul(a, a) 少 1/3 的变换量
inline BigInt mulSqr(const BigInt &a) {
    if (a.isZero()) return BigInt();
    GJ_::checkResult(2LL * a.digits() - 1LL, "sqr");   // 同上, 用下界
    if (BigInt::Priv::L(a) < GJ_NTT_THRESHOLD) return mulSchool(a, a);
    return mulCore(a, a, true);
}

// ============================================================
//  除法
//    Knuth 算法 D (base 1e9, 归一化后 64 位估商)
// ============================================================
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

// a, b >= 0, b > 0, |a| >= |b|
inline void divmodAbs(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    using namespace GJ_;
    if (BigInt::Priv::L(b) == 1) {
        u32 rem = 0; BigInt qq;
        divmodSmall(a, BigInt::Priv::D(b)[1], qq, rem);
        q = qq;
        r = BigInt((i64)rem);
        return;
    }
    const int n = BigInt::Priv::L(b), m = BigInt::Priv::L(a) - n;
    const u64 B9 = (u64)BASE;
    u32 dn = (u32)(B9 / ((u64)BigInt::Priv::D(b)[n] + 1));      // 1 .. 1e9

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
        if (t < 0) {                       // 商估大了一, 加回一次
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

    // 余数: 反归一化 (除以 dn)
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

// ------------------------------------------------------------
//  分治除法 (Burnikel-Ziegler)
//    只用乘法与小除法, 递归深度 O(log n), 配合 NTT 乘法后
//    整体复杂度 O(M(n) log n), 大数除法不再退化成 O(n^2)。
//    末尾有一次恒等式校验: 万一失配就回退到 Knuth, 保证结果永远正确。
// ------------------------------------------------------------
#ifndef GJ_BZ_THRESHOLD
#define GJ_BZ_THRESHOLD 64        // limb 数: 到这个规模才走分治
#endif
#ifndef GJ_BZ_BASE
#define GJ_BZ_BASE 32             // 递归到该 limb 数改用 Knuth
#endif

inline bool &bzFailed() { static thread_local bool f = false; return f; }

inline BigInt limbShift(const BigInt &x, int k) {          // x * B^k
    BigInt y;
    if (x.isZero()) return y;
    ensure(BigInt::Priv::D(y), BigInt::Priv::L(x) + k + 3);
    for (int i = 1; i <= BigInt::Priv::L(x) + k + 2; i++) BigInt::Priv::D(y)[i] = 0;
    for (int i = 1; i <= BigInt::Priv::L(x); i++) BigInt::Priv::D(y)[i + k] = BigInt::Priv::D(x)[i];
    BigInt::Priv::L(y) = BigInt::Priv::L(x) + k;
    return y;
}

inline BigInt lowLimbs(const BigInt &x, int k) {           // x mod B^k
    BigInt y;
    int t = std::min(BigInt::Priv::L(x), k);
    if (t <= 0) return y;
    ensure(BigInt::Priv::D(y), t + 2);
    for (int i = 1; i <= t; i++) BigInt::Priv::D(y)[i] = BigInt::Priv::D(x)[i];
    BigInt::Priv::L(y) = t;
    trim(y);
    return y;
}

inline BigInt highLimbs(const BigInt &x, int k) {          // x / B^k
    if (BigInt::Priv::L(x) <= k) return BigInt();
    BigInt y;
    int t = BigInt::Priv::L(x) - k;
    ensure(BigInt::Priv::D(y), t + 2);
    for (int i = 1; i <= t; i++) BigInt::Priv::D(y)[i] = BigInt::Priv::D(x)[i + k];
    BigInt::Priv::L(y) = t;
    trim(y);
    return y;
}

inline void highLimbsInto(const BigInt &x, int k, BigInt &y) {   // y = x / B^k, 复用 y 容量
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
inline void highLimbsInPlace(BigInt &x, int k) {                // x /= B^k, 原地, 无分配
    int lx = BigInt::Priv::L(x);
    if (lx <= k) { x = BigInt(); return; }
    int t = lx - k;
    u32vec &dx = BigInt::Priv::D(x);
    for (int i = 1; i <= t; i++) dx[(std::size_t)i] = dx[(std::size_t)(i + k)];
    BigInt::Priv::L(x) = t;
    trim(x);
}
inline void bzD3n2n(const BigInt &A, const BigInt &B, int n, BigInt &Q, BigInt &R);

// A < B * B^n, B 归一化 (最高 limb >= BASE/2), B.len = n
inline void bzD2n1n(const BigInt &A, const BigInt &B, int n, BigInt &Q, BigInt &R) {
    if (cmpAbs(A, B) < 0) { Q = BigInt(); R = A; return; }
    if (n < GJ_BZ_BASE) { divmodAbs(A, B, Q, R); return; }
    if (n & 1) {                                            // 奇数长度: 两边各补一个 limb 变偶数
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

// A < B * B^(n/2), B.len = n (偶数), 商 <= n/2 个 limb
inline void bzD3n2n(const BigInt &A, const BigInt &B, int n, BigInt &Q, BigInt &R) {
    const int half = n >> 1;
    BigInt a12 = highLimbs(A, half);
    BigInt a3  = lowLimbs(A, half);
    BigInt a1  = highLimbs(A, 2 * half);      // 高 half 个 limb
    BigInt b1  = highLimbs(B, half);
    BigInt b2  = lowLimbs(B, half);

    BigInt Qh, Rh;
    if (cmpAbs(a1, b1) < 0) {
        bzD2n1n(a12, b1, half, Qh, Rh);
    } else {
        Qh = subAbs(limbShift(BigInt(1), half), BigInt(1));   // B^half - 1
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

// a, b > 0, |a| >= |b|  (不做校验的原始版, 供调试与内部使用)
inline void divmodBZraw(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    bzFailed() = false;
    u32 k = (u32)((u64)BASE / ((u64)BigInt::Priv::D(b)[BigInt::Priv::L(b)] + 1));         // 1 .. 5e8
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
    {   // 除以归一化因子, 商不变, 余数精确可除尽
        BigInt rr; u32 rem = 0;
        divmodSmall(R, k, rr, rem);
        R = rr;
    }
    q = Q; r = R;
}

inline long long &bzFallbackCount() { static thread_local long long c = 0; return c; }

// 带校验的对外版本: 失配即回退 Knuth (正确性优先)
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

// 统一入口: 小规模走 Knuth, 大规模走分治
// ---------------------------------------------------------------
//  牛顿倒数除法 (v6.2)
//    先用倍增牛顿求 R ~ floor(B^(n+m)/b)，再按 n 个 limb 分块算商，
//    每块一次 mul 估商、一次 mul 校验并修正。把 O(log) 次中等乘法
//    换成常数次大乘法，在 GPU 上尤其明显。
// ---------------------------------------------------------------
#ifndef GJ_DIVNEWTON_MIN
#define GJ_DIVNEWTON_MIN 2000
#endif

inline BigInt topLimbs(const BigInt &x, int t) {
    int l = BigInt::Priv::L(x);
    if (t >= l) return x;
    if (t <= 0) return BigInt();
    return highLimbs(x, l - t);
}

// k>0 右移 k limb, k<0 左移
inline BigInt shiftLimbs(const BigInt &x, int k) {
    if (k == 0) return x;
    if (k > 0) return highLimbs(x, k);
    return limbShift(x, -k);
}

// R ~ floor(B^(n+m)/b)；最低 12 个 limb 不作保证
// R ~ floor(B^(n+m-1)/b)，len(R) <= m；最低若干 limb 不作保证
inline bool recipApprox(const BigInt &b, int n, int m, BigInt &R) {
    int t0 = (n < 6) ? n : 6;
    BigInt seedR;
    divmodAbs(powBaseLimb(t0 + 2), topLimbs(b, t0), R, seedR);
    if (R.isZero()) return false;
    int k = 3;                                 // 种子 R ~ B^(n+2)/b, 对应精度 3
    while (k < m) {
        int k2 = 2 * k - 2;                    // 误差平方: 绝对误差 B^(k2-2k+2) <= 1
        if (k2 > m) k2 = m;
        if (k2 <= k) return false;
        if (k2 < m) {
            // 避开下一级平方刚好跨过 2 的幂边界 (NTT 长度会翻倍)
            long long T = 2LL * k2 - 1, P = 1;
            while (P * 2 <= T) P *= 2;
            if (T > P && T - P <= 64) { int alt = (int)(P / 2); if (alt > k) k2 = alt; }
        }
        int tc = (k2 < n) ? k2 : n;
        int s  = tc + 2 * k - k2 - 1;          // y = floor(b_top * R^2 / B^s)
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
// a,b > 0 且 |a| >= |b|；返回 false 表示应回退旧路径
// 一次性估商: la <= 2n 时用 1 次截断乘 + 1 次乘, 取代逐块 (每块 2 次乘)
inline bool divmodSingle(const BigInt &a, const BigInt &b, BigInt &q, BigInt &r) {
    const int n  = BigInt::Priv::L(b);
    const int la = BigInt::Priv::L(a);
    const int need = la - n + 1;
    if (need <= 0) { q = BigInt(); r = a; return true; }
    const int m = need + 12;

    BigInt R;
    if (!recipApprox(b, n, m, R)) return false;

    // a 只取高 K 个 limb: 丢掉的低位对商的绝对误差 < B^(n+1-K) < 1
    int K = need + 30;
    if (K > la) K = la;
    BigInt ah = topLimbs(a, K);
    BigInt prod = mul(ah, R);
    int D = n + m - 1 - (la - K);        // prod 需右移 D 个 limb (R 标度 B^(n+m-1)/b)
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

} // namespace GJ_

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

// ============================================================
//  快速幂
// ============================================================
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

// v4.1: 用可移植写法替代 __builtin_clzll (MSVC 没有这个内建)。
// 只处理 >= 1 的值; 传 0 返回 0。
inline int bitLengthU64(u64 v) {
    int n = 0;
    while (v) { v >>= 1; n++; }
    return n;
}
} // namespace GJ_

inline BigInt pow(const BigInt &base, const BigInt &exp) {
    using namespace GJ_;
    if (BigInt::Priv::N(exp)) throw std::runtime_error("GJDJF: negative exponent");
    if (exp.isZero()) return one();
    if (base.isZero()) return BigInt();
    bool baseNeg = BigInt::Priv::N(base);
    BigInt b = absVal(base);
    if (b.isOne()) return (baseNeg && exp.isOdd()) ? BigInt(-1) : one();

    // 位数上限估算: digits(base^e) ~= e * log10(base) + 1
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
    if ((long double)e > maxExp)
        throw std::overflow_error("GJDJF: power result exceeds CAP digits");

    // 4 位滑动窗口: 预存 b^1, b^3, ..., b^15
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

// ============================================================
//  I/O
// ============================================================
inline std::ostream &operator<<(std::ostream &os, const BigInt &x) {
    os << x.str(); return os;
}
// v4.1: 解析失败不再抛异常, 改为置 failbit 并且不改动 x。
// 原实现直接抛 std::invalid_argument, "cin >> a" 遇到脏输入会让程序崩掉,
// 也和标准 iostream 的惯例不符。
inline std::istream &operator>>(std::istream &is, BigInt &x) {
    std::string s;
    if (!(is >> s)) return is;                  // 流已失败或读到 EOF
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

// ============================================================
//  字符串简易接口
// ============================================================
namespace GJ_ {
inline std::string wrap2(const std::string &a, const std::string &b,
                         BigInt (*fn)(const BigInt &, const BigInt &)) {
    try { BigInt x(a), y(b); return fn(x, y).str(); }
    catch (const std::exception &e) { return std::string("ERR: ") + e.what(); }
}
} // namespace GJ_

inline std::string Plu(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, add); }
inline std::string Sub(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, sub); }
inline std::string Mul(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, mul); }
inline std::string Div(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, div); }
inline std::string Mod(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, mod); }
inline std::string Pow(const std::string &a, const std::string &b) { return GJ_::wrap2(a, b, pow); }

// ============================================================
//  拼音别名
// ============================================================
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
// ============================================================
//  以下附加功能受 GJ_ENABLE_EXTENDED 控制 (默认开启)
// ============================================================
#if GJ_ENABLE_EXTENDED

namespace GJ_ {

// ---- 64 位原生模运算 (不用 __int128, 用移位加, 保证 32 位也能编) ----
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

} // namespace GJ_

// ------------------------------------------------------------
//  模幂
//    模数小于 2^63 且底数也放得下时走 64 位原生;
//    否则 "乘 + Knuth 取模" 配 4 位窗口。
//    (base=1e9 之后一次取模只要 O(n*m) 次 limb 运算, 通常比
//     预存 Barrett 倒数更划算, 所以这里不再单独维护倒数。)
// ------------------------------------------------------------
// ============================================================
//  GJ_RAW: 64 位 limb 内核 (base 2^64, u128 中间量)
//    "64 位 limb"迁移的第一块, 只覆盖幂模这条线:
//    表示与 BigInt 的 1e9 limb 一一对应 (每两个 1e9 limb 合成一个 64 位 limb),
//    只改分组, 不改数值。m 的 limb 数 <= 256 (约 4900 位) 时走这里。
//    乘法用学童 (O(n^2)), 归约用 Montgomery (CIOS), 全程无除法。
// ============================================================
namespace GJ_RAW {

typedef unsigned long long u64;
typedef unsigned __int128  u128;

static const u64 B9 = 1000000000ULL;

// BigInt(1e9 limb) -> 64 位 limb 数组 (低位在前, 无前导零)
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

// 64 位 limb 数组 -> BigInt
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

// a -= b (要求 a >= b), 就地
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

// -m0^{-1} mod 2^64 (m0 为奇数)
inline u64 negInvMod2_64(u64 m0) {
    u64 x = 1;
    for (int i = 0; i < 6; i++) x *= 2 - m0 * x;
    return (u64)(0 - x);
}

// t = a*b*R^{-1} mod m, R = 2^(64n); 输入 a,b 均为 n 个字, 输出 n 个字
// no-alloc CIOS: t must be an n+2 word buffer
// ===== array-level (mpn style) kernels : 64-bit limb, little endian =====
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
    u64 c = 0;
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

// dst[0..dn-1] += src[0..len-1]
inline void add_into(u64 *dst, int dn, int off, const u64 *src, int len) {
    u64 c = 0;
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

// dst[0..dn-1] -= src[off .. off+len-1]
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

// r[0..n-1] = a * b, returns high word
inline u64 mul_1(u64 *r, const u64 *a, u64 b, int n) {
    u64 c = 0;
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

// r[0..n-1] += a * b, returns carry
inline u64 addmul_1(u64 *r, const u64 *a, u64 b, int n) {
    u64 c = 0;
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

// r[0..n-1] -= a * b, returns borrow (division needs this)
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

// r[0..n+m-1] = a[0..n-1] * b[0..m-1]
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

// r[0..n+m-1] = a * b ; ws is a scratch area (>= 8*max(n,m)+128 words)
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

// r[0..2n-1] = a*b, Karatsuba (equal, even n)
inline void kara_impl(u64 *r, const u64 *a, const u64 *b, int n, u64 *ws) {
    if (n < KARA_TH || (n & 1)) { mul_basecase(r, a, n, b, n); return; }
    const int h = n / 2;
    u64 *sa = ws;                     // h+1
    u64 *sb = ws + (h + 1);           // h+1
    u64 *z1 = ws + 2 * (h + 1);       // 2h+2
    u64 *sub = z1 + (2 * h + 2);      // 閫掑綊鐢?
    zero_n(r, 2 * n);
    mul(r, a, h, b, h, sub);                      // z0 -> r[0..2h-1]
    mul(r + 2 * h, a + h, h, b + h, h, sub);      // z2 -> r[2h..4h-1]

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
    mul(z1, sa, h + 1, sb, h + 1, sub);           // (a0+a1)(b0+b1)
    sub_from(z1, 2 * h + 2, r, 0, 2 * h);         // - z0
    sub_from(z1, 2 * h + 2, r, 2 * h, 2 * h);     // - z2
    add_into(r, 4 * h, h, z1, 2 * h + 2);         // + z1 * 2^(64h)
}

// Montgomery reduction in place: t has >= 2n+2 words, result in t[n..2n-1]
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

} // namespace GJ_MPN

// Montgomery multiply: t is a (2n+4) word workspace, ws a (8n+256) word scratch
inline void montMulFast(const u64 *a, const u64 *b, u64 *t, const u64 *m, int n, u64 m0inv,
                        u64 *ws = 0) {
    std::vector<u64> autoWs;
    if (!ws) {
        autoWs.assign((std::size_t)(8 * n + 256), 0);
        ws = &autoWs[0];
    }
    GJ_MPN::zero_n(t, 2 * n + 4);
    GJ_MPN::mul(t, a, n, b, n, ws);          // product in t[0..2n-1]
    GJ_MPN::redc(t, m, n, m0inv);
    u64 hi = t[2 * n];                       // 结果可能占 n+1 个字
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

// compat wrapper
inline void montMul(const u64 *a, const u64 *b, std::vector<u64> &t,
                    const u64 *m, int n, u64 m0inv) {
    std::vector<u64> buf((std::size_t)(2 * n + 4), 0);
    std::vector<u64> ws((std::size_t)(8 * n + 256), 0);
    montMulFast(a, b, &buf[0], m, n, m0inv);
    t.assign((std::size_t)n, 0);
    for (int i = 0; i < n; i++) t[(std::size_t)i] = buf[(std::size_t)i];
    while (t.size() > 1 && t.back() == 0) t.pop_back();
}

// 2^bits mod m
inline std::vector<u64> pow2Mod(int bits, const std::vector<u64> &m) {
    if (m.size() == 1 && m[0] <= 1) return std::vector<u64>(1, 0);
    const int n = (int)m.size();
    std::vector<u64> r(1, 1);
    for (int i = 0; i < bits; i++) {
        // r = 2r
        u64 carry = 0;
        for (std::size_t j = 0; j < r.size(); j++) {
            u64 nx = r[j] << 1;
            u64 cb = r[j] >> 63;   // 进位必须取移位前的高位
            r[j] = nx | carry;
            carry = cb;
        }
        if (carry) r.push_back(carry);
        while (r.size() > 1 && r.back() == 0) r.pop_back();
        // 判 r >= m (允许长度不等)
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
            // r 长度可能比 m 多一个字, 按 n 位减, 多余的高字吸收借位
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

// base^exp mod m 走 64 位内核; 不适用返回 false
// base^exp mod m via 64-bit limbs + Montgomery CIOS + sliding window; false = not applicable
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

    const int W = 7;                      // sliding window width
    const int TS = 1 << (W - 1);           // table of odd powers: 2^(W-1)
    std::vector<u64> tab((std::size_t)TS * (std::size_t)n, 0);
    std::vector<u64> buf((std::size_t)(2 * n + 4), 0);
    std::vector<u64> ws((std::size_t)(8 * n + 256), 0);
    std::vector<u64> cur((std::size_t)n, 0), t0sq((std::size_t)n, 0), oneM((std::size_t)n, 0);

    // aM = a * R mod m ;  oneM = R mod m
    montMulFast(&A[0], &Rm2[0], &buf[0], &M[0], n, m0inv, &ws[0]);
    for (int i = 0; i < n; i++) tab[(std::size_t)i] = buf[i];              // aM^1
    montMulFast(&tab[0], &tab[0], &buf[0], &M[0], n, m0inv, &ws[0]);
    for (int i = 0; i < n; i++) t0sq[(std::size_t)i] = buf[i];             // aM^2
    for (int k = 1; k < TS; k++) {
        montMulFast(&tab[(std::size_t)(k - 1) * n], &t0sq[0], &buf[0], &M[0], n, m0inv, &ws[0]);
        for (int i = 0; i < n; i++) tab[(std::size_t)k * n + i] = buf[i];
    }
    oneM[0] = 1;   // 出 Montgomery 域要乘 1, 不是 R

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

} // namespace GJ_RAW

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

    {   // 64 位快路
        u64 ub = 0, um = 0, ue = 0;
        if (fitsU64(base, ub) && fitsU64(mm, um) && fitsU64(exp, ue)) {
            return BigInt((long long)powMod64(ub, ue, um));
        }
    }

    {   // 64 位 limb 内核 (base 2^64 + Montgomery), 只接中等规模
        BigInt ro;
        if (GJ_RAW::rawPowMod(base, exp, mm, ro)) return ro;
    }


    // 指数拆位 (LSB 在前)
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

// ============================================================
//  素性判定
//    v4.0: 小素数试除 + Miller-Rabin (12 个固定底)
//    v4.1: 大数再补一道强 Lucas, 构成 BPSW 级别的判定。
//          原因: 12 个固定底只保证 n < 318665857834031151167461
//          (24 位) 内确定; 超过就会被已知强伪素数骗过, 例如
//          318665857834031151167461 = 399165290221 * 798330580441,
//          3317044064679887385961981 = 1287836182261 * 2575672364521,
//          两个都会被 v4.0 判成素数。BPSW (MR + 强 Lucas)
//          至今没有任何已知反例, 是 64 位以上常规做法。
// ============================================================
namespace GJ_ {

// 雅可比符号 (a / n), n 必须是正奇数。返回 -1 / 0 / 1。
inline int jacobiSymbol(BigInt a, BigInt n) {
    if (!n.isOdd()) return 0;
    a = mod(a, n);
    if (BigInt::Priv::N(a)) a = add(a, n);
    int res = 1;
    while (!a.isZero()) {
        while (!a.isOdd()) {                       // 抽掉因子 2
            BigInt q; u32 rem = 0;
            divmodSmall(a, 2u, q, rem);
            a = q;
            // BASE = 1e9 是 8 的倍数, 所以 n mod 8 == d[1] mod 8
            u32 n8 = BigInt::Priv::D(n)[1] % 8u;
            if (n8 == 3u || n8 == 5u) res = -res;
        }
        BigInt t = a; a = n; n = t;                // 二次互反
        // BASE 也是 4 的倍数
        if ((BigInt::Priv::D(a)[1] % 4u == 3u) && (BigInt::Priv::D(n)[1] % 4u == 3u)) res = -res;
        a = mod(a, n);
        if (BigInt::Priv::N(a)) a = add(a, n);
    }
    return n.isOne() ? res : 0;
}

// x 归一到 [0, n)
inline BigInt normMod(const BigInt &x, const BigInt &n) {
    BigInt r = mod(x, n);
    if (BigInt::Priv::N(r)) r = add(r, n);
    return r;
}

// (x / 2) mod n, n 为奇数; x 取 [0, n)
inline BigInt halfMod(const BigInt &x, const BigInt &n) {
    BigInt t = x;
    if (t.isOdd()) t = add(t, n);                  // t+n 为偶数, 除以 2 即模 n 的一半
    BigInt q; u32 rem = 0;
    divmodSmall(t, 2u, q, rem);
    return q;
}

// 强 Lucas 测试 (Selfridge 参数 P=1, Q=(1-D)/4)。
// 只对正的奇数 n 调用。返回 true = 通过。
inline bool strongLucas(const BigInt &n) {
    // ---- 选 D: 5, -7, 9, -11, ... 使 Jacobi(D, n) = -1 ----
    BigInt Dabs(5);
    int sign = 1;                                  // >0: D=Dabs, <0: D=-Dabs
    BigInt D;
    for (int tries = 0; ; tries++) {
        BigInt Dv = (sign > 0) ? Dabs : sub(BigInt(), Dabs);
        int j = jacobiSymbol(Dv, n);
        if (j == 0) return cmpAbs(Dabs, n) == 0;   // gcd(D,n)>1: 只有 n==|D| 才是素数
        if (j == -1) { D = Dv; break; }
        Dabs = add(Dabs, two());
        sign = -sign;
        if (tries >= 63) {
            // 只有完全平方才会一直找不到 D, 这里做一次精确兜底
            BigInt r = Isqrt(n);
            return !(cmp(mulSqr(r), n) == 0);
        }
    }

    BigInt Q = div(sub(one(), D), BigInt(4));      // D ≡ 1 (mod 4), 整除
    BigInt Qm = normMod(Q, n);
    BigInt Dm = normMod(D, n);

    // ---- n+1 = dd * 2^s, dd 为奇数 ----
    BigInt dd = add(n, one());
    int s = 0;
    while (!dd.isOdd()) {
        BigInt q; u32 rem = 0;
        divmodSmall(dd, 2u, q, rem);
        dd = q; s++;
    }
    if (s == 0) return false;                      // n 为奇数时不可能

    std::vector<unsigned char> bits;               // dd 的二进制, LSB 在前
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

    // ---- 从 dd 的最高位往下算 U_dd, V_dd, Q^dd ----
    BigInt U = one(), V = one(), Qk = Qm;          // dd=1 时的初值 (P=1)
    for (int i = (int)bits.size() - 2; i >= 0; i--) {
        BigInt U2  = normMod(mul(U, V), n);                        // U_{2k}
        BigInt V2  = normMod(sub(mulSqr(V), mul(two(), Qk)), n);   // V_{2k}
        BigInt Qk2 = normMod(mulSqr(Qk), n);                       // Q^{2k}
        U = U2; V = V2; Qk = Qk2;
        if (bits[(std::size_t)i]) {
            BigInt Un = halfMod(normMod(add(U, V), n), n);              // (P*U+V)/2
            BigInt Vn = halfMod(normMod(add(mul(Dm, U), V), n), n);     // (D*U+P*V)/2
            U = Un; V = Vn;
            Qk = normMod(mul(Qk, Q), n);                                // Q^{2k+1}
        }
    }

    // ---- 强判定 ----
    if (U.isZero() || V.isZero()) return true;
    for (int r = 1; r < s; r++) {
        V  = normMod(sub(mulSqr(V), mul(two(), Qk)), n);
        Qk = normMod(mulSqr(Qk), n);
        if (V.isZero()) return true;
    }
    return false;
}

} // namespace GJ_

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
    // 12 个固定底在 n < 318665857834031151167461 (24 位) 内是确定性的;
    // 超过这个范围必须再加一道强 Lucas, 否则已知强伪素数会漏网 (v4.1)。
    if (n.digits() <= 23) return true;
    return strongLucas(n);
}

inline bool IsPrime(const std::string &s) {
    try { return IsPrime(BigInt(s)); }
    catch (...) { return false; }
}

// ============================================================
//  最大公约 (Lehmer 单字法)
//    两个数长度相同时, 各取最高 1 个 limb (9 位) 做单精度欧几里得,
//    把连乘出来的 2x2 矩阵一次性作用到两个大数上 (4 次 mulSmall + 2 次 add)。
//    长度不同时先做一次真取模 (商只有一两段, 代价 O(len))。
//    矩阵元限在 2^30 内, 单字量都在 1e9 内, 全程 i64 不溢出。
// ============================================================
// ============================================================
//  数论层: 扩展欧几里得 / 模逆 / Miller-Rabin 素性 / 下一个素数
//    都建立在已有的 powMod 与 divmod 之上, 不引入新的底层依赖。
// ============================================================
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

// a^-1 mod m; 不存在时返回 false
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

// Miller-Rabin: 先试小素数, 再用固定基 + 线性同余生成的补充基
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

// ============================================================
//  阶乘 / 组合数 (乘积树, 叶子先用 u64 攒到 1e18)
// ============================================================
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
            // n 太大, 但 k 很小时可以直接连乘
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

// ============================================================
//  开方
//    定精度倒数平方根牛顿: 求 Y ≈ B^P / sqrt(n), 迭代
//        y <- y * (3 - n*y*y) / 2
//    精度 p 与规模 P 同步翻倍, 全程只有乘法 (没有除法),
//    总代价是等比级数 (~2~3 次全尺寸乘法)。
//    末尾 s = floor(n*Y / B^P), 再用 s*s <= n < (s+1)*(s+1) 精确校正。
// ============================================================
namespace GJ_ {

// 取 x 的最高 t 个 limb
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

} // namespace GJ_

// 经典牛顿 x <- (x + n/x)/2: 慢, 但收敛可靠, 只当兜底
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

// highLimbs(a*b, drop), GPU 路径直接只回传高位段。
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

    const int L = (m + 1) / 2;            // 平方根的 limb 数
    const int H = (m - 1) / 2;
    const int needp = L + 8;              // 需要的有效 limb 数 (带 4 个余量)

    // ---- 初值: Y ≈ B^P / sqrt(n)，V ≈ B^(2P)/n 只需 n 顶部 2p+6 个 limb ----
    int p = (needp < 12) ? needp : 12;
    int P = p + H + 2;
    int T0 = 2 * p + 6;
    if (T0 > m) T0 = m;
    BigInt V = div(powBaseLimb(2 * P - m + T0), topLimbs(n, T0));
    BigInt Y = isqrtClassic(V);
    if (Y.isZero()) Y = one();

    // ---- 精度翻倍的定点牛顿: 每步只在 n 的顶部 O(pn) 个 limb 上算, 不碰全长 H ----
    BigInt ntReuse;
    int lastT = 0;
    while (p < needp) {
        int pn;
        if (2 * p >= needp) {
            pn = needp;
        } else if (4LL * p >= needp) {
            // 还剩两步: 枚举中间精度 q, 让两步的 NTT 长度尽量落在更小的 2 的幂档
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
                double baseC = stepCost(p, 0); // unused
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
        if (((m - T) & 1) != 0) T--;      // 保证 (m-T) 为偶数, 局部/全局标度对齐
        if (T < 4) return isqrtClassic(n);
        highLimbsInto(n, m - T, ntReuse);
        lastT = T;
        const BigInt &nt = ntReuse;
        int Lh = (T - 1) / 2;
        int Pl = p + Lh + 2;              // 本步局部 P = 全局 P - (m-T)/2
        int Pn = pn + Lh + 2;
        BigInt prod = mulHighShift(nt, mulSqr(Y), Pl);
        BigInt W;
        int Lz = BigInt::Priv::L(prod);   // prod 已是 Z = floor(原积 / B^Pl)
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
// ---- s = floor(n * Y / B^P) ≈ sqrt(n) ----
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

    // ---- 精确校正: 全靠 rem = n - s^2 的 O(n) 平移收尾, 不再做整宽除法 ----
    BigInt rem = sub(n, mulSqr(s));
    int guard = 0;
    while (BigInt::Priv::N(rem)) {              // s 偏大: s -= 1  <=>  rem += 2s - 1
        if (++guard > 64) return isqrtClassic(n);
        rem = add(rem, sub(add(s, s), one()));
        s = sub(s, one());
        if (s.isZero()) return isqrtClassic(n);
    }
    while (true) {                              // s 偏小: s += 1  <=>  rem -= 2s + 1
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

// ============================================================
//  类型层: 有理数 Rat (对应 GMP 的 mpq) 与十进制定点 Dec (对应 mpf)
//    Rat 恒为最简形式, 分母为正; Dec 用 sig / 10^scale 表示。
//    两者都只建立在 BigInt 之上, 不做隐式转换。
// ============================================================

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

// ------------------------------------------------------------
//  Dec: 定点十进制小数, 值 = sig / 10^scale, scale >= 0
//    加/减/乘/比较是精确的; 除法和开方按传入的位数截断 (向零)。
// ------------------------------------------------------------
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

// ============================================================
//  进制转换 (2..36)
//    分治: 预存 base^(2^L), 递归折半, O(M(n) log n)
// ============================================================
namespace GJ_ {
inline const char *digitChars() {
    return "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
}

// base 进制数字串 s[lo..hi) -> BigInt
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
        // actual index = padded index - lead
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
    if (n <= 9) {                    // 36^9 < 1e14, u64 装得下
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
    {   // base^(hi-mid)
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

// 递归把 x 写成 base 进制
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

} // namespace GJ_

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
    // v4.1: 空串/只有一个符号, 与 BigInt("") 保持一致 —— 抛异常而不是静默返回 0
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

// ============================================================
//  排序 / 查找
// ============================================================
inline std::vector<std::string> SortNum(std::vector<std::string> v) {
    std::vector<BigInt> t; t.reserve(v.size());
    for (size_t i = 0; i < v.size(); i++) t.push_back(BigInt(v[i]));
    std::sort(t.begin(), t.end(), [](const BigInt &a, const BigInt &b) { return cmp(a, b) < 0; });
    std::vector<std::string> r; r.reserve(t.size());
    for (size_t i = 0; i < t.size(); i++) r.push_back(t[i].str());
    return r;
}
// 前提: sortedV 必须已按"数值"升序排列 (通常是 SortNum 的输出)。
// 这是二分查找, 传进来的顺序不对不会报错, 只会静默返回错误的下标。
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

#endif   // GJ_ENABLE_EXTENDED

// ============================================================
//  类型转换 / 字符串小工具
// ============================================================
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
// v4.1: 原来用固定的 char buf[512]。double 最多 309 位够用, 但 long double
// 能到 ~4933 位, 超出的部分会被 snprintf 静默截断 (1e600L 只得到 511 位, 不报错)。
// 现在按 snprintf 的返回值扩容, 并显式拒绝 inf / nan。
inline BigInt double_to_bigint(double v) {
    if (!(v == v) || v == std::numeric_limits<double>::infinity()
                  || v == -std::numeric_limits<double>::infinity())
        throw std::invalid_argument("GJDJF: cannot convert non-finite double");
    std::vector<char> buf(64);
    for (;;) {
        int n = std::snprintf(&buf[0], buf.size(), "%.0f", v);
        if (n < 0) throw std::invalid_argument("GJDJF: cannot convert double");
        if ((std::size_t)n < buf.size()) break;
        buf.resize((std::size_t)n + 1);          // 需要 n+1 个字节 (含结尾 0)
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

// ============================================================
//  GPU 并行接口 (v6.0, 受 GJ_ENABLE_CUDA 控制)
//    库里的乘 / 平方 / 除 / 模 / 开方 / 阶乘 / 幂 在变换长度超过
//    GJ_CUDA_MIN_LIMBS 时会自动改走 GPU, 这里只提供查询、开关和
//    "一批乘法打包并行"的入口。
//    单独的 Gpu::MulBatch 才是 GPU 真正的并行形态: 一个 kernel 里
//    jobs 个任务 (blockIdx.z) 同时做, 而不是把一个乘法拆到多卡。
// ============================================================
#if GJ_ENABLE_CUDA
namespace Gpu {

// 有没有可用的 NVIDIA 设备 (会真的初始化一次 CUDA)
inline bool Available() { return gjcuda_probe() == 0; }
// GPU 自动分流当前是否开启 (默认开)
inline bool Enabled() { return GJ_::cudaSwitchOn(); }
// 手动开关: 关掉之后所有运算都在 CPU 上做, 已经算完的结果不受影响
inline void SetEnabled(bool on) { GJ_::cudaSetSwitch(on); }
inline void Disable() { GJ_::cudaSetSwitch(false); }
// 释放本线程占的显存 (旋转因子表 + 缓冲), 下次用到会自动重申请
inline void Release() { gjcuda_release(); }

// 一行人类可读的显卡信息; 没有可用 GPU 时返回 "GPU: none"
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

// 一批乘法: out[i] = A[i] * B[i], i < min(A.size(), B.size())
//   相同变换长度的任务自动打包进同一个 kernel, 用 blockIdx.z 区分任务,
//   所以这是"多个大数乘法同时跑"。maxJobs = 0 时按 GJ_CUDA_BATCH_MAX 分组。
//   返回成功算出的个数; -1 表示入参为空。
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

    // 先按"变换长度 n"归类: 只有 n 相同的任务才能塞进同一批
    std::vector<int> ns, ids, uniq;
    for (int i = 0; i < m; i++) {
        if (got[(size_t)i]) continue;
        int need = BigInt::Priv::L(A[i]) + BigInt::Priv::L(B[i]);
        int n = 1; while (n < need) n <<= 1;
        if (n > (1 << GJ_NTT::MAX_NTT_LOG)) continue;      // 交给 CPU (会按上限报错)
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
                if (rc != 0 || olens[(size_t)j] <= 0) continue;      // 留给 CPU 兜底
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

    // 兜底: GPU 没接、规模超限、或这批失败的任务, 一律 CPU 算
    for (int i = 0; i < m; i++) {
        if (got[(size_t)i]) continue;
        out[i] = mul(A[i], B[i]);
        okCount++;
    }
    return okCount;
}

}   // namespace Gpu
#endif

// ============================================================
//  功能清单 (v4.0)  —— 忘了函数叫什么就翻到这里
// ============================================================
// 1. 核心四则 (+ - * / % ^), 对象与字符串两种写法
//      add sub mul div mod pow        BigInt 进 BigInt 出 (出错抛异常)
//      Plu Sub Mul Div Mod Pow        字符串进字符串出 (出错返回 "ERR: ...")
//      jia jian cheng chu quyu chengfang / chengfang1   拼音别名, 同上
//      运算符 + - * / % ^ += -= *= /= %= ^= ++ -- 一元-(取负) 一元+(原样)
//      DivMod(a, b) -> pair<商, 余>   DivMod(a, b, q, r) -> bool
//      mulSqr(x)                      平方 (比 mul(x,x) 少一次正向变换)
// 2. 比较与判断
//      cmp cmpAbs  ==  !=  <  >  <=  >=
//      IsZero IsOne IsEven IsOdd IsPositive IsNegative Sign
//      Min Max Abs Swap
// 3. 输出与转换
//      str() dump() ToString DigitCount DigitSum digits()
//      ToBigInt TryParse ParseOr   "123..._bi" 字面量
//      BigInt(int / long long / std::string / const char*)
// 4. 数论 (受 GJ_ENABLE_EXTENDED 控制)
//      IsPrime(BigInt / string / long long)   23 位以内: 12 底 MR (确定性)
//                                             24 位以上: 再加强 Lucas (BPSW)
//      Gcd  Lcm  (BigInt / string / long long 三种)
//      Fac  (long long / BigInt / string)
//      Isqrt Sqrt (BigInt / long long / string)
//      PowMod ModPow (BigInt / string / long long)
//      Comb(n, m) -> string
// 5. 进制 / 排序 (同上开关)
//      ToBase FromBase dec_to_base base_to_dec   (2..36)
//      SortNum FindNum KthNum
// 6. 字符串小工具
//      Trim TrimLeft TrimRight ToUpper ToLower
//      StartsWith EndsWith Contains ReplaceAll Split Join ToInt
//      string_to_char string_to_bool double_to_bigint ldouble_to_bigint
// 7. 上限与开关
//      GJ_CAP (limb) GJ_CAP_DIGITS GJ_INPUT_CAP GJ_RESULT_CAP
//      GJ_ENABLE_EXTENDED GJ_NTT_THRESHOLD GJ_NTT_CACHE_LIMIT GJ_BZ_THRESHOLD GJ_BZ_BASE
// 8. v5.0 两个兼容开关
//      GJ_OPEN_MEMBERS     (默认 0)  置 1: d/len/neg 退回 public
//      GJ_NO_GLOBAL_USING  (默认不定义) 定义: 不再 using namespace gjdjf,
//                          改用 gjdjf::BigInt / gjdjf::Mul 这样的限定名
// 9. 表达式求值 (v6.1)
//      Eval("2^100 * 3! - gcd(12,18)") -> BigInt (出错抛 std::runtime_error, 带位置)
//      EvalStr(同上)                   -> string (出错返回 "ERR: ...")
//      运算符 + - * / % ^ ** ! !! 与括号; 0x / 0b / 0o 进制; 1_000_000 分隔
//      函数 gcd lcm pow fac comb isqrt sqrt abs min max mod div powmod isprime digits
//
// 出错约定: 超出上限抛 std::overflow_error("GJDJF: ...");
//           除以 0 抛 std::runtime_error("GJDJF: division by zero");
//           字符串接口把异常统一转成 "ERR: ..." 返回, 不会让程序崩;
//           operator>> 解析失败只置 failbit, 不抛异常、不改动原值。
// ============================================================
// ============================================================
//  表达式求值 (v6.1 新增)
// ------------------------------------------------------------
//  一个入口, 吃一整条式子, 吐结果:
//      EvalStr("(2^100 + 1) / 3")      ->  结果字符串
//      Eval   ("2^100 * 3! - 7")       ->  BigInt
//
//  语法 (由低到高):
//      expr    := add
//      add     := mul (('+' | '-') mul)*
//      mul     := unary (('*' | '/' | '%') unary)*
//      unary   := ('+' | '-') unary | power
//      power   := postfix (('^' | '**') unary)?      右结合: 2^3^2 = 2^9
//      postfix := primary ('!' | '!!')*
//      primary := 整数 | 函数(...) | '(' expr ')'
//
//  整数   : 十进制不限位数; 0x.. 十六进制 / 0b.. 二进制 / 0o.. 八进制;
//           中间可以插 '_' 当千分位 (1_000_000)
//  函数   : gcd lcm pow fac comb isqrt sqrt abs min max mod
//           div powmod isprime digits      (名字大小写不敏感)
//  语义   : 除法向零截断, 余数符号随被除数 (和 C 一致);
//           负指数 / 负数阶乘 / 除以 0 一律抛 std::runtime_error,
//           消息里带出错位置, 例如 "1+*2" -> 第 3 个字符处
//  上限   : 仍受 GJ_CAP_DIGITS 约束, 超出时 pow / mul 自己抛 overflow_error
// ============================================================
//  表达式求值 (v7.0)  —— 算术档 + 代数档
// ------------------------------------------------------------
//  EvalStr("(2^100 + 1) / 3")        -> "..."     小数/精确
//  Eval   ("2^100 * 3! - 7")         -> BigInt    结果必须是整数
//  EvalFrac("1/3 + 1/6")             -> "1/2"     分数原样, 永不丢精度
//  Simplify("(x+1)^2 - x^2 - 2*x")   -> "1"       强制走化简
//  Subs("x^2 + 2*x", "x", "3")       -> "15"      代入求值
//
//  数值档 (式子里没有变量):
//      + - * / % ^  **  ! !!  () [] {}
//      /  精确除法:  7/2 = 3.5,  1/3 = 0.333...(50 位)
//      div()  才是整除 (向零截断),  %  只对整数有意义
//      字面量: 123  1.25  .5  0x1f  0b1011  0o777  1_000_000
//      函数: gcd lcm pow fac comb isqrt sqrt abs min max mod div
//            powmod isprime digits   (名字大小写不敏感)
//      sqrt: 完全平方给精确值, 否则给 50 位精度的分数; isqrt 仍是整数平方根
//  代数档 (式子里出现变量, 自动切换):
//      + - * ^  括号  数字/小数  变量 (可多字母, xy 是一个变量)
//      支持隐式乘法: 2x、3(x+1)、(x+1)(x-1)
//      可以除以常数或单项式 ((x^2+x)/x -> x+1); 除以多项式、负指数会报错
//      输出按次数从高到低合并同类项, 形如 3*x^2+2*x-1
//
//  顶层同类项直接相消: 2^100000000 - 2^100000000 立刻得 0,
//      不去真的算那个 3010 万位的数 (只对纯 + - 链、且项里没有 / % 时生效)
//
//  出错抛 std::runtime_error, 消息带"第 N 个字符处"; EvalStr/EvalFrac/
//  Simplify/Subs 把异常转成 "ERR: ..." 字符串。
// ============================================================
namespace GJ_EXPR {
// 全角/异体符号先归一成 ASCII 再解析, 否则中文输入法打出来的括号一律解析不了:
//   （）＋－＊／％＾！，［］｛｝０-９ 等全角块 (U+FF01..U+FF5E) 一律减 0xFEE0
//   U+3000 全角空格 / U+00A0 -> 空格,  × -> *,  ÷ -> /,  ? – — -> -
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
        // GBK/GB2312 双字节: 中文 Windows 的控制台、cin、argv 给的都是 GBK,
        // 全角标点在 GBK 里落在 0xA3A1..0xA3FE (对应 0x21..0x7E) 和 0xA1xx,
        // 这里补一条, 免得不转 UTF-8 的程序拿到 A3A8 这种字节就解析不了。
        if (c >= 0x81 && c <= 0xFE && i + 1 < in.size()) {
            unsigned char c2 = (unsigned char)in[i + 1];
            if (c == 0xA3 && c2 >= 0xA1 && c2 <= 0xFE) {
                out.push_back((char)(c2 - 0x80));       // 全角 ASCII 区
                i += 2;
                continue;
            }
            if (c == 0xA1 && c2 >= 0xA1 && c2 <= 0xFE) {
                if (c2 == 0xA1) { out.push_back((char)32); i += 2; continue; }   // 全角空格
                if (c2 == 0xC1) { out.push_back((char)42); i += 2; continue; }   // ×
                if (c2 == 0xC2) { out.push_back((char)47); i += 2; continue; }   // ÷
                if (c2 == 0xAA) { out.push_back((char)45); i += 2; continue; }   // －
            }
        }
        out.push_back((char)c);
        i++;
    }
    return out;
}


// ============================ 有理数 ============================
//  n/d, d 恒为正且已约分; 整数就是 d == 1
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
// 整数次幂 (指数可为负)
inline Rat ratPow(const Rat &a, const BigInt &e) {
    if (e.isZero()) return ratFromInt(1);
    bool neg = (cmp(e, BigInt(0)) < 0);
    BigInt eabs = neg ? sub(BigInt(0), e) : e;
    // 平凡底数 0 / ±1: 指数再大也不用真乘
    if (a.d.isOne()) {
        if (a.n.isZero()) {
            if (neg) throw std::runtime_error("GJDJF Eval: division by zero");
            return ratFromInt(0);
        }
        if (a.n.isOne()) {                       // 绝对值是 1, 看符号与奇偶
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

// ============================ 输出格式 ============================
inline std::string pow10str(int k) {
    std::string s(1, '1');
    s.append((std::size_t)k, '0');
    return s;
}

// 把 |scaled| 当整数、小数点插在倒数 k 位之前; neg 表示整体取负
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

// 小数形式: 有限小数就精确输出, 否则四舍五入到 maxDec 位
inline std::string ratFormat(const Rat &a, int maxDec) {
    if (a.d.isOne()) return a.n.str();
    if (maxDec < 0) maxDec = 0;
    bool neg = BigInt::Priv::N(a.n);
    BigInt an = abs(a.n);
    // 分母只含 2、5 因子 -> 有限小数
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
    // 近似: 四舍五入 (half away from zero)
    BigInt s10(pow10str(maxDec));
    BigInt t = mul(an, s10);
    BigInt q = div(t, a.d);
    BigInt r = sub(t, mul(q, a.d));
    if (cmp(mul(r, two), a.d) >= 0) q = add(q, BigInt(1));
    if (q.isZero()) return std::string("0");
    return insertPoint(q, maxDec, neg);
}

// 分数形式: 3  /  1/2
inline std::string ratFormatExact(const Rat &a) {
    if (a.d.isOne()) return a.n.str();
    return a.n.str() + "/" + a.d.str();
}

// ============================ 多项式 ============================
// 单项式用规范化文本表示: "" (常数)  "x"  "x^2*y"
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
    // 常数 (或 0) 的乘方: 直接走有理数, 不受多项式指数上限约束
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
        throw std::runtime_error("GJDJF Eval: 多项式的指数太大");
    if (k < 0) throw std::runtime_error("GJDJF Eval: 多项式不支持负指数");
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

// 变量替换: 把 var 换成 val, 剩下的还带变量就继续按多项式输出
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

// ============================ 通用小工具 ============================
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
    std::snprintf(buf, sizeof(buf), " (第 %d 个字符处)", (int)pos + 1);
    throw std::runtime_error(std::string("GJDJF Eval: ") + msg + buf);
}

// 读一个数字字面量 -> 有理数; 读不到返回 false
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

// 式子里的标识符: 名字后面不是 '(' 就当变量
inline bool exprHasVar(const std::string &s) {
    std::size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        if (std::isdigit(c)) {   // 跳过整个数字 (含 0x / 0b / 0o 与小数)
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

// 顶层 + - 链: 符号相反、文本相同的两项相消, 返回剩下的式子
// 全消光返回空串 (=0); 没有可消的返回原式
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
// ============================ 数值档解析器 ============================
class Parser {
public:
    explicit Parser(const std::string &src) : s_(src), i_(0), depth_(0) {}

    Rat run() {
        Rat v = parseAdd();
        skipWs(s_, i_);
        if (i_ < s_.size()) fail("式子后面还有多余的内容");
        return v;
    }

private:
    const std::string &s_;
    std::size_t i_;
    int depth_;

    void skipSpace() { skipWs(s_, i_); }

    [[noreturn]] void fail(const std::string &msg) const { needPos(s_, i_, msg.c_str()); }

    BigInt asInt(const Rat &v, const char *what) {
        if (!ratIsInt(v)) fail(std::string("函数 ") + what + " 只吃整数, 收到一个小数/分数");
        return v.n;
    }

    // ---- 加减 ----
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

    // ---- 乘除模 ----
    Rat parseMul() {
        Rat v = parseUnary();
        for (;;) {
            skipSpace();
            if (i_ >= s_.size()) return v;
            char c = s_[i_];
            if (c == (char)40 || c == (char)91 || c == (char)123) {   // 隐式乘法: 2(3)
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
                if (ratIsZero(r)) fail("除以 0");
                v = ratDiv(v, r);
            } else if (c == '%') {
                i_++;
                Rat r = parseUnary();
                if (ratIsZero(r)) fail("对 0 取模");
                BigInt a = asInt(v, "mod"), b = asInt(r, "mod");
                v = ratFromInt(mod(a, b));
            } else {
                return v;
            }
        }
    }

    // ---- 一元正负 ----
    Rat parseUnary() {
        skipSpace();
        if (i_ < s_.size()) {
            char c = s_[i_];
            if (c == '+') { i_++; return parseUnary(); }
            if (c == '-') { i_++; return ratNeg(parseUnary()); }
        }
        return parsePower();
    }

    // ---- 乘方 (右结合) ----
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

    // ---- 阶乘 (后缀) ----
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
            if (BigInt::Priv::N(n)) fail("阶乘的参数不能为负数");
            if (twice) {
                long long k = 0;
                if (!GJ_::toLongLong(n, 200000LL, k)) fail("双阶乘的参数太大");
                BigInt r(1);
                for (long long x = k; x > 0; x -= 2) r = mul(r, BigInt(x));
                v = ratFromInt(r);
            } else {
                try {
                    v = ratFromInt(Fac(n));
                } catch (const std::exception &ex) {
                    std::string m = "阶乘算不了: ";
                    m += ex.what();
                    fail(m);
                }
            }
        }
    }

    // ---- 原子 ----
    Rat parsePrimary() {
        skipSpace();
        if (i_ >= s_.size()) fail("式子不完整, 少一个操作数");
        char c = s_[i_];
        if (c == '(' || c == '[' || c == '{') {
            char close = (c == '(') ? ')' : (c == '[' ? ']' : '}');
            if (++depth_ > 200) fail("括号嵌套太深");
            i_++;
            Rat v = parseAdd();
            skipSpace();
            if (i_ >= s_.size() || s_[i_] != close) fail(std::string("少一个右括号 '") + close + "'");
            i_++;
            depth_--;
            return v;
        }
        if (std::isdigit((unsigned char)c) || c == '.') {
            Rat v;
            if (!scanNumber(s_, i_, v)) fail("数字写错了");
            return v;
        }
        if (std::isalpha((unsigned char)c)) return parseCall();
        fail("这里只能写数字、函数或括号");
    }

    // ---- 函数调用 ----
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
            fail("不认识的名称 '" + name + "' (这里只能写数字或函数调用)");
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
                fail("参数之间要用 ',' 隔开, 末尾要有 ')'");
            }
        }
        return apply(name, args);
    }

    void need(const std::string &n, std::size_t got, std::size_t lo, std::size_t hi) {
        if (got >= lo && got <= hi) return;
        char buf[160];
        if (lo == hi) std::snprintf(buf, sizeof(buf), "函数 %s 要 %d 个参数, 收到 %d 个", n.c_str(), (int)lo, (int)got);
        else std::snprintf(buf, sizeof(buf), "函数 %s 要 %d~%d 个参数, 收到 %d 个", n.c_str(), (int)lo, (int)hi, (int)got);
        fail(buf);
    }

    Rat powerOf(const Rat &b, const Rat &e) {
        if (!ratIsInt(e)) fail("指数必须是整数 (不支持小数次幂)");
        bool negExp = (cmp(e.n, BigInt(0)) < 0);
        BigInt eabs = negExp ? sub(BigInt(0), e.n) : e.n;

        // 0 的负次方: 先给中文说法
        if (b.d.isOne() && b.n.isZero() && negExp) fail("除以 0 (0 的负次方)");

        // 平凡底数 0 / ±1 不参与位数估算, 指数多大都由 ratPow 直接给结果
        bool trivialBase = (b.d.isOne() && (b.n.isZero() || abs(b.n).isOne()));

        // 指数超出 long long 量级, 或位数预估已超上限: 在这儿说明白, 别让底层抛英文
        long long babs = 0, kk = 0;
        bool baseSmall = (b.d.isOne() && GJ_::toLongLong(abs(b.n), 1000000000LL, babs) && babs > 1);
        if (!trivialBase && !GJ_::toLongLong(eabs, 1000000000LL, kk)) {
            std::string m = "指数太大";
            if (baseSmall) {
                double est = std::atof(eabs.str().c_str()) * std::log10((double)babs);
                char buf[192];
                std::snprintf(buf, sizeof(buf), ": 结果约需 %.1e 位数字, 上限 %d 位 (GJ_CAP_DIGITS)",
                              est, (int)GJ_CAP_DIGITS);
                m += buf;
            } else {
                m += ": 结果位数远超上限 (GJ_CAP_DIGITS)";
            }
            fail(m);
        }
        if (baseSmall && kk > 0) {
            double est = (double)kk * std::log10((double)babs);
            if (est > (double)GJ_CAP_DIGITS) {
                char buf[224];
                std::snprintf(buf, sizeof(buf), "结果约需 %.3g 位数字, 超过上限 %d 位 (GJ_CAP_DIGITS)",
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
            if (w.find("CAP digits") != std::string::npos) m = "结果超过位数上限 (GJ_CAP_DIGITS), 算不了";
            else m = std::string("乘方算不了: ") + w;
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
        if (!GJ_::toLongLong(k, 4000000LL, kk)) fail("comb 的 k 太大");
        if (!GJ_::toLongLong(n, 4000000LL, nn)) {
            if (kk > 100000) fail("comb 的 n 太大");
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
            if (BigInt::Priv::N(v)) fail("阶乘的参数不能为负数");
            try {
                return ratFromInt(Fac(v));
            } catch (const std::exception &ex) {
                std::string m = "阶乘算不了: ";
                m += ex.what();
                fail(m);
            }
        }
        if (n == "comb" || n == "choose" || n == "binomial") {
            need(n, a.size(), 2, 2);
            BigInt x = asInt(a[0], "comb"), y = asInt(a[1], "comb");
            if (BigInt::Priv::N(x) || BigInt::Priv::N(y)) fail("comb 的参数不能为负数");
            return combOf(x, y);
        }
        if (n == "isqrt" || n == "sqrt") {
            need(n, a.size(), 1, 1);
            if (n == "isqrt") {
                BigInt v = asInt(a[0], "isqrt");
                if (BigInt::Priv::N(v)) fail("开方的参数不能为负数");
                return ratFromInt(Isqrt(v));
            }
            // sqrt: 完全平方给精确值, 否则给 50 位精度的分数
            Rat x = a[0];
            if (ratSign(x) < 0) fail("开方的参数不能为负数");
            if (x.n.isZero()) return x;
            BigInt sq = mul(x.n, x.d);              // sqrt(n/d) = sqrt(n*d)/d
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
            if (ratIsZero(a[1])) fail("对 0 取模");
            return ratFromInt(mod(asInt(a[0], "mod"), asInt(a[1], "mod")));
        }
        if (n == "div" || n == "idiv" || n == "quot") {
            need(n, a.size(), 2, 2);
            if (ratIsZero(a[1])) fail("除以 0");
            return ratFromInt(div(asInt(a[0], "div"), asInt(a[1], "div")));
        }
        if (n == "powmod" || n == "modpow") {
            need(n, a.size(), 3, 3);
            BigInt b = asInt(a[0], "powmod"), e = asInt(a[1], "powmod"), m = asInt(a[2], "powmod");
            if (m.isZero()) fail("powmod 的模不能是 0");
            if (BigInt::Priv::N(e)) fail("powmod 的指数不能为负数");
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
        fail("不认识的函数 '" + n + "'");
    }

    std::vector<std::string> powKeys_;
    std::vector<Rat>        powVals_;
};

// ============================ 代数档解析器 ============================
class PolyParser {
public:
    explicit PolyParser(const std::string &src) : s_(src), i_(0), depth_(0) {}

    Poly run() {
        Poly v = parseAdd();
        skipWs(s_, i_);
        if (i_ < s_.size()) fail("式子后面还有多余的内容");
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
            if (implicit) { v = polyMul(v, parseUnary()); continue; }   // 2x / 3(x+1)
            if (c == '*') {
                if (i_ + 1 < s_.size() && s_[i_ + 1] == '*') return v;
                i_++;
                v = polyMul(v, parseUnary());
            } else if (c == '/') {
                i_++;
                Poly r = parseUnary();
                if (r.t.empty()) fail("除以 0");
                if (r.t.size() > 1) fail("化简档只支持除以单项式或常数, 不支持除以多项式");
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
                        if (!ok) fail("相除后会出现负次幂, 化简档不支持");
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
                fail("多项式的指数必须是整数");
            }
            if (neg) fail("化简档不支持负指数 (会得到分式)");
            return polyPow(base, e.n);
        }
        return base;
    }

    Poly parsePrimary() {
        skipWs(s_, i_);
        if (i_ >= s_.size()) fail("式子不完整, 少一个操作数");
        char c = s_[i_];
        if (c == '(' || c == '[' || c == '{') {
            char close = (c == '(') ? ')' : (c == '[' ? ']' : '}');
            if (++depth_ > 200) fail("括号嵌套太深");
            i_++;
            Poly v = parseAdd();
            skipWs(s_, i_);
            if (i_ >= s_.size() || s_[i_] != close) fail(std::string("少一个右括号 '") + close + "'");
            i_++;
            depth_--;
            return v;
        }
        if (std::isdigit((unsigned char)c) || c == '.') {
            Rat v;
            if (!scanNumber(s_, i_, v)) fail("数字写错了");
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
                fail("化简档不支持函数调用 ' " + name + " '");
            }
            return polyVar(name);
        }
        fail("这里只能写数字、变量或括号");
    }
};

} // namespace GJ_EXPR

// ============================ 对外接口 ============================
// 结果必须是整数, 否则抛异常
inline BigInt Eval(const std::string &expr) {
    std::string s = GJ_EXPR::normalizeAscii(expr);
    s = GJ_EXPR::topLevelCancel(s);
    if (s.empty()) return BigInt(0);
    if (GJ_EXPR::exprHasVar(s))
        throw std::runtime_error("GJDJF Eval: 式子里有变量, 不能当数值算 (用 Simplify / Subs)");
    GJ_EXPR::Parser p(s);
    GJ_EXPR::Rat v = p.run();
    if (!GJ_EXPR::ratIsInt(v))
        throw std::runtime_error("GJDJF Eval: 结果不是整数, 用 EvalStr 取小数或 EvalFrac 取分数");
    return v.n;
}
inline BigInt Eval(const char *expr) { return Eval(std::string(expr ? expr : "")); }

// 小数形式 (默认 50 位), 出错返回 "ERR: ..."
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

// 分数形式: "3" 或 "-1/2", 永不丢精度
inline std::string EvalFrac(const std::string &expr) {
    try {
        std::string s = GJ_EXPR::normalizeAscii(expr);
        s = GJ_EXPR::topLevelCancel(s);
        if (s.empty()) return std::string("0");
        if (GJ_EXPR::exprHasVar(s))
            throw std::runtime_error("GJDJF Eval: 式子里有变量, 不能当数值算 (用 Simplify / Subs)");
        GJ_EXPR::Parser p(s);
        return GJ_EXPR::ratFormatExact(p.run());
    } catch (const std::exception &ex) {
        return std::string("ERR: ") + ex.what();
    }
}
inline std::string EvalFrac(const char *expr) { return EvalFrac(std::string(expr ? expr : "")); }

// 强制走化简: 结果按多项式输出 (3*x^2+2*x-1 这种写法)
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

// 代入: Subs("x^2 + 2*x", "x", "3")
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
}  // namespace gjdjf

// ------------------------------------------------------------
//  v5.0 收尾: 默认把 gjdjf 里的名字引到全局, 老代码一字不改照样能编;
//  要真正隔离, include 之前 #define GJ_NO_GLOBAL_USING 1, 之后写 gjdjf::xxx。
// ------------------------------------------------------------
#ifndef GJ_NO_GLOBAL_USING
using namespace gjdjf;
#endif

#endif   // GJDJF_BIGINT_SINGLE_HEADER
