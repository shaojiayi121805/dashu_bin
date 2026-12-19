// ============================================================
//  dashu_cuda.cu — dashu.h 的 CUDA 后端（二进制 limb 版）
//
//  设计：
//   - 只暴露纯 C 接口（extern "C"，只有指针/整数），不依赖 STL，
//     由 nvcc 单独编译，和 g++/cl 编的调用方都能链接。
//   - 数学上与 CPU 侧 gjntt::nttMulRaw 完全同构：
//       limb (u64) 拆成 2 个 32 位字，3 素数 NTT 卷积 + Garner CRT，
//       再用 32 位进位链拼回 64 位 limb。
//     素数：P1=998244353, P2=1004535809, P3=469762049（均为 3 为原根）。
//   - NTT 用 Stockham 之外最稳的方案：一次写位倒序 kernel + 每级一个
//     蝶形 kernel；3 个素数塞进 grid.y 同一次 launch 里并行。
//   - 旋转因子表按 n 缓存（fwd + inv），显存缓冲按线程缓存可复用。
//   - 开关 gjbin_cuda_g_enabled 默认 0（不启用）：头文件里的乘法默认走 CPU；
//     调 Gpu::Enable() 或 gjbin_cuda_set_enabled(1) 后才自动分流 GPU。
//   - 任何一步出错（无 GPU / 显存不够 / n 超上限）返回负值，调用方回退 CPU。
// ============================================================
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef uint32_t u32;
typedef uint64_t u64;

static const u32 BP1 = 998244353u;
static const u32 BP2 = 1004535809u;
static const u32 BP3 = 469762049u;
static const u32 BG1 = 3u, BG2 = 3u, BG3 = 3u;
static const int MAX_NTT_LOG = 21;            // P2 = 479*2^21+1，限制到 2^21
static const u64 BC_INV12 = 669690699ULL;     // P1^-1 mod P2
static const u64 BC_INV123 = 354521948ULL;    // (P1*P2)^-1 mod P3
static const u64 BC_P12 = 1002772198720536577ULL;

static const u32 kRoots[3] = { BG1, BG2, BG3 };

static thread_local int g_lastErr = 0;

static u64 mulhi64(u64 a, u64 b) {
    u64 a0 = a & 0xffffffffULL, a1 = a >> 32;
    u64 b0 = b & 0xffffffffULL, b1 = b >> 32;
    u64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    u64 mid = (p00 >> 32) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

static u32 hostModPow(u64 a, u64 e, u32 p) {
    u64 r = 1; a %= p;
    while (e) { if (e & 1) r = r * a % p; a = a * a % p; e >>= 1; }
    return (u32)r;
}

// ---------------- device kernels ----------------
__global__ void k_bitrev(u32 *__restrict__ X, int n, int logN) {
    int p = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = (unsigned)i, j = 0;
    for (int s = 0; s < logN; s++) { j = (j << 1) | (x & 1u); x >>= 1; }
    if ((int)j > i) {
        u32 *b = X + (size_t)p * n;
        u32 t = b[i]; b[i] = b[j]; b[j] = t;
    }
}

// 把 u64 limb 拆成 32 位字并 mod P 写入 X[p*n + word]
__global__ void k_load(u32 *__restrict__ X, int n, const u64 *__restrict__ a, int la) {
    int p = blockIdx.y;
    u32 P = (p == 0 ? BP1 : (p == 1 ? BP2 : BP3));
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 v = 0;
    if (i < 2 * la) {
        u64 limb = a[i >> 1];
        u32 word = (i & 1) ? (u32)(limb >> 32) : (u32)(limb & 0xffffffffULL);
        v = (u32)((u64)word % P);
    }
    X[(size_t)p * n + i] = v;
}

// 蝶形一级: len = 2*half，j 为组内偏移；TW[p*n + inv*(n/2) + j*n/len]
__global__ void k_stage(u32 *__restrict__ X, int n, int half, int inv,
                        const u32 *__restrict__ TW) {
    int p = blockIdx.y;
    u32 P = (p == 0 ? BP1 : (p == 1 ? BP2 : BP3));
    int m = n >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m) return;
    int g = idx / half;
    int j = idx - g * half;
    int len = half << 1;
    int i = g * len + j;
    u32 w = TW[(size_t)p * n + (size_t)(inv ? m : 0) + (size_t)j * (n / len)];
    u32 *base = X + (size_t)p * n;
    u32 u = base[i];
    u32 v = (u32)((u64)base[i + half] * w % P);
    u32 x = u + v; if (x >= P) x -= P;
    u32 y = (u >= v) ? (u - v) : (u + P - v);
    base[i] = x;
    base[i + half] = y;
}

__global__ void k_point(u32 *__restrict__ A, const u32 *__restrict__ B,
                        int n, int square) {
    int p = blockIdx.y;
    u32 P = (p == 0 ? BP1 : (p == 1 ? BP2 : BP3));
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u64 x = A[(size_t)p * n + i];
    u64 y = square ? x : (u64)B[(size_t)p * n + i];
    A[(size_t)p * n + i] = (u32)(x * y % P);
}

__global__ void k_scale(u32 *__restrict__ X, int n, u32 s0, u32 s1, u32 s2) {
    int p = blockIdx.y;
    u32 s = (p == 0) ? s0 : (p == 1 ? s1 : s2);
    u32 P = (p == 0 ? BP1 : (p == 1 ? BP2 : BP3));
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 *b = X + (size_t)p * n;
    b[i] = (u32)((u64)b[i] * s % P);
}

// ---------------- context ----------------
struct GpuCtx {
    int n;                 // 当前缓冲能容纳的变换长度
    u32 *dA;               // 3*n
    u32 *dB;               // 3*n  (mul 用)
    u32 *dTW;              // 3*n  (每素数 n/2 fwd + n/2 inv)
    u64 *dInA, *dInB;      // 输入 limb（设备端，内核不能解引用主机指针）
    int capIn;
    GpuCtx() : n(0), dA(0), dB(0), dTW(0), dInA(0), dInB(0), capIn(0) {}
};

static thread_local GpuCtx *g_ctx = 0;

static void ctxFree(GpuCtx *c) {
    if (!c) return;
    if (c->dA) cudaFree(c->dA);
    if (c->dB) cudaFree(c->dB);
    if (c->dTW) cudaFree(c->dTW);
    if (c->dInA) cudaFree(c->dInA);
    if (c->dInB) cudaFree(c->dInB);
    delete c;
}

static int ensure_buf(u32 **p, size_t elems) {
    if (*p) { cudaFree(*p); *p = 0; }
    if (cudaMalloc((void **)p, elems * sizeof(u32)) != cudaSuccess) { *p = 0; return -4; }
    return 0;
}

// 准备 n 对应的工作区 + 旋转因子表（表只在 n 变化时重建）
static int ensure_ctx(GpuCtx *c, int n) {
    if (c->n == n) return 0;
    if (c->n != n) {
        if (c->dA) { cudaFree(c->dA); c->dA = 0; }
        if (c->dB) { cudaFree(c->dB); c->dB = 0; }
        if (c->dTW) { cudaFree(c->dTW); c->dTW = 0; }
    }
    if (ensure_buf(&c->dA, (size_t)3 * n) != 0) return -4;
    if (ensure_buf(&c->dB, (size_t)3 * n) != 0) return -4;
    if (ensure_buf(&c->dTW, (size_t)3 * n) != 0) return -4;

    // 主机端建表: 每素数 [n/2 fwd][n/2 inv]
    std::vector<u32> h((size_t)3 * n, 0);
    for (int p = 0; p < 3; p++) {
        u32 P = (p == 0 ? BP1 : (p == 1 ? BP2 : BP3)), G = kRoots[p];
        u32 rn = hostModPow(G, (u64)(P - 1) / (u64)n, P);
        u32 rinv = hostModPow(rn, (u64)P - 2, P);
        u32 *f = &h[(size_t)p * n];
        u32 *iv = f + n / 2;
        f[0] = 1; iv[0] = 1;
        for (int k = 1; k < n / 2; k++) {
            f[k] = (u32)((u64)f[k - 1] * rn % P);
            iv[k] = (u32)((u64)iv[k - 1] * rinv % P);
        }
    }
    if (cudaMemcpy(c->dTW, h.data(), (size_t)3 * n * sizeof(u32), cudaMemcpyHostToDevice) != cudaSuccess)
        return -5;
    c->n = n;
    return 0;
}

static int ntt3(u32 *dX, int n, int logN, const u32 *dTW, bool inv) {
    const int TH = 256;
    int b1 = (n + TH - 1) / TH;
    dim3 g1((unsigned)b1, 3, 1);
    k_bitrev<<<g1, TH>>>(dX, n, logN);
    for (int s = 0; s < logN; s++) {
        int half = 1 << s;
        int m = n >> 1;
        int b = (m + TH - 1) / TH;
        dim3 g((unsigned)b, 3, 1);
        k_stage<<<g, TH>>>(dX, n, half, inv ? 1 : 0, dTW);
    }
    if (inv) {
        u32 s0 = hostModPow((u64)n, (u64)BP1 - 2, BP1);
        u32 s1 = hostModPow((u64)n, (u64)BP2 - 2, BP2);
        u32 s2 = hostModPow((u64)n, (u64)BP3 - 2, BP3);
        int b = (n + TH - 1) / TH;
        dim3 g((unsigned)b, 3, 1);
        k_scale<<<g, TH>>>(dX, n, s0, s1, s2);
    }
    return 0;
}

// 单次乘法核心：输入 a[0..la), b[0..lb)，结果写到 out[0..outLen) 64 位 limb
// square!=0 时只用 a。返回 0 成功；负值为错误码。
static int mul_impl(const u64 *a, int la, const u64 *b, int lb, bool square,
                    u64 *out, int *outLen) {
    if (!a || !b || !out || !outLen || la <= 0 || lb <= 0) return -2;
    int needw = 2 * (la + lb) - 1;           // 32 位字卷积结果长度
    int n = 1, logN = 0;
    while (n < needw) { n <<= 1; logN++; }
    if (logN > MAX_NTT_LOG) return -20;      // 交给 CPU（CPU 同样有 2^21 上限）
    if (n < 4) { n = 4; logN = 2; }

    if (!g_ctx) g_ctx = new GpuCtx();
    GpuCtx *c = g_ctx;
    int rc = ensure_ctx(c, n);
    if (rc != 0) { g_lastErr = (int)cudaGetLastError(); return rc; }

    const int TH = 256;
    int bw = (n + TH - 1) / TH;
    dim3 gw((unsigned)bw, 3, 1);

    int needIn = la > lb ? la : lb;
    if (c->capIn < needIn) {
        if (c->dInA) { cudaFree(c->dInA); c->dInA = 0; }
        if (c->dInB) { cudaFree(c->dInB); c->dInB = 0; }
        c->capIn = 0;
        if (cudaMalloc((void **)&c->dInA, (size_t)needIn * sizeof(u64)) != cudaSuccess ||
            cudaMalloc((void **)&c->dInB, (size_t)needIn * sizeof(u64)) != cudaSuccess) return -4;
        c->capIn = needIn;
    }
    if (cudaMemcpy(c->dInA, a, (size_t)la * sizeof(u64), cudaMemcpyHostToDevice) != cudaSuccess) return -7;
    // load A
    k_load<<<gw, TH>>>(c->dA, n, c->dInA, la);
    if (cudaGetLastError() != cudaSuccess) { g_lastErr = (int)cudaGetLastError(); return -7; }
    if (!square) {
        if (cudaMemcpy(c->dInB, b, (size_t)lb * sizeof(u64), cudaMemcpyHostToDevice) != cudaSuccess) return -7;
        k_load<<<gw, TH>>>(c->dB, n, c->dInB, lb);
        if (cudaGetLastError() != cudaSuccess) { g_lastErr = (int)cudaGetLastError(); return -7; }
        ntt3(c->dA, n, logN, c->dTW, false);
        ntt3(c->dB, n, logN, c->dTW, false);
    } else {
        ntt3(c->dA, n, logN, c->dTW, false);
    }
    {
        int b = (n + TH - 1) / TH;
        dim3 g((unsigned)b, 3, 1);
        k_point<<<g, TH>>>(c->dA, c->dB, n, square ? 1 : 0);
    }
    ntt3(c->dA, n, logN, c->dTW, true);

    cudaError_t se = cudaDeviceSynchronize();
    if (se != cudaSuccess) { g_lastErr = (int)se; cudaGetLastError(); return -8; }

    // D2H 取 3 个素数的卷积结果
    std::vector<u32> h((size_t)3 * n);
    if (cudaMemcpy(h.data(), c->dA, (size_t)3 * n * sizeof(u32), cudaMemcpyDeviceToHost) != cudaSuccess) {
        g_lastErr = (int)cudaGetLastError(); return -9;
    }

    // Garner CRT + 32 位进位链（与 CPU gjntt::nttMulRaw 相同）
    std::vector<u32> W((size_t)needw + 8, 0);
    size_t wc = 0;
    u64 carry = 0;
    const u32 *C1 = h.data();
    const u32 *C2 = h.data() + n;
    const u32 *C3 = h.data() + 2 * n;
    for (int i = 0; i < needw; i++) {
        u64 c1 = C1[i], c2 = C2[i], c3 = C3[i];
        u64 d2 = (c2 + BP2 - c1) % BP2;
        u64 t2 = d2 * BC_INV12 % BP2;
        u64 x12 = c1 + (u64)BP1 * t2;          // < P1*P2 < 2^63，u64 够
        u64 x3 = x12 % BP3;
        u64 d3 = (c3 + BP3 - x3) % BP3;
        u64 t3 = d3 * BC_INV123 % BP3;
        // x = x12 + BC_P12 * t3  (128 位, 拆 hi/lo 手算, 不依赖 __int128)
        u64 lo = BC_P12 * t3;
        u64 hi = mulhi64(BC_P12, t3);
        u64 nlo = lo + x12;
        if (nlo < lo) hi++;
        // cur = x + carry (carry < 2^58)
        u64 clo = nlo + carry;
        if (clo < nlo) hi++;
        W[wc++] = (u32)(clo & 0xffffffffULL);
        carry = (hi << 32) | (clo >> 32);
    }
    while (carry) { W[wc++] = (u32)(carry & 0xffffffffULL); carry >>= 32; }

    int outn = la + lb;
    for (int i = 0; i < outn; i++) {
        u64 lo = (2 * (size_t)i < wc) ? W[2 * (size_t)i] : 0;
        u64 hi = (2 * (size_t)i + 1 < wc) ? W[2 * (size_t)i + 1] : 0;
        out[i] = lo | (hi << 32);
    }
    int L = outn;
    while (L > 0 && out[L - 1] == 0) L--;
    *outLen = L;
    return 0;
}

#if defined(_WIN32)
#define GJBIN_CUDA_API __declspec(dllexport)
#else
#define GJBIN_CUDA_API
#endif

extern "C" {

GJBIN_CUDA_API int gjbin_cuda_probe(void) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess || cnt <= 0) return -1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return -2;
    if (prop.major < 2) return -3;
    return 0;
}

GJBIN_CUDA_API int gjbin_cuda_info(char *name, int nameLen, int *smCount, long long *memMB,
                    int *ccMajor, int *ccMinor, int *maxThreadsPerSM) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess || cnt <= 0) return -1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return -2;
    if (name && nameLen > 0) {
        std::strncpy(name, prop.name, (size_t)nameLen - 1);
        name[nameLen - 1] = 0;
    }
    if (smCount) *smCount = prop.multiProcessorCount;
    if (memMB) *memMB = (long long)(prop.totalGlobalMem / (1024 * 1024));
    if (ccMajor) *ccMajor = prop.major;
    if (ccMinor) *ccMinor = prop.minor;
    if (maxThreadsPerSM) *maxThreadsPerSM = prop.maxThreadsPerMultiProcessor;
    return 0;
}

/* 全局开关：默认 0（不启用）。调用头文件里的普通运算默认全部走 CPU；
   调 Gpu::Enable() 或本函数设为 1 后才允许自动分流 GPU。 */
GJBIN_CUDA_API int gjbin_cuda_g_enabled = 0;

GJBIN_CUDA_API int gjbin_cuda_set_enabled(int on) { gjbin_cuda_g_enabled = (on != 0) ? 1 : 0; return gjbin_cuda_g_enabled; }
GJBIN_CUDA_API int gjbin_cuda_enabled(void) { return gjbin_cuda_g_enabled; }

GJBIN_CUDA_API int gjbin_cuda_last_error(void) { return g_lastErr; }

GJBIN_CUDA_API void gjbin_cuda_release(void) {
    if (g_ctx) { ctxFree(g_ctx); g_ctx = 0; }
}

GJBIN_CUDA_API int gjbin_cuda_mul(const u64 *a, int la, const u64 *b, int lb,
                   u64 *out, int *outLen, int square) {
    int rc = mul_impl(a, la, b, lb, square != 0, out, outLen);
    if (rc != 0 && g_lastErr == 0) g_lastErr = rc;
    return rc;
}

/* 不受总开关限制的显式乘法（Gpu::Mul 用） */
GJBIN_CUDA_API int gjbin_cuda_mul_direct(const u64 *a, int la, const u64 *b, int lb,
                          u64 *out, int *outLen, int square) {
    int rc = mul_impl(a, la, b, lb, square != 0, out, outLen);
    if (rc != 0 && g_lastErr == 0) g_lastErr = rc;
    return rc;
}

/* 批量：A 的第 j 个任务在 A + j*lda，长度 la[j]；B 同理；结果写 out + j*ldo，
   outLens[j] 返回 limb 数。当前实现为逐个调用 GPU 核心（同一上下文复用缓冲）。 */
GJBIN_CUDA_API int gjbin_cuda_batch_mul(const u64 *A, const int *la, const u64 *B, const int *lb,
                         int jobs, int lda, int ldb, int n, int square,
                         u64 *out, int ldo, int *outLens) {
    (void)n;
    if (jobs <= 0 || !A || !B || !la || !lb || !out || !outLens) return -2;
    if (lda <= 0 || ldb <= 0 || ldo <= 0) return -2;
    int done = 0;
    for (int j = 0; j < jobs; j++) {
        int ol = 0;
        int rc = mul_impl(A + (size_t)j * lda, la[j], B + (size_t)j * ldb, lb[j],
                          square != 0, out + (size_t)j * ldo, &ol);
        if (rc != 0) { g_lastErr = rc; return rc; }
        outLens[j] = ol;
        done++;
    }
    return 0;
}

}  /* extern "C" */