// ============================================================
//  dashu_bin_cuda.cu — dashu_bin.h 的 CUDA 后端（二进制 limb 版）
//
//  设计：
//   - 只暴露纯 C 接口（extern "C"，只有指针/整数），不依赖 STL，
//     由 nvcc 单独编译，和 g++/cl 编的调用方都能链接。
//   - 数学上与 CPU 侧 gjntt::nttMulRaw 完全同构：
//       limb (u64) 拆成 2 个 32 位字，3 素数 NTT 卷积 + Garner CRT，
//       再用 32 位进位链拼回 64 位 limb。
//     素数：P1=998244353, P2=1004535809, P3=469762049（均为 3 为原根）。
//   - NTT 采用持久 grid + 自旋屏障的单 kernel 融合实现：全局大步长用
//     radix-8/radix-4 多级融合（减少显存 pass），局部小步长用 warp shuffle
//     寄存器蝶形（无 shared bank conflict），模乘用 30-bit 素数专用
//     Montgomery（32-bit 乘 + __umulhi）。三个素数塞进 grid.y 并行。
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
#include <atomic>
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
static const u64 BMU1 = 0xFFFFFFFFFFFFFFFFULL / BP1;
static const u64 BMU2 = 0xFFFFFFFFFFFFFFFFULL / BP2;
static const u64 BMU3 = 0xFFFFFFFFFFFFFFFFULL / BP3;
static const u32 BNINV[3] = { 998244351u, 1004535807u, 469762047u };
static const u32 BR2[3]   = { 932051910u, 542374313u, 460175152u };

static thread_local int g_lastErr = 0;

__host__ __device__ static u64 mulhi64(u64 a, u64 b) {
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


// Barrett 模乘：P<2^30，x=a*b<2^60，mu=floor(2^64/P)
__device__ __forceinline__ u32 dmul(u32 a, u32 b, u32 P, u64 mu) {
    u64 x = (u64)a * (u64)b;
    u64 q = __umul64hi(x, mu);
    u64 r = x - q * (u64)P;
    if (r >= P) r -= P;
    return (u32)r;
}
// ================= fast path: 单 block/素数 shared-mem 全 NTT =================
// 针对 n<=32768：每个素数一个 block，整段 NTT 在 shared memory 内完成，
// 免去每级一次 kernel launch；正向 load 时直接按位倒序写入，省一次重排。
__global__ void k_fast_fwd(const u64 *__restrict__ inA, int la,
                           const u64 *__restrict__ inB, int lb,
                           int n, int logN, int useB,
                           u32 *__restrict__ out, const u32 *__restrict__ TW,
                           u64 mu0, u64 mu1, u64 mu2) {
    extern __shared__ u32 sx[];
    int p = blockIdx.y;
    int useInputB = blockIdx.x;
    u32 P = (p == 0 ? BP1 : (p == 1 ? BP2 : BP3));
    u64 MU = (p == 0 ? mu0 : (p == 1 ? mu1 : mu2));
    int len = useInputB ? lb : la;
    const u64 *in = useInputB ? inB : inA;
    int tid = threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x) {
        u32 v = 0;
        if (i < 2 * len) {
            u64 limb = in[i >> 1];
            u32 word = (i & 1) ? (u32)(limb >> 32) : (u32)(limb & 0xffffffffULL);
            v = (u32)((u64)word % P);
        }
        unsigned x = (unsigned)i, j = 0;
        for (int b = 0; b < logN; b++) { j = (j << 1) | (x & 1u); x >>= 1; }
        sx[j] = v;
    }
    __syncthreads();
    for (int s = 0; s < logN; s++) {
        int half = 1 << s;
        int len2 = half << 1;
        int m = n >> 1;
        const u32 *tw = TW + (size_t)p * n;
        for (int idx = tid; idx < m; idx += blockDim.x) {
            int g = idx / half;
            int j = idx - g * half;
            int i = g * len2 + j;
            u32 w = tw[(size_t)j * (n / len2)];
            u32 u = sx[i];
            u32 v = dmul(sx[i + half], w, P, MU);
            u32 xx = u + v; if (xx >= P) xx -= P;
            u32 yy = (u >= v) ? (u - v) : (u + P - v);
            sx[i] = xx;
            sx[i + half] = yy;
        }
        __syncthreads();
    }
    u32 *o = out + (size_t)p * n;
    for (int i = tid; i < n; i += blockDim.x) o[i] = sx[i];
    (void)useB;
}

__global__ void k_fast_point_inv(u32 *__restrict__ A, const u32 *__restrict__ B,
                                 int n, int logN, int square,
                                 const u32 *__restrict__ TW,
                                 u32 s0, u32 s1, u32 s2,
                                 u64 mu0, u64 mu1, u64 mu2) {
    extern __shared__ u32 sx[];
    int p = blockIdx.x;
    u32 P = (p == 0 ? BP1 : (p == 1 ? BP2 : BP3));
    u64 MU = (p == 0 ? mu0 : (p == 1 ? mu1 : mu2));
    u32 sc = (p == 0) ? s0 : (p == 1 ? s1 : s2);
    const u32 *tw = TW + (size_t)p * n + (n >> 1);
    int tid = threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x) {
        u64 x = A[(size_t)p * n + i];
        u64 y = square ? x : (u64)B[(size_t)p * n + i];
        u32 v = dmul((u32)x, (u32)y, P, MU);
        unsigned xb = (unsigned)i, j = 0;
        for (int b = 0; b < logN; b++) { j = (j << 1) | (xb & 1u); xb >>= 1; }
        sx[j] = v;
    }
    __syncthreads();
    for (int s = 0; s < logN; s++) {
        int half = 1 << s;
        int len2 = half << 1;
        int m = n >> 1;
        for (int idx = tid; idx < m; idx += blockDim.x) {
            int g = idx / half;
            int j = idx - g * half;
            int i = g * len2 + j;
            u32 w = tw[(size_t)j * (n / len2)];
            u32 u = sx[i];
            u32 v = (u32)((u64)sx[i + half] * w % P);
            u32 xx = u + v; if (xx >= P) xx -= P;
            u32 yy = (u >= v) ? (u - v) : (u + P - v);
            sx[i] = xx;
            sx[i + half] = yy;
        }
        __syncthreads();
    }
    u32 *o = A + (size_t)p * n;
    for (int i = tid; i < n; i += blockDim.x) o[i] = dmul(sx[i], sc, P, MU);
}

// 3 素数 Garner CRT：把每个 32 位字卷积系数拆成 lo64 + hi32，进位链留给主机做
// （主机端只做 64 位加法，不再有 % 运算，也不再用 mulhi64）。
// 3 素数 Garner CRT：把每个 32 位字卷积系数拆成 3 个 32 位字，
// 写到 S[0..needw), S[needw..2needw), S[2needw..3needw)。
__global__ void k_fast_crt(const u32 *__restrict__ R, int n, int needw,
                           u32 *__restrict__ S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= needw) return;
    u64 c1 = R[i], c2 = R[(size_t)n + i], c3 = R[(size_t)2 * n + i];
    u64 d2 = (c2 + BP2 - c1) % BP2;
    u64 t2 = d2 * BC_INV12 % BP2;
    u64 x12 = c1 + (u64)BP1 * t2;
    u64 x3 = x12 % BP3;
    u64 d3 = (c3 + BP3 - x3) % BP3;
    u64 t3 = d3 * BC_INV123 % BP3;
    u64 lo = BC_P12 * t3;
    u64 hi = mulhi64(BC_P12, t3);
    u64 nlo = lo + x12;
    if (nlo < lo) hi++;
    S[i] = (u32)nlo;
    S[needw + i] = (u32)(nlo >> 32);
    S[2 * needw + i] = (u32)hi;
}

// ---- 进位链并行化：每个位置 x_i = a0_i + a1_i*B + a2_i*B^2 ----
// 归一化时位置 j 的 34 位局部和 t_j = a0_j + a1_{j-1} + a2_{j-2}；
// 进位 c_j ∈ {0,1,2}，单位置变换 F_j(c) = (t_j+c)>>32 只有 3 个状态，
// 用 6 bit 编码；复合仍只有 3 个状态，可块内并行前缀扫描 + 块间串行传播。
__device__ __forceinline__ u32 crt_subsum(const u32 *__restrict__ S, int needw, int j) {
    u64 t = 0;
    if (j < needw) t += S[j];
    if (j >= 1 && j - 1 < needw) t += S[needw + (j - 1)];
    if (j >= 2 && j - 2 < needw) t += S[2 * needw + (j - 2)];
    return (u32)t;        // 低 32 位; 高位另行算：见 crt_t64
}
__device__ __forceinline__ u64 crt_t64(const u32 *__restrict__ S, int needw, int j) {
    u64 t = 0;
    if (j < needw) t += S[j];
    if (j >= 1 && j - 1 < needw) t += S[needw + (j - 1)];
    if (j >= 2 && j - 2 < needw) t += S[2 * needw + (j - 2)];
    return t;
}
__device__ __forceinline__ u32 crt_encF(u32 f0, u32 f1, u32 f2) {
    return (f0 & 3u) | ((f1 & 3u) << 2) | ((f2 & 3u) << 4);
}
__device__ __forceinline__ u32 crt_appF(u32 F, u32 c) {
    return (F >> (2 * c)) & 3u;
}
__device__ __forceinline__ u32 crt_compF(u32 F, u32 G) {
    u32 a0 = F & 3u, a1 = (F >> 2) & 3u, a2 = (F >> 4) & 3u;
    return crt_encF(crt_appF(G, a0), crt_appF(G, a1), crt_appF(G, a2));
}
__device__ __forceinline__ u32 crt_f_of_t(u64 t) {
    u32 r = (u32)t, q = (u32)(t >> 32);
    u32 f0 = q;
    u32 f1 = q + (r == 0xffffffffu ? 1u : 0u);
    u32 f2 = q + (r >= 0xfffffffeu ? 1u : 0u);
    return crt_encF(f0, f1, f2);
}
// 256 线程块内对 transform 求 inclusive 前缀（Hillis-Steele, 共享 2KB）
__device__ __forceinline__ u32 crt_block_scan256(u32 f, u32 *sA, u32 *sB, int tid) {
    sA[tid] = f;
    __syncthreads();
    #pragma unroll
    for (int off = 1; off < 256; off <<= 1) {
        sB[tid] = (tid >= off) ? crt_compF(sA[tid - off], sA[tid]) : sA[tid];
        __syncthreads();
        sA[tid] = sB[tid];
        __syncthreads();
    }
    return sA[tid];
}
// Kernel A: 每 256 个位置一块，输出该块的总 transform 到 blockF
__global__ void k_crt_block_summary(const u32 *__restrict__ S, int needw, int M,
                                    u32 *__restrict__ blockF) {
    __shared__ u32 sA[256], sB[256];
    int tid = threadIdx.x;
    int j = blockIdx.x * 256 + tid;
    u32 f = 0x24u;                       // identity: (0,1,2)
    if (j < M) {
        u64 t = crt_t64(S, needw, j);
        f = crt_f_of_t(t);
    }
    u32 pref = crt_block_scan256(f, sA, sB, tid);
    if (tid == 255) blockF[blockIdx.x] = pref;
}
// Kernel B: 单 block 1024 线程扫描 blockF（最多 8192 块），
// 把每个块的 incoming carry（0..2）原地写回 blockF[b]。
__global__ void k_crt_block_prefix(u32 *__restrict__ blockF, int nb) {
    __shared__ u32 seg[1024];
    __shared__ u32 carryIn[1024];
    int tid = threadIdx.x;
    int per = (nb + 1023) / 1024;
    int lo = tid * per;
    int hi = lo + per; if (hi > nb) hi = nb;
    u32 cur = 0x24u;
    for (int i = lo; i < hi; i++) cur = crt_compF(cur, blockF[i]);
    seg[tid] = cur;
    __syncthreads();
    if (tid == 0) {
        u32 c = 0;
        for (int t = 0; t < 1024; t++) {
            carryIn[t] = c;
            c = crt_appF(seg[t], c);
        }
    }
    __syncthreads();
    u32 c = carryIn[tid];
    for (int i = lo; i < hi; i++) {
        u32 f = blockF[i];
        blockF[i] = c;
        c = crt_appF(f, c);
    }
}
// Kernel C: 块内再扫一次得到每个位置的 carry，直接写最终 32 位字数组 outWords
// （outWords[j] 与 u64 limb 的小端内存布局一致：2*limb -> low32, 2*limb+1 -> high32）。
__global__ void k_crt_finalize(const u32 *__restrict__ S, int needw, int M,
                               const u32 *__restrict__ blockCarry,
                               u32 *__restrict__ outWords) {
    __shared__ u32 sA[256], sB[256];
    int tid = threadIdx.x;
    int j = blockIdx.x * 256 + tid;
    u32 f = 0x24u;
    u64 t = 0;
    if (j < M) {
        t = crt_t64(S, needw, j);
        f = crt_f_of_t(t);
    }
    (void)crt_block_scan256(f, sA, sB, tid);
    if (j < M) {
        u32 before = (tid == 0) ? 0x24u : sA[tid - 1];
        u32 cin = crt_appF(before, blockCarry[blockIdx.x]);
        u64 u = t + (u64)cin;
        outWords[j] = (u32)u;
    }
}


// ================= fast path v2: persistent grid + Mont + warp shuffle =================
// 设计要点：
//   1. 模乘改用 30-bit 素数专用 Montgomery（32-bit 乘，避免 64x64 Barrett）；
//      全流程（输入/旋转因子/点乘/逆向）保持 Montgomery 域，最后乘 1/n 回普通域。
//   2. 局部小步长蝶形（len=32..2）用 __shfl_xor_sync 在 warp 寄存器内完成，
//      避免 shared memory 小步长 bank conflict，并把 5 级融进同一轮 warp 循环。
//   3. 旋转因子按线程 hoist：一个线程固定同一个 j，跨多个 group 复用同一个 w；
//      共享内存局部大步长也采用无冲突的连续 32-lane 映射。
//   4. 持久 grid：每素数 NC 个 block，NC 由 cudaOccupancy 计算保证全部常驻；
//      block 内部循环处理自己分到的 L=4096 chunk，任意 n（2^2..2^21）统一处理。
__device__ __forceinline__ u32 dmul_mont(u32 a, u32 b, u32 P, u32 ninv) {
    u64 t = (u64)a * (u64)b;
    u32 lo = (u32)t;
    u32 m = lo * ninv;                       // -t * P^{-1} mod 2^32
    u32 u = (u32)(t >> 32) + __umulhi(m, P) + (lo != 0u ? 1u : 0u);
    if (u >= P) u -= P;
    return u;
}
__device__ __forceinline__ u32 addm(u32 a, u32 b, u32 P) {
    u32 s = a + b; if (s >= P) s -= P; return s;
}
__device__ __forceinline__ u32 subm(u32 a, u32 b, u32 P) {
    return (a >= b) ? (a - b) : (a + P - b);
}
__device__ __forceinline__ u32 load_mont(u32 word, u32 P, u32 ninv, u32 r2) {
    u32 v = word % P;
    return dmul_mont(v, r2, P, ninv);         // v * R mod P
}

__device__ __forceinline__ void pbar(volatile int *ctr, int target) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd((int *)ctr, 1);
        while (*(volatile int *)ctr < target) { __nanosleep(32); }
        __threadfence();
    }
    __syncthreads();
}
__device__ __forceinline__ void grid_barrier(volatile int *ctr, int NC, int phase) {
    if (NC > 1) pbar(ctr, NC * phase);
    else __syncthreads();
}

// 全局 DIF 正向一级（len > L）：X[i],X[i+half] -> X[i]=u+v, X[i+half]=(u-v)*w
__device__ __forceinline__ void stage_fwd_global(u32 *__restrict__ X,
        const u32 *__restrict__ twF, int n, int logN, int len,
        int T, int gtid, u32 P, u32 ninv) {
    int half = len >> 1;
    int groups = n / len;
    int loglen = 31 - __clz((unsigned)len);
    int shift = logN - loglen;
    if (T >= half) {
        int loghalf = loglen - 1;
        int j = gtid & (half - 1);
        int m = gtid >> loghalf;
        int q = T >> loghalf;
        int r = T & (half - 1);
        int copies = q + (j < r ? 1 : 0);
        u32 w = twF[(size_t)j << shift];
        for (int g = m; g < groups; g += copies) {
            int i = (g << loglen) + j;
            u32 u = X[i], v = X[i + half];
            X[i] = addm(u, v, P);
            X[i + half] = dmul_mont(subm(u, v, P), w, P, ninv);
        }
    } else {
        for (int j = gtid; j < half; j += T) {
            u32 w = twF[(size_t)j << shift];
            for (int g = 0; g < groups; g++) {
                int i = (g << loglen) + j;
                u32 u = X[i], v = X[i + half];
                X[i] = addm(u, v, P);
                X[i + half] = dmul_mont(subm(u, v, P), w, P, ninv);
            }
        }
    }
}

// 全局 DIT 逆向一级（len > L）：v=X[i+half]*w; X[i]=u+v; X[i+half]=u-v
__device__ __forceinline__ void stage_inv_global(u32 *__restrict__ X,
        const u32 *__restrict__ twI, int n, int logN, int len,
        int T, int gtid, u32 P, u32 ninv) {
    int half = len >> 1;
    int groups = n / len;
    int loglen = 31 - __clz((unsigned)len);
    int shift = logN - loglen;
    if (T >= half) {
        int loghalf = loglen - 1;
        int j = gtid & (half - 1);
        int m = gtid >> loghalf;
        int q = T >> loghalf;
        int r = T & (half - 1);
        int copies = q + (j < r ? 1 : 0);
        u32 w = twI[(size_t)j << shift];
        for (int g = m; g < groups; g += copies) {
            int i = (g << loglen) + j;
            u32 u = X[i];
            u32 v = dmul_mont(X[i + half], w, P, ninv);
            X[i] = addm(u, v, P);
            X[i + half] = subm(u, v, P);
        }
    } else {
        for (int j = gtid; j < half; j += T) {
            u32 w = twI[(size_t)j << shift];
            for (int g = 0; g < groups; g++) {
                int i = (g << loglen) + j;
                u32 u = X[i];
                u32 v = dmul_mont(X[i + half], w, P, ninv);
                X[i] = addm(u, v, P);
                X[i + half] = subm(u, v, P);
            }
        }
    }
}

// 全局 DIF 正向两级融合（radix-4，len 和 len/2 一次读写完成）
__device__ __forceinline__ void stage_fwd_global4(u32 *__restrict__ X,
        const u32 *__restrict__ twF, int n, int logN, int len,
        int T, int gtid, u32 P, u32 ninv) {
    int q = len >> 2;
    int groups = n / len;
    int logq = 31 - __clz((unsigned)q);
    int loglen = logq + 2;
    int shift = logN - loglen;
    if (T >= q) {
        int j = gtid & (q - 1);
        int m = gtid >> logq;
        int qq = T >> logq;
        int r = T & (q - 1);
        int copies = qq + (j < r ? 1 : 0);
        size_t baseTw = (size_t)j << shift;
        u32 w0 = twF[baseTw];
        u32 w1 = twF[baseTw + ((size_t)q << shift)];
        u32 w2 = twF[baseTw << 1];
        for (int g = m; g < groups; g += copies) {
            int i0 = (g << loglen) + j;
            int i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;
            u32 a0 = X[i0], a1 = X[i1], a2 = X[i2], a3 = X[i3];
            u32 b0 = addm(a0, a2, P), b2 = dmul_mont(subm(a0, a2, P), w0, P, ninv);
            u32 b1 = addm(a1, a3, P), b3 = dmul_mont(subm(a1, a3, P), w1, P, ninv);
            X[i0] = addm(b0, b1, P);
            X[i1] = dmul_mont(subm(b0, b1, P), w2, P, ninv);
            X[i2] = addm(b2, b3, P);
            X[i3] = dmul_mont(subm(b2, b3, P), w2, P, ninv);
        }
    } else {
        for (int j = gtid; j < q; j += T) {
            size_t baseTw = (size_t)j << shift;
            u32 w0 = twF[baseTw];
            u32 w1 = twF[baseTw + ((size_t)q << shift)];
            u32 w2 = twF[baseTw << 1];
            for (int g = 0; g < groups; g++) {
                int i0 = (g << loglen) + j;
                int i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;
                u32 a0 = X[i0], a1 = X[i1], a2 = X[i2], a3 = X[i3];
                u32 b0 = addm(a0, a2, P), b2 = dmul_mont(subm(a0, a2, P), w0, P, ninv);
                u32 b1 = addm(a1, a3, P), b3 = dmul_mont(subm(a1, a3, P), w1, P, ninv);
                X[i0] = addm(b0, b1, P);
                X[i1] = dmul_mont(subm(b0, b1, P), w2, P, ninv);
                X[i2] = addm(b2, b3, P);
                X[i3] = dmul_mont(subm(b2, b3, P), w2, P, ninv);
            }
        }
    }
}

// 全局 DIT 逆向两级融合（radix-4，slen 和 2*slen 一次读写完成）
__device__ __forceinline__ void stage_inv_global4(u32 *__restrict__ X,
        const u32 *__restrict__ twI, int n, int logN, int slen,
        int T, int gtid, u32 P, u32 ninv) {
    int q = slen >> 1;
    int llen = slen << 1;
    int groups = n / llen;
    int logq = 31 - __clz((unsigned)q);
    int loglen = logq + 2;
    int shift = logN - loglen;
    if (T >= q) {
        int j = gtid & (q - 1);
        int m = gtid >> logq;
        int qq = T >> logq;
        int r = T & (q - 1);
        int copies = qq + (j < r ? 1 : 0);
        size_t baseTw = (size_t)j << shift;
        u32 wA = twI[baseTw];
        u32 wB = twI[baseTw + (size_t)(n >> 2)];
        u32 wS = twI[baseTw << 1];
        for (int g = m; g < groups; g += copies) {
            int i0 = (g << loglen) + j;
            int i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;
            u32 a0 = X[i0], a1 = X[i1], a2 = X[i2], a3 = X[i3];
            u32 t1 = dmul_mont(a1, wS, P, ninv);
            u32 b0 = addm(a0, t1, P), b1 = subm(a0, t1, P);
            u32 t3 = dmul_mont(a3, wS, P, ninv);
            u32 b2 = addm(a2, t3, P), b3 = subm(a2, t3, P);
            u32 t2 = dmul_mont(b2, wA, P, ninv);
            u32 c0 = addm(b0, t2, P), c2 = subm(b0, t2, P);
            u32 t4 = dmul_mont(b3, wB, P, ninv);
            u32 c1 = addm(b1, t4, P), c3 = subm(b1, t4, P);
            X[i0] = c0; X[i1] = c1; X[i2] = c2; X[i3] = c3;
        }
    } else {
        for (int j = gtid; j < q; j += T) {
            size_t baseTw = (size_t)j << shift;
            u32 wA = twI[baseTw];
            u32 wB = twI[baseTw + (size_t)(n >> 2)];
            u32 wS = twI[baseTw << 1];
            for (int g = 0; g < groups; g++) {
                int i0 = (g << loglen) + j;
                int i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;
                u32 a0 = X[i0], a1 = X[i1], a2 = X[i2], a3 = X[i3];
                u32 t1 = dmul_mont(a1, wS, P, ninv);
                u32 b0 = addm(a0, t1, P), b1 = subm(a0, t1, P);
                u32 t3 = dmul_mont(a3, wS, P, ninv);
                u32 b2 = addm(a2, t3, P), b3 = subm(a2, t3, P);
                u32 t2 = dmul_mont(b2, wA, P, ninv);
                u32 c0 = addm(b0, t2, P), c2 = subm(b0, t2, P);
                u32 t4 = dmul_mont(b3, wB, P, ninv);
                u32 c1 = addm(b1, t4, P), c3 = subm(b1, t4, P);
                X[i0] = c0; X[i1] = c1; X[i2] = c2; X[i3] = c3;
            }
        }
    }
}

// 全局 DIF 正向三级融合（radix-8，len/2/len/4 一次读写完成）
__device__ __forceinline__ void stage_fwd_global8(u32 *__restrict__ X,
        const u32 *__restrict__ twF, int n, int logN, int len,
        int T, int gtid, u32 P, u32 ninv) {
    int q = len >> 3;
    int groups = n / len;
    int logq = 31 - __clz((unsigned)q);
    int loglen = logq + 3;
    int shift = logN - loglen;
    int off1 = n >> 3, off2 = n >> 2;
    if (T >= q) {
        int j = gtid & (q - 1);
        int m = gtid >> logq;
        int qq = T >> logq;
        int r = T & (q - 1);
        int copies = qq + (j < r ? 1 : 0);
        size_t baseTw = (size_t)j << shift;
        u32 w10 = twF[baseTw], w11 = twF[baseTw + off1];
        u32 w12 = twF[baseTw + 2 * off1], w13 = twF[baseTw + 3 * off1];
        u32 w20 = twF[baseTw << 1], w21 = twF[(baseTw << 1) + off2];
        u32 w4 = twF[baseTw << 2];
        for (int g = m; g < groups; g += copies) {
            int i0 = (g << loglen) + j;
            int i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;
            int i4 = i3 + q, i5 = i4 + q, i6 = i5 + q, i7 = i6 + q;
            u32 a0 = X[i0], a1 = X[i1], a2 = X[i2], a3 = X[i3];
            u32 a4 = X[i4], a5 = X[i5], a6 = X[i6], a7 = X[i7];
            u32 b0 = addm(a0, a4, P), b4 = dmul_mont(subm(a0, a4, P), w10, P, ninv);
            u32 b1 = addm(a1, a5, P), b5 = dmul_mont(subm(a1, a5, P), w11, P, ninv);
            u32 b2 = addm(a2, a6, P), b6 = dmul_mont(subm(a2, a6, P), w12, P, ninv);
            u32 b3 = addm(a3, a7, P), b7 = dmul_mont(subm(a3, a7, P), w13, P, ninv);
            u32 c0 = addm(b0, b2, P), c2 = dmul_mont(subm(b0, b2, P), w20, P, ninv);
            u32 c1 = addm(b1, b3, P), c3 = dmul_mont(subm(b1, b3, P), w21, P, ninv);
            u32 c4 = addm(b4, b6, P), c6 = dmul_mont(subm(b4, b6, P), w20, P, ninv);
            u32 c5 = addm(b5, b7, P), c7 = dmul_mont(subm(b5, b7, P), w21, P, ninv);
            X[i0] = addm(c0, c1, P); X[i1] = dmul_mont(subm(c0, c1, P), w4, P, ninv);
            X[i2] = addm(c2, c3, P); X[i3] = dmul_mont(subm(c2, c3, P), w4, P, ninv);
            X[i4] = addm(c4, c5, P); X[i5] = dmul_mont(subm(c4, c5, P), w4, P, ninv);
            X[i6] = addm(c6, c7, P); X[i7] = dmul_mont(subm(c6, c7, P), w4, P, ninv);
        }
    } else {
        for (int j = gtid; j < q; j += T) {
            size_t baseTw = (size_t)j << shift;
            u32 w10 = twF[baseTw], w11 = twF[baseTw + off1];
            u32 w12 = twF[baseTw + 2 * off1], w13 = twF[baseTw + 3 * off1];
            u32 w20 = twF[baseTw << 1], w21 = twF[(baseTw << 1) + off2];
            u32 w4 = twF[baseTw << 2];
            for (int g = 0; g < groups; g++) {
                int i0 = (g << loglen) + j;
                int i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;
                int i4 = i3 + q, i5 = i4 + q, i6 = i5 + q, i7 = i6 + q;
                u32 a0 = X[i0], a1 = X[i1], a2 = X[i2], a3 = X[i3];
                u32 a4 = X[i4], a5 = X[i5], a6 = X[i6], a7 = X[i7];
                u32 b0 = addm(a0, a4, P), b4 = dmul_mont(subm(a0, a4, P), w10, P, ninv);
                u32 b1 = addm(a1, a5, P), b5 = dmul_mont(subm(a1, a5, P), w11, P, ninv);
                u32 b2 = addm(a2, a6, P), b6 = dmul_mont(subm(a2, a6, P), w12, P, ninv);
                u32 b3 = addm(a3, a7, P), b7 = dmul_mont(subm(a3, a7, P), w13, P, ninv);
                u32 c0 = addm(b0, b2, P), c2 = dmul_mont(subm(b0, b2, P), w20, P, ninv);
                u32 c1 = addm(b1, b3, P), c3 = dmul_mont(subm(b1, b3, P), w21, P, ninv);
                u32 c4 = addm(b4, b6, P), c6 = dmul_mont(subm(b4, b6, P), w20, P, ninv);
                u32 c5 = addm(b5, b7, P), c7 = dmul_mont(subm(b5, b7, P), w21, P, ninv);
                X[i0] = addm(c0, c1, P); X[i1] = dmul_mont(subm(c0, c1, P), w4, P, ninv);
                X[i2] = addm(c2, c3, P); X[i3] = dmul_mont(subm(c2, c3, P), w4, P, ninv);
                X[i4] = addm(c4, c5, P); X[i5] = dmul_mont(subm(c4, c5, P), w4, P, ninv);
                X[i6] = addm(c6, c7, P); X[i7] = dmul_mont(subm(c6, c7, P), w4, P, ninv);
            }
        }
    }
}

// 全局 DIT 逆向三级融合（radix-8，slen/2slen/4slen 一次读写完成）
__device__ __forceinline__ void stage_inv_global8(u32 *__restrict__ X,
        const u32 *__restrict__ twI, int n, int logN, int slen,
        int T, int gtid, u32 P, u32 ninv) {
    int q = slen >> 1;
    int glen = slen << 2;                 // 4*slen = 8*q
    int groups = n / glen;
    int logq = 31 - __clz((unsigned)q);
    int loglen = logq + 3;
    int shift = logN - loglen;
    int off1 = n >> 3, off2 = n >> 2, off3 = 3 * (n >> 3);
    if (T >= q) {
        int j = gtid & (q - 1);
        int m = gtid >> logq;
        int qq = T >> logq;
        int r = T & (q - 1);
        int copies = qq + (j < r ? 1 : 0);
        size_t baseTw = (size_t)j << shift;
        u32 w2 = twI[baseTw], w3 = twI[baseTw + off1];
        u32 wa = twI[baseTw + off2], wb = twI[baseTw + off3];
        u32 w20 = twI[baseTw << 1], w21 = twI[(baseTw << 1) + off2];
        u32 ws = twI[baseTw << 2];
        for (int g = m; g < groups; g += copies) {
            int i0 = (g << loglen) + j;
            int i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;
            int i4 = i3 + q, i5 = i4 + q, i6 = i5 + q, i7 = i6 + q;
            u32 a0 = X[i0], a1 = X[i1], a2 = X[i2], a3 = X[i3];
            u32 a4 = X[i4], a5 = X[i5], a6 = X[i6], a7 = X[i7];
            u32 t1 = dmul_mont(a1, ws, P, ninv);
            u32 b0 = addm(a0, t1, P), b1 = subm(a0, t1, P);
            u32 t3 = dmul_mont(a3, ws, P, ninv);
            u32 b2 = addm(a2, t3, P), b3 = subm(a2, t3, P);
            u32 t5 = dmul_mont(a5, ws, P, ninv);
            u32 b4 = addm(a4, t5, P), b5 = subm(a4, t5, P);
            u32 t7 = dmul_mont(a7, ws, P, ninv);
            u32 b6 = addm(a6, t7, P), b7 = subm(a6, t7, P);
            u32 tb2 = dmul_mont(b2, w20, P, ninv);
            u32 c0 = addm(b0, tb2, P), c2 = subm(b0, tb2, P);
            u32 tb3 = dmul_mont(b3, w21, P, ninv);
            u32 c1 = addm(b1, tb3, P), c3 = subm(b1, tb3, P);
            u32 tb6 = dmul_mont(b6, w20, P, ninv);
            u32 c4 = addm(b4, tb6, P), c6 = subm(b4, tb6, P);
            u32 tb7 = dmul_mont(b7, w21, P, ninv);
            u32 c5 = addm(b5, tb7, P), c7 = subm(b5, tb7, P);
            u32 tc4 = dmul_mont(c4, w2, P, ninv);
            u32 tc5 = dmul_mont(c5, w3, P, ninv);
            u32 tc6 = dmul_mont(c6, wa, P, ninv);
            u32 tc7 = dmul_mont(c7, wb, P, ninv);
            X[i0] = addm(c0, tc4, P); X[i4] = subm(c0, tc4, P);
            X[i1] = addm(c1, tc5, P); X[i5] = subm(c1, tc5, P);
            X[i2] = addm(c2, tc6, P); X[i6] = subm(c2, tc6, P);
            X[i3] = addm(c3, tc7, P); X[i7] = subm(c3, tc7, P);
        }
    } else {
        for (int j = gtid; j < q; j += T) {
            size_t baseTw = (size_t)j << shift;
            u32 w2 = twI[baseTw], w3 = twI[baseTw + off1];
            u32 wa = twI[baseTw + off2], wb = twI[baseTw + off3];
            u32 w20 = twI[baseTw << 1], w21 = twI[(baseTw << 1) + off2];
            u32 ws = twI[baseTw << 2];
            for (int g = 0; g < groups; g++) {
                int i0 = (g << loglen) + j;
                int i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;
                int i4 = i3 + q, i5 = i4 + q, i6 = i5 + q, i7 = i6 + q;
                u32 a0 = X[i0], a1 = X[i1], a2 = X[i2], a3 = X[i3];
                u32 a4 = X[i4], a5 = X[i5], a6 = X[i6], a7 = X[i7];
                u32 t1 = dmul_mont(a1, ws, P, ninv);
                u32 b0 = addm(a0, t1, P), b1 = subm(a0, t1, P);
                u32 t3 = dmul_mont(a3, ws, P, ninv);
                u32 b2 = addm(a2, t3, P), b3 = subm(a2, t3, P);
                u32 t5 = dmul_mont(a5, ws, P, ninv);
                u32 b4 = addm(a4, t5, P), b5 = subm(a4, t5, P);
                u32 t7 = dmul_mont(a7, ws, P, ninv);
                u32 b6 = addm(a6, t7, P), b7 = subm(a6, t7, P);
                u32 tb2 = dmul_mont(b2, w20, P, ninv);
                u32 c0 = addm(b0, tb2, P), c2 = subm(b0, tb2, P);
                u32 tb3 = dmul_mont(b3, w21, P, ninv);
                u32 c1 = addm(b1, tb3, P), c3 = subm(b1, tb3, P);
                u32 tb6 = dmul_mont(b6, w20, P, ninv);
                u32 c4 = addm(b4, tb6, P), c6 = subm(b4, tb6, P);
                u32 tb7 = dmul_mont(b7, w21, P, ninv);
                u32 c5 = addm(b5, tb7, P), c7 = subm(b5, tb7, P);
                u32 tc4 = dmul_mont(c4, w2, P, ninv);
                u32 tc5 = dmul_mont(c5, w3, P, ninv);
                u32 tc6 = dmul_mont(c6, wa, P, ninv);
                u32 tc7 = dmul_mont(c7, wb, P, ninv);
                X[i0] = addm(c0, tc4, P); X[i4] = subm(c0, tc4, P);
                X[i1] = addm(c1, tc5, P); X[i5] = subm(c1, tc5, P);
                X[i2] = addm(c2, tc6, P); X[i6] = subm(c2, tc6, P);
                X[i3] = addm(c3, tc7, P); X[i7] = subm(c3, tc7, P);
            }
        }
    }
}

// 共享内存 DIF 正向一级（len = 64..L，half>=32，无 bank conflict）
__device__ __forceinline__ void stage_fwd_shared(u32 *__restrict__ sx,
        const u32 *__restrict__ twF, int n, int logN, int L, int len,
        u32 P, u32 ninv) {
    int tid = threadIdx.x, T = blockDim.x;
    int half = len >> 1;
    int groups = L / len;
    int loglen = 31 - __clz((unsigned)len);
    int shift = logN - loglen;
    if (T >= half) {
        int loghalf = loglen - 1;
        int j = tid & (half - 1);
        int m = tid >> loghalf;
        int q = T >> loghalf;
        int r = T & (half - 1);
        int copies = q + (j < r ? 1 : 0);
        u32 w = twF[(size_t)j << shift];
        for (int g = m; g < groups; g += copies) {
            int i = (g << loglen) + j;
            u32 u = sx[i], v = sx[i + half];
            sx[i] = addm(u, v, P);
            sx[i + half] = dmul_mont(subm(u, v, P), w, P, ninv);
        }
    } else {
        for (int j = tid; j < half; j += T) {
            u32 w = twF[(size_t)j << shift];
            for (int g = 0; g < groups; g++) {
                int i = (g << loglen) + j;
                u32 u = sx[i], v = sx[i + half];
                sx[i] = addm(u, v, P);
                sx[i + half] = dmul_mont(subm(u, v, P), w, P, ninv);
            }
        }
    }
}

// 共享内存 DIT 逆向一级（len = 64..L）
__device__ __forceinline__ void stage_inv_shared(u32 *__restrict__ sx,
        const u32 *__restrict__ twI, int n, int logN, int L, int len,
        u32 P, u32 ninv) {
    int tid = threadIdx.x, T = blockDim.x;
    int half = len >> 1;
    int groups = L / len;
    int loglen = 31 - __clz((unsigned)len);
    int shift = logN - loglen;
    if (T >= half) {
        int loghalf = loglen - 1;
        int j = tid & (half - 1);
        int m = tid >> loghalf;
        int q = T >> loghalf;
        int r = T & (half - 1);
        int copies = q + (j < r ? 1 : 0);
        u32 w = twI[(size_t)j << shift];
        for (int g = m; g < groups; g += copies) {
            int i = (g << loglen) + j;
            u32 u = sx[i];
            u32 v = dmul_mont(sx[i + half], w, P, ninv);
            sx[i] = addm(u, v, P);
            sx[i + half] = subm(u, v, P);
        }
    } else {
        for (int j = tid; j < half; j += T) {
            u32 w = twI[(size_t)j << shift];
            for (int g = 0; g < groups; g++) {
                int i = (g << loglen) + j;
                u32 u = sx[i];
                u32 v = dmul_mont(sx[i + half], w, P, ninv);
                sx[i] = addm(u, v, P);
                sx[i + half] = subm(u, v, P);
            }
        }
    }
}

// 通用小 n (L<32) 共享内存 DIF / DIT 一级
__device__ __forceinline__ void stage_fwd_shared_generic(u32 *__restrict__ sx,
        const u32 *__restrict__ twF, int n, int logN, int L, int len,
        u32 P, u32 ninv) {
    int half = len >> 1;
    int loglen = 31 - __clz((unsigned)len);
    int shift = logN - loglen;
    for (int idx = threadIdx.x; idx < (L >> 1); idx += blockDim.x) {
        int j = idx & (half - 1);
        int i = ((idx - j) << 1) + j;
        u32 w = twF[(size_t)j << shift];
        u32 u = sx[i], v = sx[i + half];
        sx[i] = addm(u, v, P);
        sx[i + half] = dmul_mont(subm(u, v, P), w, P, ninv);
    }
}
__device__ __forceinline__ void stage_inv_shared_generic(u32 *__restrict__ sx,
        const u32 *__restrict__ twI, int n, int logN, int L, int len,
        u32 P, u32 ninv) {
    int half = len >> 1;
    int loglen = 31 - __clz((unsigned)len);
    int shift = logN - loglen;
    for (int idx = threadIdx.x; idx < (L >> 1); idx += blockDim.x) {
        int j = idx & (half - 1);
        int i = ((idx - j) << 1) + j;
        u32 w = twI[(size_t)j << shift];
        u32 u = sx[i];
        u32 v = dmul_mont(sx[i + half], w, P, ninv);
        sx[i] = addm(u, v, P);
        sx[i + half] = subm(u, v, P);
    }
}

static const u32 FAST_C = 4096u;
__global__ void __launch_bounds__(256, 4)
k_fast_fused(u32 *__restrict__ A, u32 *__restrict__ B,
             const u64 *__restrict__ inA, int la,
             const u64 *__restrict__ inB, int lb,
             int n, int logN, int square,
             const u32 *__restrict__ TW,
             int *__restrict__ bar,
             u32 s0, u32 s1, u32 s2,
             u32 n0, u32 n1, u32 n2,
             u32 r20, u32 r21, u32 r22) {
    __shared__ u32 sx[FAST_C];
    int p = blockIdx.y;
    int b = blockIdx.x;
    int NC = gridDim.x;
    u32 P    = (p == 0 ? BP1 : (p == 1 ? BP2 : BP3));
    u32 NINV = (p == 0 ? n0  : (p == 1 ? n1  : n2));
    u32 R2   = (p == 0 ? r20 : (p == 1 ? r21 : r22));
    u32 sc   = (p == 0 ? s0  : (p == 1 ? s1  : s2));
    const u32 *twF = TW + (size_t)p * n;
    const u32 *twI = twF + (n >> 1);
    u32 *base  = A + (size_t)p * n;
    u32 *baseB = B + (size_t)p * n;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int NW = blockDim.x >> 5;
    int L = (n < (int)FAST_C) ? n : (int)FAST_C;
    int chunks = n / L;
    int phase = 0;
    int T = NC * blockDim.x;
    int gtid = b * blockDim.x + tid;

    // 小步长旋转因子存 shared（按 lane 索引，释放 10 个寄存器），跨 chunk 复用
    __shared__ u32 swf[5][32], swi[5][32];
    if (L >= 32 && tid < 160) {
        int st = tid >> 5;
        int ln = tid & 31;
        int loglenF = 5 - st;                    // 5..1 => len 32..2
        int halfF = 1 << (loglenF - 1);
        int jF = ln & (halfF - 1);
        swf[st][ln] = twF[(size_t)jF << (logN - loglenF)];
        int loglenI = st + 1;                    // 1..5 => len 2..32
        int halfI = 1 << (loglenI - 1);
        int jI = ln & (halfI - 1);
        swi[st][ln] = twI[(size_t)jI << (logN - loglenI)];
    }
    __syncthreads();

    // ---------- 正向 DIF：A、B 各自整段 ----------
    for (int which = 0; which < (square ? 1 : 2); which++) {
        u32 *X = which ? baseB : base;
        const u64 *in = which ? inB : inA;
        int len0 = which ? lb : la;
        // 自然序载入并转 Montgomery 域
        for (int idx = b * blockDim.x + tid; idx < n; idx += NC * blockDim.x) {
            u32 v = 0;
            if (idx < 2 * len0) {
                u64 limb = in[idx >> 1];
                u32 word = (idx & 1) ? (u32)(limb >> 32) : (u32)(limb & 0xffffffffULL);
                v = load_mont(word, P, NINV, R2);
            }
            X[idx] = v;
        }
        grid_barrier(&bar[p], NC, ++phase);
        // 全局 DIF stages: 三级融合 radix-8，其余 radix-4 / radix-2
        for (int len = n; len > L; ) {
            if ((len >> 2) > L) {
                stage_fwd_global8(X, twF, n, logN, len, T, gtid, P, NINV);
                len >>= 3;
            } else if ((len >> 1) > L) {
                stage_fwd_global4(X, twF, n, logN, len, T, gtid, P, NINV);
                len >>= 2;
            } else {
                stage_fwd_global(X, twF, n, logN, len, T, gtid, P, NINV);
                len >>= 1;
            }
            grid_barrier(&bar[p], NC, ++phase);
        }
        // 局部 chunk 处理：shared 大步长 + warp shuffle 小步长
        for (int chunk = b; chunk < chunks; chunk += NC) {
            int goff = chunk * L;
            for (int i = tid; i < L; i += blockDim.x) sx[i] = X[goff + i];
            __syncthreads();
            if (L < 32) {
                for (int len = L; len >= 2; len >>= 1) {
                    stage_fwd_shared_generic(sx, twF, n, logN, L, len, P, NINV);
                    __syncthreads();
                }
            } else {
                for (int len = L; len >= 64; len >>= 1) {
                    stage_fwd_shared(sx, twF, n, logN, L, len, P, NINV);
                    __syncthreads();
                }
                for (int off = warp * 32; off < L; off += NW * 32) {
                    u32 x = sx[off + lane];
                    #pragma unroll
                    for (int st = 0; st < 5; st++) {
                        int half = 16 >> st;     // len=32..2
                        u32 partner = __shfl_xor_sync(0xffffffffu, x, half);
                        bool hi = (lane & half) != 0;
                        if (!hi) x = addm(x, partner, P);
                        else x = dmul_mont(subm(partner, x, P), swf[st][lane], P, NINV);
                    }
                    sx[off + lane] = x;
                }
                __syncthreads();
            }
            for (int i = tid; i < L; i += blockDim.x) X[goff + i] = sx[i];
            __syncthreads();
        }
    }

    // ---------- 点乘 + 局部逆向 DIT + 提前乘 1/n ----------
    for (int chunk = b; chunk < chunks; chunk += NC) {
        int goff = chunk * L;
        if (L < 32) {
            for (int i = tid; i < L; i += blockDim.x) {
                u32 x = dmul_mont(base[goff + i],
                                  square ? base[goff + i] : baseB[goff + i],
                                  P, NINV);
                sx[i] = x;
            }
            __syncthreads();
            for (int len = 2; len <= L; len <<= 1) {
                stage_inv_shared_generic(sx, twI, n, logN, L, len, P, NINV);
                __syncthreads();
            }
        } else {
            for (int off = warp * 32; off < L; off += NW * 32) {
                int idx = goff + off + lane;
                u32 x = dmul_mont(base[idx], square ? base[idx] : baseB[idx], P, NINV);
                #pragma unroll
                for (int st = 0; st < 5; st++) {
                    int half = 1 << st;          // len=2..32
                    u32 partner = __shfl_xor_sync(0xffffffffu, x, half);
                    bool hi = (lane & half) != 0;
                    u32 t = dmul_mont(hi ? x : partner, swi[st][lane], P, NINV);
                    if (!hi) x = addm(x, t, P);
                    else x = subm(partner, t, P);
                }
                sx[off + lane] = x;
            }
            __syncthreads();
            for (int len = 64; len <= L; len <<= 1) {
                stage_inv_shared(sx, twI, n, logN, L, len, P, NINV);
                __syncthreads();
            }
        }
        // 乘 1/n（普通域标量），之后全局逆向阶段数据回到普通域
        for (int i = tid; i < L; i += blockDim.x) {
            base[goff + i] = dmul_mont(sx[i], sc, P, NINV);
        }
        __syncthreads();
    }
    grid_barrier(&bar[p], NC, ++phase);

    // ---------- 全局逆向 DIT stages: 三级融合 radix-8，其余 radix-4 / radix-2 ----------
    for (int len = (L << 1); len <= n; ) {
        if ((len << 2) <= n) {
            stage_inv_global8(base, twI, n, logN, len, T, gtid, P, NINV);
            len <<= 3;
        } else if ((len << 1) <= n) {
            stage_inv_global4(base, twI, n, logN, len, T, gtid, P, NINV);
            len <<= 2;
        } else {
            stage_inv_global(base, twI, n, logN, len, T, gtid, P, NINV);
            len <<= 1;
        }
        if (len <= n) grid_barrier(&bar[p], NC, ++phase);
    }
}

// ---------------- context ----------------
struct GpuCtx {
    int n;                 // 当前缓冲能容纳的变换长度
    u32 *dA;               // 3*n
    u32 *dB;               // 3*n  (mul 用)
    u32 *dTW;              // 3*n  (每素数 n/2 fwd + n/2 inv, Montgomery 表)
    u32 *dTWLegacy;        // 3*n  (per-stage ntt3 回退用的普通域表)
    int nTwLegacy;
    u64 *dInA, *dInB;      // 输入 limb（设备端，内核不能解引用主机指针）
    int capIn;
    u64 *dLo; u32 *dHi; int capW;
    int *dBar;
    int fastReady;
    int maxNC;
    int maxBlocks;
    int coop;
    GpuCtx() : n(0), dA(0), dB(0), dTW(0), dTWLegacy(0), nTwLegacy(0),
               dInA(0), dInB(0), capIn(0),
               dLo(0), dHi(0), capW(0), fastReady(0), dBar(0), maxNC(0),
               maxBlocks(0), coop(0) {}
};

static void ctxFree(GpuCtx *c) {
    if (!c) return;
    if (c->dA) cudaFree(c->dA);
    if (c->dB) cudaFree(c->dB);
    if (c->dTW) cudaFree(c->dTW);
    if (c->dTWLegacy) cudaFree(c->dTWLegacy);
    if (c->dInA) cudaFree(c->dInA);
    if (c->dInB) cudaFree(c->dInB);
    if (c->dLo) cudaFree(c->dLo);
    if (c->dHi) cudaFree(c->dHi);
    if (c->dBar) cudaFree(c->dBar);
    delete c;
}

// One context per thread; thread exit automatically frees that thread's
// device buffers (gjcuda_release still only releases the current thread).
struct GpuCtxHolder {
    GpuCtx *p;
    GpuCtxHolder() : p(0) {}
    ~GpuCtxHolder() { if (p) { ctxFree(p); p = 0; } }
};
static thread_local GpuCtxHolder g_ctxOwner;
static std::atomic<unsigned long long> g_releaseGen{1};
static thread_local unsigned long long g_ctxGen = 1;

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
        if (c->dTWLegacy) { cudaFree(c->dTWLegacy); c->dTWLegacy = 0; c->nTwLegacy = 0; }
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
        u32 Rmod = (u32)((1ULL << 32) % P);
        u32 *f = &h[(size_t)p * n];
        u32 *iv = f + n / 2;
        f[0] = Rmod; iv[0] = Rmod;
        for (int k = 1; k < n / 2; k++) {
            f[k] = (u32)((u64)f[k - 1] * rn % P);
            iv[k] = (u32)((u64)iv[k - 1] * rinv % P);
        }
    }
    if (cudaMemcpy(c->dTW, h.data(), (size_t)3 * n * sizeof(u32), cudaMemcpyHostToDevice) != cudaSuccess)
        return -5;
    if (!c->dBar) {
        cudaError_t be = cudaMalloc((void **)&c->dBar, 3 * sizeof(int));
        if (be != cudaSuccess) { cudaGetLastError(); return -4; }
        cudaMemset(c->dBar, 0, 3 * sizeof(int));
    }
    if (c->coop == 0) {
        int coop = 0;
        cudaError_t ce = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, 0);
        c->coop = (ce == cudaSuccess && coop != 0) ? 1 : -1;
        if (ce != cudaSuccess) cudaGetLastError();
    }
    if (c->maxNC <= 0) {
        int occ = 0, sm = 0;
        cudaError_t oe = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_fast_fused, 256, 0);
        cudaError_t se = cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
        if (oe != cudaSuccess || se != cudaSuccess || occ <= 0 || sm <= 0) {
            cudaGetLastError();
            c->maxBlocks = 0;
            c->maxNC = 0;
            c->fastReady = 0;
        } else {
            c->maxBlocks = occ * sm;
            int m = c->maxBlocks / 3;   // grid.y = 3 primes, all blocks must be resident
            c->maxNC = m;
            c->fastReady = (c->coop > 0 && c->maxNC > 0) ? 1 : 0;
        }
    }
    c->n = n;
    return 0;
}

// ntt3 回退路径用普通域旋转因子（快速路径的表是 Montgomery 域，不能混用）。
static int ensure_legacy_tw(GpuCtx *c, int n) {
    if (c->dTWLegacy && c->nTwLegacy == n) return 0;
    if (c->dTWLegacy) { cudaFree(c->dTWLegacy); c->dTWLegacy = 0; c->nTwLegacy = 0; }
    if (cudaMalloc((void **)&c->dTWLegacy, (size_t)3 * n * sizeof(u32)) != cudaSuccess) {
        cudaGetLastError(); return -4;
    }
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
    if (cudaMemcpy(c->dTWLegacy, h.data(), (size_t)3 * n * sizeof(u32), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError(); return -5;
    }
    c->nTwLegacy = n;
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


// 快速路径：全 n 范围（2^2..2^21）走常驻 grid + 自旋屏障，单 kernel 完成全部 NTT；
// 随后 GPU 端 Garner CRT + 并行进位链直接生成最终 64 位 limb，主机只做一次 D2H。
// L=4096 / 共享内存约 18KB，occupancy 4 blocks/SM（NC 动态由 cudaOccupancy 保证常驻）。
static int mul_impl_fast(GpuCtx *c, const u64 *a, int la, const u64 *b, int lb,
                         bool square, int n, int logN, u64 *out, int *outLen) {
    int needw = 2 * (la + lb) - 1;
    if (!c->dBar) return -4;
    cudaError_t me = cudaMemsetAsync(c->dBar, 0, 3 * sizeof(int));
    if (me != cudaSuccess) { g_lastErr = (int)me; return -4; }
    u32 s0 = hostModPow((u64)n, (u64)BP1 - 2, BP1);
    u32 s1 = hostModPow((u64)n, (u64)BP2 - 2, BP2);
    u32 s2 = hostModPow((u64)n, (u64)BP3 - 2, BP3);
    int localL = (n < (int)FAST_C) ? n : (int)FAST_C;
    int chunks = n / localL;
    int NC = chunks < c->maxNC ? chunks : c->maxNC;
    if (NC < 1) NC = 1;
    // All blocks of the cooperative grid must fit on the device at once.
    if (c->coop <= 0 || c->maxNC <= 0 || NC > c->maxNC || 3 * NC > c->maxBlocks)
        return -30;
    dim3 grid((unsigned)NC, 3, 1);
    dim3 block(256, 1, 1);
    u32 *argA = c->dA, *argB = c->dB;
    const u64 *argInA = c->dInA, *argInB = c->dInB;
    int argLa = la, argLb = lb, argN = n, argLogN = logN, argSquare = square ? 1 : 0;
    const u32 *argTW = c->dTW;
    int *argBar = c->dBar;
    u32 argS0 = s0, argS1 = s1, argS2 = s2;
    u32 argN0 = BNINV[0], argN1 = BNINV[1], argN2 = BNINV[2];
    u32 argR20 = BR2[0], argR21 = BR2[1], argR22 = BR2[2];
    void *args[] = {
        &argA, &argB, &argInA, &argLa, &argInB, &argLb,
        &argN, &argLogN, &argSquare, &argTW, &argBar,
        &argS0, &argS1, &argS2, &argN0, &argN1, &argN2,
        &argR20, &argR21, &argR22
    };
    (void)cudaGetLastError();
    cudaError_t le = cudaLaunchCooperativeKernel((const void *)k_fast_fused, grid, block, args, 0, 0);
    if (le != cudaSuccess) {
        cudaGetLastError();
        if (le == cudaErrorCooperativeLaunchTooLarge) return -30;
        g_lastErr = (int)le;
        return -10;
    }
    int M = needw + 1;
    dim3 gc((unsigned)((needw + 255) / 256), 1, 1);
    k_fast_crt<<<gc, 256>>>(c->dA, n, needw, c->dB);
    { cudaError_t le = cudaGetLastError(); if (le != cudaSuccess) { g_lastErr = (int)le; return -12; } }
    int nb = (M + 255) / 256;
    k_crt_block_summary<<<nb, 256>>>(c->dB, needw, M, c->dHi);
    { cudaError_t le = cudaGetLastError(); if (le != cudaSuccess) { g_lastErr = (int)le; return -13; } }
    k_crt_block_prefix<<<1, 1024>>>(c->dHi, nb);
    { cudaError_t le = cudaGetLastError(); if (le != cudaSuccess) { g_lastErr = (int)le; return -14; } }
    k_crt_finalize<<<nb, 256>>>(c->dB, needw, M, c->dHi, (u32 *)c->dLo);
    { cudaError_t le = cudaGetLastError(); if (le != cudaSuccess) { g_lastErr = (int)le; return -15; } }
    cudaError_t se = cudaDeviceSynchronize();
    if (se != cudaSuccess) { g_lastErr = (int)se; cudaGetLastError(); return -8; }

    int outn = la + lb;
    if (cudaMemcpy(out, c->dLo, (size_t)outn * sizeof(u64), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
    int resL = outn;
    while (resL > 0 && out[resL - 1] == 0) resL--;
    *outLen = resL;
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

    unsigned long long genNow = g_releaseGen.load(std::memory_order_acquire);
    if (g_ctxGen != genNow) { if (g_ctxOwner.p) { ctxFree(g_ctxOwner.p); g_ctxOwner.p = 0; } g_ctxGen = genNow; }
    if (!g_ctxOwner.p) g_ctxOwner.p = new GpuCtx();
    GpuCtx *c = g_ctxOwner.p;
    int rc = ensure_ctx(c, n);
    if (rc != 0) {
        cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) g_lastErr = (int)le;
        return rc;
    }

    int needIn0 = la > lb ? la : lb;
    if (c->capIn < needIn0) {
        if (c->dInA) { cudaFree(c->dInA); c->dInA = 0; }
        if (c->dInB) { cudaFree(c->dInB); c->dInB = 0; }
        c->capIn = 0;
        if (cudaMalloc((void **)&c->dInA, (size_t)needIn0 * sizeof(u64)) != cudaSuccess ||
            cudaMalloc((void **)&c->dInB, (size_t)needIn0 * sizeof(u64)) != cudaSuccess) return -4;
        c->capIn = needIn0;
    }
    if (cudaMemcpy(c->dInA, a, (size_t)la * sizeof(u64), cudaMemcpyHostToDevice) != cudaSuccess) return -7;
    if (!square) {
        if (cudaMemcpy(c->dInB, b, (size_t)lb * sizeof(u64), cudaMemcpyHostToDevice) != cudaSuccess) return -7;
    }
    int localL = (n < (int)FAST_C) ? n : (int)FAST_C;
    int chunks = n / localL;
    int ncTry = chunks < c->maxNC ? chunks : c->maxNC;
    if (ncTry < 1) ncTry = 1;
    if (c->fastReady && c->coop > 0 && c->maxNC > 0 && 3 * ncTry <= c->maxBlocks) {
        if (c->capW < needw) {
            if (c->dLo) { cudaFree(c->dLo); c->dLo = 0; }
            if (c->dHi) { cudaFree(c->dHi); c->dHi = 0; }
            c->capW = 0;
            if (cudaMalloc((void **)&c->dLo, (size_t)needw * sizeof(u64)) != cudaSuccess ||
                cudaMalloc((void **)&c->dHi, (size_t)needw * sizeof(u32)) != cudaSuccess) return -4;
            c->capW = needw;
        }
        int frc = mul_impl_fast(c, a, la, b, lb, square, n, logN, out, outLen);
        if (frc != -30) return frc;
        // Cooperative launch refused (occupancy/race): fall through to the
        // per-stage ntt3 path instead of spinning on a non-resident grid.
    }

    if (ensure_legacy_tw(c, n) != 0) return -4;
    const u32 *twLegacy = c->dTWLegacy;
    const int TH = 256;
    int bw = (n + TH - 1) / TH;
    dim3 gw((unsigned)bw, 3, 1);

    // load A
    k_load<<<gw, TH>>>(c->dA, n, c->dInA, la);
    { cudaError_t le = cudaGetLastError(); if (le != cudaSuccess) { g_lastErr = (int)le; return -7; } }
    if (!square) {
        k_load<<<gw, TH>>>(c->dB, n, c->dInB, lb);
        { cudaError_t le = cudaGetLastError(); if (le != cudaSuccess) { g_lastErr = (int)le; return -7; } }
        ntt3(c->dA, n, logN, twLegacy, false);
        ntt3(c->dB, n, logN, twLegacy, false);
    } else {
        ntt3(c->dA, n, logN, twLegacy, false);
    }
    {
        int b = (n + TH - 1) / TH;
        dim3 g((unsigned)b, 3, 1);
        k_point<<<g, TH>>>(c->dA, c->dB, n, square ? 1 : 0);
    }
    ntt3(c->dA, n, logN, twLegacy, true);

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
    if (g_ctxOwner.p) { ctxFree(g_ctxOwner.p); g_ctxOwner.p = 0; }
    g_ctxGen = g_releaseGen.load(std::memory_order_acquire);
}
GJBIN_CUDA_API void gjbin_cuda_release_all(void) {
    // Generation bump: other threads free their context on next call or at thread exit.
    g_releaseGen.fetch_add(1, std::memory_order_acq_rel);
    if (g_ctxOwner.p) { ctxFree(g_ctxOwner.p); g_ctxOwner.p = 0; }
    g_ctxGen = g_releaseGen.load(std::memory_order_acquire);
}

GJBIN_CUDA_API int gjbin_cuda_mul(const u64 *a, int la, const u64 *b, int lb,
                   u64 *out, int *outLen, int square) {
    g_lastErr = 0;
    int rc = mul_impl(a, la, b, lb, square != 0, out, outLen);
    if (rc != 0 && g_lastErr == 0) g_lastErr = rc;
    return rc;
}

/* 不受总开关限制的显式乘法（Gpu::Mul 用） */
GJBIN_CUDA_API int gjbin_cuda_mul_direct(const u64 *a, int la, const u64 *b, int lb,
                          u64 *out, int *outLen, int square) {
    g_lastErr = 0;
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
    g_lastErr = 0;
    int done = 0;
    for (int j = 0; j < jobs; j++) {
        int ol = 0;
        int rc = mul_impl(A + (size_t)j * lda, la[j], B + (size_t)j * ldb, lb[j],
                          square != 0, out + (size_t)j * ldo, &ol);
        if (rc != 0) { if (g_lastErr == 0) g_lastErr = rc; return rc; }
        outLens[j] = ol;
        done++;
    }
    return 0;
}

}  /* extern "C" */