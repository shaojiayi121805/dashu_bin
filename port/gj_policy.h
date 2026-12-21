// GJ 能力向量 → 策略推导原型（不按机型名硬编码；型号只是能力向量的样本）
// 用于回答“不同机型（举一反 30000）”：任何机器只需填 MachineProfile，策略由规则推导。
#ifndef GJ_POLICY_H
#define GJ_POLICY_H

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace gjpolicy {

enum class Arch { Generic, X86_64, ARM64, RISCV64, LoongArch64 };
enum class Compiler { GCC, Clang, MSVC, Other };
enum class OS { Windows, Linux, MacOS, Other };
enum class Gpu { None, Nvidia, Amd, Intel, Apple };

struct MachineProfile {
    std::string name;
    Arch arch = Arch::Generic;
    int ptrBits = 64;
    bool bigEndian = false;
    // x86 / generic SIMD capability bits (ARM/RISC-V use arch flags below)
    bool sse2 = false, avx1 = false, avx2 = false, avx512f = false, avx512bw = false, avx512ifma = false;
    bool bmi2 = false, adx = false;
    bool hasU128 = true;
    // other arch features
    bool neon = false, sve = false, rvv = false, lsx = false, lasx = false;
    Compiler compiler = Compiler::GCC;
    OS os = OS::Windows;
    // topology
    int coresPhysical = 1;
    int coresLogical = 1;
    int pCores = 0, eCores = 0;      // 0 = 同构；>0 = 混合核
    int ccdCount = 1, numaNodes = 1;
    int l2KB = 256, l3KB = 1024;
    bool l3Asymmetric = false;       // 如 X3D：一个 CCD 带大缓存
    int l3LargePerCcdKB = 0;
    int memChannels = 2;
    bool osAffinity = true, osHugePages = false;
    Gpu gpu = Gpu::None;
};

enum class BitwiseBackend { Scalar, SSE2, AVX1, AVX2, AVX512, NEON, SVE, RVV, LSX, LASX };
enum class IntVecBackend { Scalar, SSE2, AVX2, AVX512, NEON, SVE, RVV, LSX, LASX };
enum class Mul1Backend { Scalar, U128, MulxAdx, ArmUmulh };
enum class LehmerBackend { Scalar, FusedAsm, Intrinsic };
enum class NttBackend { Scalar, AVX2, AVX512, NEON, SVE, RVV, LSX };
enum class GpuBackend { None, CUDA, HIP, SYCL, Metal };

struct DispatchPolicy {
    BitwiseBackend bitwise = BitwiseBackend::Scalar;
    IntVecBackend addsub = IntVecBackend::Scalar;
    IntVecBackend shift = IntVecBackend::Scalar;
    Mul1Backend mul1 = Mul1Backend::Scalar;
    LehmerBackend lehmer = LehmerBackend::Scalar;
    NttBackend ntt = NttBackend::Scalar;
    GpuBackend gpu = GpuBackend::None;
    int workerThreads = 1;
    int spinWorkers = 0;
    int parallelThresholdLimbs = 16384;
    int nttThresholdLimbs = 1024;
    int cacheBlockKB = 64;
    bool preferBigCores = false;
    bool numaBind = false;
    bool useHugePages = false;
    bool useTebFastPath = false;
    std::string reason;
};

inline int clampInt(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// 纯函数：同一能力向量永远得到同一策略；不读取型号名。
inline DispatchPolicy derivePolicy(const MachineProfile &p) {
    DispatchPolicy q;
    // 1) 位运算：按最高可用且真的支持该操作的向量宽度
    if (p.arch == Arch::X86_64) {
        if (p.avx512f) q.bitwise = BitwiseBackend::AVX512;
        else if (p.avx2) q.bitwise = BitwiseBackend::AVX2;
        else if (p.avx1) q.bitwise = BitwiseBackend::AVX1;
        else if (p.sse2) q.bitwise = BitwiseBackend::SSE2;
    } else if (p.arch == Arch::ARM64) {
        q.bitwise = p.sve ? BitwiseBackend::SVE : (p.neon ? BitwiseBackend::NEON : BitwiseBackend::Scalar);
    } else if (p.arch == Arch::RISCV64) {
        q.bitwise = p.rvv ? BitwiseBackend::RVV : BitwiseBackend::Scalar;
    } else if (p.arch == Arch::LoongArch64) {
        q.bitwise = p.lasx ? BitwiseBackend::LASX : (p.lsx ? BitwiseBackend::LSX : BitwiseBackend::Scalar);
    }

    // 2) 64 位整数加/减/移位：AVX1 没有 256 位整数加/移位，AVX1-only 落 SSE2
    if (p.arch == Arch::X86_64) {
        if (p.avx512f) q.addsub = IntVecBackend::AVX512;
        else if (p.avx2) q.addsub = IntVecBackend::AVX2;
        else if (p.sse2) q.addsub = IntVecBackend::SSE2;
        q.shift = q.addsub;
    } else if (p.arch == Arch::ARM64) {
        IntVecBackend v = p.sve ? IntVecBackend::SVE : (p.neon ? IntVecBackend::NEON : IntVecBackend::Scalar);
        q.addsub = q.shift = v;
    } else if (p.arch == Arch::RISCV64) {
        q.addsub = q.shift = p.rvv ? IntVecBackend::RVV : IntVecBackend::Scalar;
    } else if (p.arch == Arch::LoongArch64) {
        q.addsub = q.shift = p.lasx ? IntVecBackend::LASX : (p.lsx ? IntVecBackend::LSX : IntVecBackend::Scalar);
    }

    // 3) 标量乘加/Lehmer：有硬件 mulx+adx 才走 x86 融合汇编；MSVC 暂走内建/u128
    if (p.arch == Arch::X86_64 && p.bmi2 && p.adx) {
        q.mul1 = Mul1Backend::MulxAdx;
        q.lehmer = (p.compiler == Compiler::GCC || p.compiler == Compiler::Clang) ? LehmerBackend::FusedAsm : LehmerBackend::Intrinsic;
    } else if (p.arch == Arch::ARM64) {
        q.mul1 = Mul1Backend::ArmUmulh;
        q.lehmer = LehmerBackend::Scalar;
    } else if (p.hasU128) {
        q.mul1 = Mul1Backend::U128;
        q.lehmer = LehmerBackend::Scalar;
    } else {
        q.mul1 = Mul1Backend::Scalar;
        q.lehmer = LehmerBackend::Scalar;
    }

    // 4) NTT：按向量后端选，不支持的统一回标量 NTT
    if (p.arch == Arch::X86_64) {
        if (p.avx512f) q.ntt = NttBackend::AVX512;
        else if (p.avx2 && (p.compiler == Compiler::GCC || p.compiler == Compiler::Clang)) q.ntt = NttBackend::AVX2;
        else q.ntt = NttBackend::Scalar;
    } else if (p.arch == Arch::ARM64) {
        q.ntt = p.sve ? NttBackend::SVE : (p.neon ? NttBackend::NEON : NttBackend::Scalar);
    } else if (p.arch == Arch::RISCV64) {
        q.ntt = p.rvv ? NttBackend::RVV : NttBackend::Scalar;
    } else if (p.arch == Arch::LoongArch64) {
        q.ntt = p.lsx ? NttBackend::LSX : NttBackend::Scalar;
    }

    // 5) 线程：以物理核为基准，混合核优先大核；HT 不直接翻倍计算线程
    int phys = p.coresPhysical > 0 ? p.coresPhysical : std::max(1, p.coresLogical / 2);
    int logical = std::max(1, p.coresLogical);
    int workers = clampInt(std::min(phys, logical), 1, 128);
    if (p.pCores > 0) {
        q.preferBigCores = true;
        // 计算线程优先 P 核；E 核只保留少量辅助线程名额（若物理核远多于 P 核）
        int heavy = p.pCores + p.eCores / 4;
        workers = clampInt(heavy, std::max(1, p.pCores), phys);
    }
    q.workerThreads = workers;
    // 自旋 worker：小机器/非 Windows/Linux 容器保守为 0；Windows 且 >=8 核才允许 2 个
    q.spinWorkers = (p.os == OS::Windows && workers >= 8) ? std::min(2, workers / 2) : 0;
    // 并行门槛：核多降低门槛，但保底 256 limbs；小机器不盲目并行
    q.parallelThresholdLimbs = clampInt((16384 * 4) / workers, 256, 65535);
    // NTT 门槛：低核机器抬高，减少并行调度/内存压力
    q.nttThresholdLimbs = clampInt(1024 * 8 / std::max(1, workers), 256, 4096);
    // 缓存分块：取 L2 一半、上限 256KB；有 3D V-Cache 时可放大 NTT 阈值/块
    q.cacheBlockKB = clampInt(p.l2KB / 2, 32, 256);
    if (p.l3Asymmetric && p.l3LargePerCcdKB > 0) q.cacheBlockKB = std::min(q.cacheBlockKB, 256);
    // 6) 机器/OS 策略
    q.numaBind = (p.numaNodes > 1 || p.ccdCount > 1) && (workers >= 8);
    q.useHugePages = p.osHugePages && (p.memChannels >= 2);
    q.useTebFastPath = (p.os == OS::Windows && p.arch == Arch::X86_64 && p.compiler == Compiler::GCC);
    // 7) GPU：只选有对应后端且非核显；无 NVIDIA 不选 CUDA
    if (p.gpu == Gpu::Nvidia) q.gpu = GpuBackend::CUDA;
    else if (p.gpu == Gpu::Amd && (p.os == OS::Linux)) q.gpu = GpuBackend::HIP;
    else if (p.gpu == Gpu::Intel) q.gpu = GpuBackend::SYCL;
    else if (p.gpu == Gpu::Apple && p.os == OS::MacOS) q.gpu = GpuBackend::Metal;
    else q.gpu = GpuBackend::None;

    if (p.pCores > 0) q.reason = "hybrid: P-core first, E-core assist";
    else if (p.numaNodes > 1 || p.ccdCount > 1) q.reason = "multi-CCD/NUMA aware";
    else if (workers <= 4) q.reason = "low-core: cache/table tuning, avoid oversubscribe";
    else q.reason = "generic capability-driven";
    return q;
}

} // namespace gjpolicy
#endif