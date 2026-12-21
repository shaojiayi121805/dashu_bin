#include "gj_policy.h"
#include <iostream>
#include <map>
#include <cstdio>

using namespace gjpolicy;

static const char* bname(BitwiseBackend b) {
    switch(b){case BitwiseBackend::Scalar:return "scalar";case BitwiseBackend::SSE2:return "sse2";case BitwiseBackend::AVX1:return "avx1";case BitwiseBackend::AVX2:return "avx2";case BitwiseBackend::AVX512:return "avx512";case BitwiseBackend::NEON:return "neon";case BitwiseBackend::SVE:return "sve";case BitwiseBackend::RVV:return "rvv";case BitwiseBackend::LSX:return "lsx";case BitwiseBackend::LASX:return "lasx";} return "?";
}
static const char* iname(IntVecBackend b) {
    switch(b){case IntVecBackend::Scalar:return "scalar";case IntVecBackend::SSE2:return "sse2";case IntVecBackend::AVX2:return "avx2";case IntVecBackend::AVX512:return "avx512";case IntVecBackend::NEON:return "neon";case IntVecBackend::SVE:return "sve";case IntVecBackend::RVV:return "rvv";case IntVecBackend::LSX:return "lsx";case IntVecBackend::LASX:return "lasx";} return "?";
}
static const char* mname(Mul1Backend b) {
    switch(b){case Mul1Backend::Scalar:return "scalar";case Mul1Backend::U128:return "u128";case Mul1Backend::MulxAdx:return "mulx+adx";case Mul1Backend::ArmUmulh:return "umulh";} return "?";
}
static const char* lname(LehmerBackend b) {
    switch(b){case LehmerBackend::Scalar:return "scalar";case LehmerBackend::FusedAsm:return "fused_asm";case LehmerBackend::Intrinsic:return "intrinsic";} return "?";
}
static const char* nname(NttBackend b) {
    switch(b){case NttBackend::Scalar:return "scalar";case NttBackend::AVX2:return "avx2";case NttBackend::AVX512:return "avx512";case NttBackend::NEON:return "neon";case NttBackend::SVE:return "sve";case NttBackend::RVV:return "rvv";case NttBackend::LSX:return "lsx";} return "?";
}
static const char* gname(GpuBackend b) {
    switch(b){case GpuBackend::None:return "none";case GpuBackend::CUDA:return "cuda";case GpuBackend::HIP:return "hip";case GpuBackend::SYCL:return "sycl";case GpuBackend::Metal:return "metal";} return "?";
}

static bool invariants(const MachineProfile &p, const DispatchPolicy &q, std::string &err) {
    auto fail=[&](const char *m){ err = m; return false; };
    auto checkX86=[&](bool used, const char *who)->bool {
        if (!used) return true;
        if (p.arch != Arch::X86_64) { err = std::string(who)+" used on non-x86"; return false; }
        return true;
    };
    if (q.bitwise == BitwiseBackend::AVX512 && !(checkX86(true,"bitwise") && p.avx512f)) return fail("bitwise avx512 unsupported");
    if (q.bitwise == BitwiseBackend::AVX2 && !(checkX86(true,"bitwise") && p.avx2)) return fail("bitwise avx2 unsupported");
    if (q.bitwise == BitwiseBackend::AVX1 && !(checkX86(true,"bitwise") && p.avx1)) return fail("bitwise avx1 unsupported");
    if (q.bitwise == BitwiseBackend::SSE2 && !(checkX86(true,"bitwise") && p.sse2)) return fail("bitwise sse2 unsupported");
    if (q.addsub == IntVecBackend::AVX512 && !(checkX86(true,"addsub") && p.avx512f)) return fail("addsub avx512 unsupported");
    if (q.addsub == IntVecBackend::AVX2 && !(checkX86(true,"addsub") && p.avx2)) return fail("addsub avx2 unsupported");
    if (q.addsub == IntVecBackend::SSE2 && !(checkX86(true,"addsub") && p.sse2)) return fail("addsub sse2 unsupported");
    if (q.shift == IntVecBackend::AVX512 && !(checkX86(true,"shift") && p.avx512f)) return fail("shift avx512 unsupported");
    if (q.shift == IntVecBackend::AVX2 && !(checkX86(true,"shift") && p.avx2)) return fail("shift avx2 unsupported");
    if ((q.mul1 == Mul1Backend::MulxAdx || q.lehmer == LehmerBackend::FusedAsm || q.lehmer == LehmerBackend::Intrinsic) &&
        !(checkX86(true,"mulx-adx") && p.bmi2 && p.adx)) return fail("mulx/adx unsupported");
    if (q.lehmer == LehmerBackend::FusedAsm && p.compiler == Compiler::MSVC) return fail("fused asm on MSVC");
    if (q.ntt == NttBackend::AVX512 && !(checkX86(true,"ntt") && p.avx512f)) return fail("ntt avx512 unsupported");
    if (q.ntt == NttBackend::AVX2 && !(checkX86(true,"ntt") && p.avx2)) return fail("ntt avx2 unsupported");
    if (q.workerThreads < 1 || q.workerThreads > std::max(1, p.coresLogical)) return fail("workerThreads out of range");
    if (q.spinWorkers < 0 || q.spinWorkers > q.workerThreads) return fail("spinWorkers out of range");
    if (q.parallelThresholdLimbs < 256 || q.parallelThresholdLimbs > 65535) return fail("parallel threshold out of range");
    if (q.nttThresholdLimbs < 256 || q.nttThresholdLimbs > 4096) return fail("ntt threshold out of range");
    if (q.gpu != GpuBackend::None && p.gpu == Gpu::None) return fail("gpu backend without gpu");
    if (q.gpu == GpuBackend::CUDA && p.gpu != Gpu::Nvidia) return fail("cuda without nvidia");
    if (q.gpu == GpuBackend::HIP && !(p.gpu == Gpu::Amd && p.os == OS::Linux)) return fail("hip mismatch");
    return true;
}

static void printPolicy(const MachineProfile &p, const DispatchPolicy &q) {
    std::printf("%-14s | %-6s %-6s %-6s | %-7s %-8s %-7s | thr=%2d spin=%d pthr=%d nttthr=%d blk=%dKB numa=%d huge=%d gpu=%s | %s\n",
        p.name.c_str(), bname(q.bitwise), iname(q.addsub), iname(q.shift),
        mname(q.mul1), lname(q.lehmer), nname(q.ntt),
        q.workerThreads, q.spinWorkers, q.parallelThresholdLimbs, q.nttThresholdLimbs, q.cacheBlockKB,
        (int)q.numaBind, (int)q.useHugePages, gname(q.gpu), q.reason.c_str());
}

int main() {
    std::vector<MachineProfile> named;
    {
        MachineProfile p; p.name="14900KF"; p.arch=Arch::X86_64; p.avx2=true; p.bmi2=p.adx=true; p.compiler=Compiler::GCC; p.os=OS::Windows;
        p.coresPhysical=24; p.coresLogical=32; p.pCores=8; p.eCores=16; p.ccdCount=1; p.l2KB=2048; p.l3KB=36864; p.memChannels=2; p.osAffinity=true; p.osHugePages=true; p.gpu=Gpu::None;
        named.push_back(p);
    }
    {
        MachineProfile p; p.name="11900KF"; p.arch=Arch::X86_64; p.avx2=true; p.avx512f=p.avx512bw=p.avx512ifma=true; p.bmi2=p.adx=true; p.compiler=Compiler::GCC; p.os=OS::Windows;
        p.coresPhysical=8; p.coresLogical=16; p.l2KB=512; p.l3KB=16384; p.memChannels=2; p.gpu=Gpu::None;
        named.push_back(p);
    }
    {
        MachineProfile p; p.name="EPYC/TR"; p.arch=Arch::X86_64; p.avx2=true; p.avx512f=p.avx512bw=true; p.bmi2=p.adx=true; p.compiler=Compiler::GCC; p.os=OS::Linux;
        p.coresPhysical=96; p.coresLogical=192; p.ccdCount=12; p.numaNodes=12; p.l2KB=1024; p.l3KB=393216; p.memChannels=12; p.osAffinity=true; p.osHugePages=true; p.gpu=Gpu::None;
        named.push_back(p);
    }
    {
        MachineProfile p; p.name="9950X3D"; p.arch=Arch::X86_64; p.avx2=true; p.avx512f=p.avx512bw=p.avx512ifma=true; p.bmi2=p.adx=true; p.compiler=Compiler::GCC; p.os=OS::Windows;
        p.coresPhysical=16; p.coresLogical=32; p.ccdCount=2; p.numaNodes=2; p.l2KB=1024; p.l3KB=131072; p.l3Asymmetric=true; p.l3LargePerCcdKB=98304; p.memChannels=2; p.osHugePages=true; p.gpu=Gpu::Amd;
        named.push_back(p);
    }
    {
        MachineProfile p; p.name="Linux"; p.arch=Arch::X86_64; p.avx2=true; p.avx512f=true; p.bmi2=p.adx=true; p.compiler=Compiler::GCC; p.os=OS::Linux;
        p.coresPhysical=16; p.coresLogical=32; p.ccdCount=2; p.numaNodes=1; p.l2KB=1024; p.l3KB=65536; p.memChannels=2; p.osAffinity=true; p.osHugePages=true; p.gpu=Gpu::None;
        named.push_back(p);
    }
    {
        MachineProfile p; p.name="10100F"; p.arch=Arch::X86_64; p.avx2=true; p.bmi2=p.adx=true; p.compiler=Compiler::GCC; p.os=OS::Windows;
        p.coresPhysical=4; p.coresLogical=8; p.l2KB=256; p.l3KB=6144; p.memChannels=2; p.gpu=Gpu::None;
        named.push_back(p);
    }
    {
        MachineProfile p; p.name="无NVIDIA"; p.arch=Arch::X86_64; p.avx2=true; p.avx512f=true; p.bmi2=p.adx=true; p.compiler=Compiler::GCC; p.os=OS::Linux;
        p.coresPhysical=16; p.coresLogical=32; p.ccdCount=2; p.numaNodes=2; p.l2KB=1024; p.l3KB=131072; p.memChannels=4; p.osHugePages=true; p.gpu=Gpu::None;
        named.push_back(p);
    }
    for (size_t i=0;i<named.size();i++) {
        DispatchPolicy q = derivePolicy(named[i]);
        std::string err;
        if (!invariants(named[i], q, err)) { std::cout << "FAIL named " << err << "\n"; return 1; }
        printPolicy(named[i], q);
    }

    // 30,000 个合成能力向量：同一套推导规则必须始终满足不选不支持后端的约束
    int total = 0, bad = 0;
    std::map<std::string,int> dist;
    for (int idx = 0; idx < 30000; idx++) {
        MachineProfile p;
        p.name = "syn" + std::to_string(idx);
        p.arch = (Arch)(idx % 5);
        p.ptrBits = (idx % 7 == 0) ? 32 : 64;
        p.bigEndian = (idx % 11 == 0);
        p.hasU128 = (idx % 5 != 0);
        int isa = (idx / 5) % 8;
        if (p.arch == Arch::X86_64) {
            p.sse2 = isa >= 1; p.avx1 = isa >= 2; p.avx2 = isa >= 3;
            p.avx512f = isa >= 4; p.avx512bw = isa >= 5; p.avx512ifma = isa >= 6;
            p.bmi2 = (isa >= 2) && ((idx / 13) % 3 != 0);
            p.adx  = p.bmi2 && ((idx / 17) % 4 != 0);
        } else if (p.arch == Arch::ARM64) {
            p.neon = isa >= 1; p.sve = isa >= 3;
        } else if (p.arch == Arch::RISCV64) {
            p.rvv = isa >= 2;
        } else if (p.arch == Arch::LoongArch64) {
            p.lsx = isa >= 1; p.lasx = isa >= 3;
        }
        p.compiler = (Compiler)((idx / 7) % 4);
        p.os = (OS)((idx / 3) % 4);
        static const int cps[] = {1,2,4,6,8,12,16,24,32,64,96,128};
        p.coresPhysical = cps[(idx / 19) % 12];
        p.coresLogical = p.coresPhysical * ((idx % 3 == 0) ? 2 : 1);
        if (idx % 5 == 0 && p.coresPhysical >= 8) {
            p.pCores = p.coresPhysical / 3; p.eCores = p.coresPhysical - p.pCores;
        }
        p.ccdCount = 1 + (idx / 23) % 8;
        p.numaNodes = 1 + (idx / 29) % 4;
        static const int l2s[] = {128,256,512,1024,2048};
        static const int l3s[] = {1024,6144,16384,36864,131072};
        p.l2KB = l2s[(idx / 31) % 5];
        p.l3KB = l3s[(idx / 37) % 5];
        p.l3Asymmetric = (idx % 17 == 0);
        if (p.l3Asymmetric) p.l3LargePerCcdKB = p.l3KB;
        p.memChannels = 1 + (idx / 41) % 12;
        p.osAffinity = (idx % 13 != 0);
        p.osHugePages = (idx % 7 == 0);
        p.gpu = (Gpu)(idx % 5);
        DispatchPolicy q = derivePolicy(p);
        std::string err;
        if (!invariants(p, q, err)) {
            if (bad < 5) std::cout << "FAIL idx=" << idx << " " << err << "\n";
            bad++;
        }
        total++;
        dist[std::string(bname(q.bitwise)) + "/" + nname(q.ntt) + "/w" + std::to_string(q.workerThreads)]++;
    }
    std::cout << "synthetic profiles checked=" << total << " bad=" << bad << "\n";
    std::cout << (bad == 0 && total == 30000 ? "GJ_POLICY_ALL_OK" : "GJ_POLICY_FAILED") << "\n";
    return bad == 0 ? 0 : 1;
}