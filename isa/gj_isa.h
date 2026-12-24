// GJ-ISA v0.1/v0.2 - 面向 dashu_v6 大整数库的 64 位定长指令集原型（v0.2 追加 m 域生产绑定）
// 提供：固定编码、文本汇编器、参考虚拟机（标量 / 2^64 limb / BigInt 三域寄存器）
// 说明：这是软件 ISA 原型；并行/NTT/Lehmer 专用扩展槽位在规格文档中预留，本文件不伪装已实现。
#ifndef GJ_ISA_H
#define GJ_ISA_H

#include "../dashu_bin.h"
#include "../jit/gj_jit.h"
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace gjisa {

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef unsigned __int128 u128;

// 64-bit instruction word layout:
// [7:0] opcode, [15:8] x0, [23:16] x1, [31:24] x2,
// [39:32] x3, [47:40] x4, [63:48] imm16
enum Op : u8 {
    OP_NOP = 0x00, OP_HALT = 0x01, OP_MOV = 0x02, OP_LDI = 0x03,
    OP_JMP = 0x04, OP_JZ = 0x05, OP_JNZ = 0x06, OP_JC = 0x07, OP_JNC = 0x08,
    OP_JOK = 0x09, OP_JNO = 0x0A, OP_CMP = 0x0B, OP_OUTS = 0x0C, OP_OUTB = 0x0D,

    OP_ADD = 0x10, OP_SUB = 0x11, OP_MUL = 0x12, OP_MULHI = 0x13,
    OP_MULADD = 0x14, OP_UDIVMOD = 0x15, OP_SHL = 0x16, OP_SHR = 0x17,
    OP_BITLEN = 0x18, OP_CTZ = 0x19,

    OP_MZERO = 0x20, OP_MSET = 0x21, OP_MCOPY = 0x22, OP_MADD = 0x23,
    OP_MSUB = 0x24, OP_MMUL1 = 0x25, OP_MADDMUL1 = 0x26, OP_MSUBMUL1 = 0x27,
    OP_MSHL = 0x28, OP_MSHR = 0x29, OP_MBITLEN = 0x2A, OP_MGETBIT = 0x2B,
    OP_MCMP = 0x2C, OP_MLOW = 0x2D,

    OP_BLD = 0x30, OP_BMOV = 0x31, OP_BADD = 0x32, OP_BSUB = 0x33,
    OP_BMUL = 0x34, OP_BDIV = 0x35, OP_BMOD = 0x36, OP_BDIVMOD = 0x37,
    OP_BGCD = 0x38, OP_BEGCD = 0x39, OP_BMODINV = 0x3A, OP_BPOWMOD = 0x3B,
    OP_BISPRIME = 0x3C, OP_BNEXTPRIME = 0x3D,
    // v0.2 m-domain production bindings (encoding compatible with v0.1)
    OP_MLEH2 = 0x43, OP_MLEH2ADD = 0x44, OP_BLOWADDMUL = 0x45,
    // v0.2 performance ISA: fused multiply-add / Lehmer primitives / NTT butterfly
    // P1: 64-bit limb FMA (4 operands) and full 128-bit limb FMA (5 operands)
    OP_MFMA = 0x46, OP_MFMA2 = 0x47,
    // P2: Lehmer visible primitives (estimate / matrix step / inverse back-step)
    OP_LEHMER_EST = 0x48, OP_LEHMER_STEP = 0x49, OP_LEHMER_BACK = 0x4A,
    // P3: NTT butterfly (twiddle supplied by caller in mW; modulus in s15)
    OP_NTT_BUTTERFLY = 0x4B,
    // v0.2 template-JIT kernel instructions (interpreter fallback when JIT off/unsupported)
    OP_JSCHOOL = 0x50, OP_JADDC = 0x51, OP_JNTT = 0x52, OP_JSUBC = 0x53,
    // v0.3 IR lowering supplement (compatible extension; b-domain compare/shift/negate/ternary add)
    OP_BCMP = 0x54, OP_BSHL = 0x55, OP_BSHR = 0x56, OP_BNEG = 0x57, OP_BADD3 = 0x58, OP_BMONT = 0x59,
    // v0.4 IR limb/mem lowering support: heap memory, scalar<->limb bridge, scalar bitwise ops
    OP_MEMALLOC = 0x5A, OP_MEMLOAD = 0x5B, OP_MEMSTORE = 0x5C,
    OP_BLOW = 0x5D, OP_BFROM = 0x5E,
    OP_AND = 0x5F, OP_OR = 0x60, OP_XOR = 0x61
};

struct Instr {
    u8 op = OP_NOP;
    u8 x0 = 0, x1 = 0, x2 = 0, x3 = 0, x4 = 0;
    u16 imm = 0;
};

inline u64 encode(const Instr &in) {
    return (u64)in.op | ((u64)in.x0 << 8) | ((u64)in.x1 << 16) |
           ((u64)in.x2 << 24) | ((u64)in.x3 << 32) |
           ((u64)in.x4 << 40) | ((u64)in.imm << 48);
}
inline Instr decode(u64 w) {
    Instr in;
    in.op = (u8)(w & 0xff);
    in.x0 = (u8)((w >> 8) & 0xff);
    in.x1 = (u8)((w >> 16) & 0xff);
    in.x2 = (u8)((w >> 24) & 0xff);
    in.x3 = (u8)((w >> 32) & 0xff);
    in.x4 = (u8)((w >> 40) & 0xff);
    in.imm = (u16)((w >> 48) & 0xffff);
    return in;
}

struct Module {
    std::vector<Instr> code;
    std::vector<u64> consts;
    std::vector<std::string> strs;
};

// ARCH-05: bytecode verifier. Returns empty string if valid, otherwise a diagnostic.
inline bool isKnownOpcode(u8 op) {
    switch (op) {
        case OP_NOP: case OP_HALT: case OP_MOV: case OP_LDI: case OP_JMP: case OP_JZ:
        case OP_JNZ: case OP_JC: case OP_JNC: case OP_JOK: case OP_JNO: case OP_CMP:
        case OP_OUTS: case OP_OUTB:
        case OP_ADD: case OP_SUB: case OP_MUL: case OP_MULHI: case OP_MULADD:
        case OP_UDIVMOD: case OP_SHL: case OP_SHR: case OP_BITLEN: case OP_CTZ:
        case OP_MZERO: case OP_MSET: case OP_MCOPY: case OP_MADD: case OP_MSUB:
        case OP_MMUL1: case OP_MADDMUL1: case OP_MSUBMUL1: case OP_MSHL: case OP_MSHR:
        case OP_MBITLEN: case OP_MGETBIT: case OP_MCMP: case OP_MLOW:
        case OP_BLD: case OP_BMOV: case OP_BADD: case OP_BSUB: case OP_BMUL:
        case OP_BDIV: case OP_BMOD: case OP_BDIVMOD: case OP_BGCD: case OP_BEGCD:
        case OP_BMODINV: case OP_BPOWMOD: case OP_BISPRIME: case OP_BNEXTPRIME:
        case OP_MLEH2: case OP_MLEH2ADD: case OP_BLOWADDMUL:
        case OP_MFMA: case OP_MFMA2: case OP_LEHMER_EST: case OP_LEHMER_STEP:
        case OP_LEHMER_BACK: case OP_NTT_BUTTERFLY:
        case OP_JSCHOOL: case OP_JADDC: case OP_JNTT: case OP_JSUBC:
        case OP_BCMP: case OP_BSHL: case OP_BSHR: case OP_BNEG: case OP_BADD3: case OP_BMONT:
        case OP_MEMALLOC: case OP_MEMLOAD: case OP_MEMSTORE: case OP_BLOW: case OP_BFROM:
        case OP_AND: case OP_OR: case OP_XOR:
            return true;
        default: return false;
    }
}
inline std::string verifyModule(const Module &mod) {
    if (mod.code.size() > 65536) return "GJ-ISA verify: code size exceeds 65536";
    if (mod.consts.size() > 65536) return "GJ-ISA verify: const pool exceeds 65536";
    if (mod.strs.size() > 65536) return "GJ-ISA verify: string pool exceeds 65536";
    for (size_t i = 0; i < mod.code.size(); i++) {
        const Instr &in = mod.code[i];
        if (!isKnownOpcode(in.op))
            return "GJ-ISA verify: illegal opcode at pc " + std::to_string(i);
        if (in.x0 > 15 || in.x1 > 15 || in.x2 > 15 || in.x3 > 15 || in.x4 > 15)
            return "GJ-ISA verify: register out of range at pc " + std::to_string(i);
        switch (in.op) {
            case OP_JMP: case OP_JZ: case OP_JNZ: case OP_JC: case OP_JNC: case OP_JOK: case OP_JNO:
                if (in.imm >= mod.code.size())
                    return "GJ-ISA verify: jump target out of range at pc " + std::to_string(i);
                break;
            case OP_LDI:
                if (in.imm >= mod.consts.size())
                    return "GJ-ISA verify: const index out of range at pc " + std::to_string(i);
                break;
            case OP_BLD:
                if (in.imm >= mod.strs.size())
                    return "GJ-ISA verify: string index out of range at pc " + std::to_string(i);
                break;
            default: break;
        }
    }
    return "";
}

namespace detail {
inline void trim(std::vector<u64> &v) { while (!v.empty() && v.back() == 0) v.pop_back(); }

// v0.2 performance ISA helpers: m-vector <-> BigInt bridges (used by NTT butterfly).
inline gjbin::BigInt bigFromU64(u64 v) {
    gjbin::BigInt x(0);
    if (v) x.addSmallInPlace(v);
    return x;
}
inline gjbin::BigInt vecToBig(const std::vector<u64> &v) {
    gjbin::BigInt x(0);
    for (size_t i = v.size(); i-- > 0;) {
        x.shlBitsInPlace(64);
        if (v[i]) x.addSmallInPlace(v[i]);
    }
    x.norm();
    return x;
}
inline std::vector<u64> bigToVec(const gjbin::BigInt &x) {
    std::vector<u64> v;
    if (!x.isNeg()) {
        v.assign(x.d.begin(), x.d.end());
        trim(v);
    }
    return v;
}

inline std::vector<u64> addVec(const std::vector<u64> &a, const std::vector<u64> &b, bool &carry) {
    size_t n = a.size() > b.size() ? a.size() : b.size();
    std::vector<u64> r(n + 1, 0);
    u128 c = 0;
    for (size_t i = 0; i < n; i++) {
        u128 z = c + (i < a.size() ? a[i] : 0) + (i < b.size() ? b[i] : 0);
        r[i] = (u64)z; c = z >> 64;
    }
    r[n] = (u64)c;
    carry = (c != 0);
    trim(r);
    return r;
}

inline std::vector<u64> subVec(const std::vector<u64> &a, const std::vector<u64> &b, bool &borrow) {
    size_t n = a.size() > b.size() ? a.size() : b.size();
    std::vector<u64> r(n, 0);
    u64 br = 0;
    for (size_t i = 0; i < n; i++) {
        u64 av = i < a.size() ? a[i] : 0, bv = i < b.size() ? b[i] : 0;
        u128 sub = (u128)bv + br;
        r[i] = (u64)((u128)av - sub);
        br = ((u128)av < sub) ? 1 : 0;
    }
    borrow = (br != 0);
    trim(r);
    return r;
}

inline std::vector<u64> mul1Vec(const std::vector<u64> &a, u64 k) {
    std::vector<u64> r;
    if (a.empty() || k == 0) return r;
    r.assign(a.size() + 1, 0);
    u128 c = 0;
    for (size_t i = 0; i < a.size(); i++) {
        u128 z = (u128)a[i] * k + c;
        r[i] = (u64)z; c = z >> 64;
    }
    r[a.size()] = (u64)c;
    trim(r);
    return r;
}

inline size_t bitlenVec(const std::vector<u64> &a) {
    if (a.empty()) return 0;
    return (a.size() - 1) * 64 + (size_t)(64 - __builtin_clzll(a.back()));
}

// ---- v0.2: reference oracle for Lehmer2 matrix updates ----
// signed coefficients are passed as u64 two's-complement (matching production ABI).
inline long long s64(u64 v) { return (long long)v; }
inline int lehmer2Ref(std::vector<u64> &ox, std::vector<u64> &oy,
                      const std::vector<u64> &x, const std::vector<u64> &y,
                      size_t n, u64 a00, u64 a01, u64 a10, u64 a11, bool addMode) {
    ox.assign(n + 1, 0); oy.assign(n + 1, 0);
    if (addMode) {
        u64 cx = 0, cy = 0;
        for (size_t i = 0; i < n; i++) {
            u128 tx = (u128)a00 * x[i] + (u128)a01 * y[i] + cx;
            ox[i] = (u64)tx; cx = (u64)(tx >> 64);
            u128 ty = (u128)a11 * y[i] + (u128)a10 * x[i] + cy;
            oy[i] = (u64)ty; cy = (u64)(ty >> 64);
        }
        ox[n] = cx; oy[n] = cy;
        trim(ox); trim(oy); return 1;
    }
    gjbin::i64 cx = 0, cy = 0;
    for (size_t i = 0; i < n; i++) {
        u128 dx = (u128)a00 * x[i] - (u128)a01 * y[i] + (u128)(__int128)cx;
        ox[i] = (u64)dx; cx = (gjbin::i64)(u64)(dx >> 64);
        u128 dy = (u128)a11 * y[i] - (u128)a10 * x[i] + (u128)(__int128)cy;
        oy[i] = (u64)dy; cy = (gjbin::i64)(u64)(dy >> 64);
    }
    ox[n] = (u64)cx; oy[n] = (u64)cy;
    int okv = (cx >= 0 && cy >= 0) ? 1 : 0;
    trim(ox); trim(oy);
    return okv;
}

// ---- v0.2: production-bound helpers ----
inline std::vector<u64> addProd(const std::vector<u64> &a, const std::vector<u64> &b, bool &carry) {
    size_t n = a.size() > b.size() ? a.size() : b.size();
    carry = false;
    if (!n) return std::vector<u64>();
    std::vector<u64> aa(n, 0), bb(n, 0), rr(n + 1, 0);
    for (size_t i = 0; i < a.size(); i++) aa[i] = a[i];
    for (size_t i = 0; i < b.size(); i++) bb[i] = b[i];
    u64 c = gjbin::gjbin_add_n(rr.data(), aa.data(), bb.data(), n);
    rr[n] = c; carry = (c != 0);
    trim(rr); return rr;
}
inline std::vector<u64> subProd(const std::vector<u64> &a, const std::vector<u64> &b, bool &borrow) {
    size_t n = a.size() > b.size() ? a.size() : b.size();
    borrow = false;
    if (!n) return std::vector<u64>();
    std::vector<u64> aa(n, 0), bb(n, 0), rr(n, 0);
    for (size_t i = 0; i < a.size(); i++) aa[i] = a[i];
    for (size_t i = 0; i < b.size(); i++) bb[i] = b[i];
    u64 br = gjbin::gjbin_sub_n(rr.data(), aa.data(), bb.data(), n);
    borrow = (br != 0);
    trim(rr); return rr;
}
inline std::vector<u64> mul1Prod(const std::vector<u64> &a, u64 k) {
    if (a.empty() || k == 0) return std::vector<u64>();
    std::vector<u64> rr(a.size() + 1, 0);
    u64 c = gjbin::gjbin_mul_1(rr.data(), a.data(), a.size(), k);
    rr[a.size()] = c;
    trim(rr); return rr;
}
inline std::vector<u64> addmul1Prod(const std::vector<u64> &a, const std::vector<u64> &b, u64 k) {
    if (b.empty() || k == 0) return a;
    size_t L = a.size() > (b.size() + 1) ? a.size() : (b.size() + 1);
    std::vector<u64> rr(L + 2, 0);
    for (size_t i = 0; i < a.size(); i++) rr[i] = a[i];
    u64 c = gjbin::gjbin_addmul1u(rr.data(), b.data(), b.size(), k);
    size_t pos = b.size(); u128 z = (u128)rr[pos] + c; rr[pos] = (u64)z;
    u64 cy = (u64)(z >> 64); pos++;
    while (cy) {
        if (pos >= rr.size()) rr.push_back(0);
        u128 zz = (u128)rr[pos] + cy; rr[pos] = (u64)zz; cy = (u64)(zz >> 64); pos++;
    }
    trim(rr); return rr;
}
inline std::vector<u64> submul1Prod(const std::vector<u64> &a, const std::vector<u64> &b, u64 k, bool &borrow) {
    if (b.empty() || k == 0) { borrow = false; return a; }
    size_t n = a.size() > (b.size() + 1) ? a.size() : (b.size() + 1);
    std::vector<u64> rr(n + 1, 0);
    for (size_t i = 0; i < a.size(); i++) rr[i] = a[i];
    u64 br = gjbin::gjbin_submul_ret(rr.data(), b.data(), b.size(), k);
    u64 v = rr[b.size()]; rr[b.size()] = v - br; bool bw = (v < br);
    size_t pos = b.size() + 1;
    while (bw && pos < n) {
        u64 vv = rr[pos]; rr[pos] = vv - 1; bw = (vv == 0); pos++;
    }
    borrow = bw;
    rr.resize(n);
    trim(rr);
    return rr;
}

// ---- v0.2 template-JIT reference kernels (interpreter / oracle paths) ----
inline std::vector<u64> mulSchoolRef(const std::vector<u64> &a, const std::vector<u64> &b) {
    std::vector<u64> r;
    if (a.empty() || b.empty()) return r;
    r.assign(a.size() + b.size(), 0);
    gjbin::gjbin_mul_basecase(r.data(), a.data(), a.size(), b.data(), b.size());
    trim(r);
    return r;
}

inline void addcRef(const std::vector<u64> &a, const std::vector<u64> &b, bool cin,
                    std::vector<u64> &r, bool &cout) {
    size_t n = a.size() > b.size() ? a.size() : b.size();
    if (n == 0) {
        r.clear();
        if (cin) r.push_back(1);
        cout = false;
        return;
    }
    r.assign(n + 1, 0);
    u128 c = cin ? 1 : 0;
    for (size_t i = 0; i < n; i++) {
        u128 z = c + (i < a.size() ? a[i] : 0) + (i < b.size() ? b[i] : 0);
        r[i] = (u64)z;
        c = z >> 64;
    }
    cout = (c != 0);
    r[n] = (u64)c;
    trim(r);
}

inline void subcRef(const std::vector<u64> &a, const std::vector<u64> &b, bool bin,
                    std::vector<u64> &r, bool &bout) {
    size_t n = a.size() > b.size() ? a.size() : b.size();
    if (n == 0) {
        r.clear();
        bout = bin;
        return;
    }
    r.assign(n, 0);
    u128 borrow = bin ? 1 : 0;
    for (size_t i = 0; i < n; i++) {
        u128 ai = i < a.size() ? a[i] : 0;
        u128 bi = i < b.size() ? b[i] : 0;
        if (ai >= bi + borrow) {
            r[i] = (u64)(ai - bi - borrow);
            borrow = 0;
        } else {
            r[i] = (u64)(((u128)1 << 64) + ai - bi - borrow);
            borrow = 1;
        }
    }
    bout = (borrow != 0);
    trim(r);
}

// Returns true and the scalar value iff the limb vector represents a single 64-bit limb (< 2^64).
inline bool singleLimbValue(const std::vector<u64> &v, u64 &out) {
    if (v.empty()) { out = 0; return true; }
    if (v.size() == 1) { out = v[0]; return true; }
    return false;
}

// Reference butterfly, identical to OP_NTT_BUTTERFLY (BigInt path; arbitrary non-negative operands).
inline void nttButterflyRef(const std::vector<u64> &X, const std::vector<u64> &Y,
                            const std::vector<u64> &W, u64 p,
                            std::vector<u64> &ox, std::vector<u64> &oy,
                            bool &okv, bool &cfv, bool &zfv) {
    if (p < 2) { okv = false; cfv = true; zfv = true; return; }
    gjbin::BigInt U = vecToBig(X), V = vecToBig(Y), Wb = vecToBig(W), P = bigFromU64(p);
    gjbin::BigInt T = gjbin::mod(gjbin::mul(Wb, V), P);
    gjbin::BigInt NU = gjbin::mod(gjbin::add(U, T), P);
    gjbin::BigInt NV = gjbin::mod(gjbin::sub(gjbin::add(U, P), T), P);
    if (gjbin::cmp(NU, P) >= 0 || gjbin::cmp(NV, P) >= 0) { okv = false; cfv = true; zfv = true; return; }
    ox = bigToVec(NU); oy = bigToVec(NV);
    okv = true; cfv = false; zfv = (NU.isZero() && NV.isZero());
}
// Montgomery multiply in bigint domain: out = a*b*R^{-1} mod m, R = 2^(64*n), m odd > 1.
inline bool montMulBig(const gjbin::BigInt &a, const gjbin::BigInt &b, const gjbin::BigInt &m, gjbin::BigInt &out) {
    if (m.isZero() || m.isEven()) return false;
    std::vector<u64> mv = bigToVec(m);
    if (mv.empty() || (mv[0] & 1ULL) == 0) return false;
    int n = (int)mv.size();
    gjbin::BigInt A = gjbin::mod(gjbin::Abs(a), m);
    gjbin::BigInt B = gjbin::mod(gjbin::Abs(b), m);
    u64 m0 = mv[0], inv = 1;
    for (int i = 0; i < 6; i++) inv *= 2 - m0 * inv;
    u64 m0inv = 0ULL - inv;
    gjbin::BigInt T = gjbin::mul(A, B);
    for (int i = 0; i < n; i++) {
        std::vector<u64> tv = bigToVec(T);
        u64 u = (tv.empty() ? 0ULL : tv[0]) * m0inv;
        T = gjbin::add(T, gjbin::mul(gjbin::BigInt(u), m));
        T.shrBitsInPlace(64);
    }
    if (!T.isNeg() && gjbin::cmp(T, m) >= 0) T = gjbin::sub(T, m);
    out = T;
    return true;
}

} // namespace detail

// 文本汇编器：每条指令一行，分号后注释；label: 可单独成行或位于指令前。
inline Module assemble(const std::string &src) {
    std::vector<std::string> lines;
    std::stringstream ss(src);
    std::string raw;
    while (std::getline(ss, raw)) {
        size_t semi = raw.find(';');
        if (semi != std::string::npos) raw = raw.substr(0, semi);
        size_t a = 0; while (a < raw.size() && isspace((unsigned char)raw[a])) a++;
        size_t b = raw.size(); while (b > a && isspace((unsigned char)raw[b - 1])) b--;
        raw = raw.substr(a, b - a);
        if (!raw.empty()) lines.push_back(raw);
    }

    std::unordered_map<std::string, u16> labels;
    std::vector<std::string> body;
    size_t pc0 = 0;
    for (size_t li = 0; li < lines.size(); li++) {
        std::string s = lines[li];
        std::vector<std::string> ls;
        while (true) {
            size_t colon = s.find(':');
            if (colon == std::string::npos) break;
            std::string lab = s.substr(0, colon);
            size_t a = 0; while (a < lab.size() && isspace((unsigned char)lab[a])) a++;
            size_t b = lab.size(); while (b > a && isspace((unsigned char)lab[b - 1])) b--;
            lab = lab.substr(a, b - a);
            bool valid = !lab.empty();
            for (size_t q = 0; q < lab.size(); q++)
                if (!(isalnum((unsigned char)lab[q]) || lab[q] == '_')) valid = false;
            if (!valid) break;
            ls.push_back(lab);
            s = s.substr(colon + 1);
        }
        size_t a = 0; while (a < s.size() && isspace((unsigned char)s[a])) a++;
        s = s.substr(a);
        if (s.empty()) {
            if (ls.empty()) continue;
            for (size_t j = 0; j < ls.size(); j++) labels[ls[j]] = (u16)pc0;
            continue;
        }
        for (size_t j = 0; j < ls.size(); j++) labels[ls[j]] = (u16)pc0;
        body.push_back(s);
        pc0++;
    }

    Module mod;
    std::unordered_map<u64, int> constMap;
    std::unordered_map<std::string, int> strMap;
    auto addConst = [&](u64 v) -> u16 {
        auto it = constMap.find(v);
        if (it != constMap.end()) return (u16)it->second;
        if (mod.consts.size() >= 65536) throw std::runtime_error("GJ-ISA: const pool overflow");
        int idx = (int)mod.consts.size(); mod.consts.push_back(v); constMap[v] = idx;
        return (u16)idx;
    };
    auto addStr = [&](const std::string &s) -> u16 {
        auto it = strMap.find(s);
        if (it != strMap.end()) return (u16)it->second;
        if (mod.strs.size() >= 65536) throw std::runtime_error("GJ-ISA: string pool overflow");
        int idx = (int)mod.strs.size(); mod.strs.push_back(s); strMap[s] = idx;
        return (u16)idx;
    };

    for (size_t li = 0; li < body.size(); li++) {
        const std::string &line = body[li];
        std::vector<std::string> toks;
        for (size_t i = 0; i < line.size();) {
            while (i < line.size() && (isspace((unsigned char)line[i]) || line[i] == ',')) i++;
            if (i >= line.size()) break;
            if (line[i] == '"') {
                size_t j = line.find('"', i + 1);
                if (j == std::string::npos) throw std::runtime_error("GJ-ISA: unterminated string");
                toks.push_back(line.substr(i, j - i + 1));
                i = j + 1;
            } else {
                size_t j = i;
                while (j < line.size() && !isspace((unsigned char)line[j]) && line[j] != ',') j++;
                toks.push_back(line.substr(i, j - i));
                i = j;
            }
        }
        if (toks.empty()) continue;
        std::string mn = toks[0];
        for (size_t k = 0; k < mn.size(); k++) mn[k] = (char)tolower((unsigned char)mn[k]);
        auto need = [&](size_t n) {
            if (toks.size() != n + 1) throw std::runtime_error("GJ-ISA: operand count error at: " + line);
        };
        auto reg = [&](const std::string &t, char kind) -> u8 {
            if (t.size() < 2 || (char)tolower((unsigned char)t[0]) != kind)
                throw std::runtime_error("GJ-ISA: register kind error '" + t + "' at: " + line);
            int n = 0;
            try { size_t pos = 0; n = std::stoi(t.substr(1), &pos, 10); if (pos != t.size()-1) throw 1; }
            catch (...) { throw std::runtime_error("GJ-ISA: bad register '" + t + "' at: " + line); }
            if (n < 0 || n > 15) throw std::runtime_error("GJ-ISA: register out of range at: " + line);
            return (u8)n;
        };
        auto imm = [&](const std::string &t) -> u64 {
            try { return std::stoull(t, nullptr, 0); }
            catch (...) { throw std::runtime_error("GJ-ISA: bad immediate '" + t + "' at: " + line); }
        };
        auto target = [&](const std::string &t) -> u16 {
            auto it = labels.find(t);
            if (it != labels.end()) return it->second;
            u64 v = imm(t);
            if (v > 65535) throw std::runtime_error("GJ-ISA: jump target out of range");
            return (u16)v;
        };
        auto strLit = [&](const std::string &t) -> std::string {
            if (t.size() < 2 || t.front() != '"' || t.back() != '"')
                throw std::runtime_error("GJ-ISA: expected string literal at: " + line);
            return t.substr(1, t.size() - 2);
        };
        Instr in;
        if (mn == "nop") { need(0); in.op = OP_NOP; }
        else if (mn == "halt") { need(0); in.op = OP_HALT; }
        else if (mn == "mov") { need(2); in.op = OP_MOV; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); }
        else if (mn == "ldi") { need(2); in.op = OP_LDI; in.x0 = reg(toks[1], 's'); in.imm = addConst(imm(toks[2])); }
        else if (mn == "jmp") { need(1); in.op = OP_JMP; in.imm = target(toks[1]); }
        else if (mn == "jz") { need(1); in.op = OP_JZ; in.imm = target(toks[1]); }
        else if (mn == "jnz") { need(1); in.op = OP_JNZ; in.imm = target(toks[1]); }
        else if (mn == "jc") { need(1); in.op = OP_JC; in.imm = target(toks[1]); }
        else if (mn == "jnc") { need(1); in.op = OP_JNC; in.imm = target(toks[1]); }
        else if (mn == "jok") { need(1); in.op = OP_JOK; in.imm = target(toks[1]); }
        else if (mn == "jno") { need(1); in.op = OP_JNO; in.imm = target(toks[1]); }
        else if (mn == "cmp") { need(2); in.op = OP_CMP; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); }
        else if (mn == "outs") { need(1); in.op = OP_OUTS; in.x0 = reg(toks[1], 's'); }
        else if (mn == "outb") { need(1); in.op = OP_OUTB; in.x0 = reg(toks[1], 'b'); }
        else if (mn == "add") { need(3); in.op = OP_ADD; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "sub") { need(3); in.op = OP_SUB; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "mul") { need(3); in.op = OP_MUL; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "mulhi") { need(3); in.op = OP_MULHI; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "muladd") { need(4); in.op = OP_MULADD; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); in.x3 = reg(toks[4], 's'); }
        else if (mn == "udivmod") { need(4); in.op = OP_UDIVMOD; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); in.x3 = reg(toks[4], 's'); }
        else if (mn == "shl") { need(3); in.op = OP_SHL; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "shr") { need(3); in.op = OP_SHR; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "bitlen") { need(2); in.op = OP_BITLEN; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); }
        else if (mn == "ctz") { need(2); in.op = OP_CTZ; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); }
        else if (mn == "mzero") { need(1); in.op = OP_MZERO; in.x0 = reg(toks[1], 'm'); }
        else if (mn == "mset") { need(2); in.op = OP_MSET; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 's'); }
        else if (mn == "mcopy") { need(2); in.op = OP_MCOPY; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); }
        else if (mn == "madd") {
            if (toks.size() == 4) { // v0.1 3-operand m-vector add (0x23)
                in.op = OP_MADD; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm');
            } else if (toks.size() == 5) { // v0.2 4-operand limb FMA alias (0x46)
                in.op = OP_MFMA; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); in.x3 = reg(toks[4], 's');
            } else throw std::runtime_error("GJ-ISA: operand count error at: " + line);
        }
        else if (mn == "mfma") { need(4); in.op = OP_MFMA; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); in.x3 = reg(toks[4], 's'); }
        else if (mn == "mfma2") { need(5); in.op = OP_MFMA2; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); in.x3 = reg(toks[4], 's'); in.x4 = reg(toks[5], 's'); }
        else if (mn == "msub") { need(3); in.op = OP_MSUB; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); }
        else if (mn == "mmul1") { need(3); in.op = OP_MMUL1; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "maddmul1") { need(4); in.op = OP_MADDMUL1; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); in.x3 = reg(toks[4], 's'); }
        else if (mn == "msubmul1") { need(4); in.op = OP_MSUBMUL1; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); in.x3 = reg(toks[4], 's'); }
        else if (mn == "mshl") { need(3); in.op = OP_MSHL; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "mshr") { need(3); in.op = OP_MSHR; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "mbitlen") { need(2); in.op = OP_MBITLEN; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 'm'); }
        else if (mn == "mgetbit") { need(3); in.op = OP_MGETBIT; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "mcmp") { need(3); in.op = OP_MCMP; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); }
        else if (mn == "mlow") { need(2); in.op = OP_MLOW; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 'm'); }
        else if (mn == "mleh2") { need(4); in.op = OP_MLEH2; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); in.x3 = reg(toks[4], 'm'); }
        else if (mn == "mleh2add") { need(4); in.op = OP_MLEH2ADD; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); in.x3 = reg(toks[4], 'm'); }
        else if (mn == "blowaddmul") { need(4); in.op = OP_BLOWADDMUL; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); in.x3 = reg(toks[4], 's'); }
        else if (mn == "lehmer_est") { need(3); in.op = OP_LEHMER_EST; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); }
        else if (mn == "lehmer_step") { need(4); in.op = OP_LEHMER_STEP; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); in.x3 = reg(toks[4], 'm'); }
        else if (mn == "lehmer_back") { need(4); in.op = OP_LEHMER_BACK; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); in.x3 = reg(toks[4], 'm'); }
        else if (mn == "ntt_butterfly") { need(3); in.op = OP_NTT_BUTTERFLY; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); }
        else if (mn == "jschool") { need(3); in.op = OP_JSCHOOL; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); }
        else if (mn == "jaddc") { need(3); in.op = OP_JADDC; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); }
        else if (mn == "jsubc") { need(3); in.op = OP_JSUBC; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); }
        else if (mn == "jntt") { need(3); in.op = OP_JNTT; in.x0 = reg(toks[1], 'm'); in.x1 = reg(toks[2], 'm'); in.x2 = reg(toks[3], 'm'); }
        else if (mn == "bld") { need(2); in.op = OP_BLD; in.x0 = reg(toks[1], 'b'); in.imm = addStr(strLit(toks[2])); }
        else if (mn == "bmov") { need(2); in.op = OP_BMOV; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); }
        else if (mn == "badd") { need(3); in.op = OP_BADD; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); }
        else if (mn == "bsub") { need(3); in.op = OP_BSUB; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); }
        else if (mn == "bmul") { need(3); in.op = OP_BMUL; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); }
        else if (mn == "bdiv") { need(3); in.op = OP_BDIV; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); }
        else if (mn == "bmod") { need(3); in.op = OP_BMOD; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); }
        else if (mn == "bdivmod") { need(4); in.op = OP_BDIVMOD; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); in.x3 = reg(toks[4], 'b'); }
        else if (mn == "bgcd") { need(3); in.op = OP_BGCD; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); }
        else if (mn == "begcd") { need(5); in.op = OP_BEGCD; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); in.x3 = reg(toks[4], 'b'); in.x4 = reg(toks[5], 'b'); }
        else if (mn == "bmodinv") { need(3); in.op = OP_BMODINV; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); }
        else if (mn == "bpowmod") { need(4); in.op = OP_BPOWMOD; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); in.x3 = reg(toks[4], 'b'); }
        else if (mn == "bisprime") { need(2); in.op = OP_BISPRIME; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 'b'); }
        else if (mn == "bnextprime") { need(2); in.op = OP_BNEXTPRIME; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); }
        else if (mn == "bcmp") { need(3); in.op = OP_BCMP; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); }
        else if (mn == "bshl") { need(3); in.op = OP_BSHL; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "bshr") { need(3); in.op = OP_BSHR; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "bneg") { need(2); in.op = OP_BNEG; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); }
        else if (mn == "badd3") { need(4); in.op = OP_BADD3; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); in.x3 = reg(toks[4], 'b'); }
        else if (mn == "bmont") { need(4); in.op = OP_BMONT; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 'b'); in.x2 = reg(toks[3], 'b'); in.x3 = reg(toks[4], 'b'); }
        else if (mn == "memalloc") { need(2); in.op = OP_MEMALLOC; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); }
        else if (mn == "memload") { need(3); in.op = OP_MEMLOAD; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "memstore") { need(4); in.op = OP_MEMSTORE; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); in.x3 = reg(toks[4], 's'); }
        else if (mn == "blow") { need(2); in.op = OP_BLOW; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 'b'); }
        else if (mn == "bfrom") { need(2); in.op = OP_BFROM; in.x0 = reg(toks[1], 'b'); in.x1 = reg(toks[2], 's'); }
        else if (mn == "and") { need(3); in.op = OP_AND; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "or") { need(3); in.op = OP_OR; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); }
        else if (mn == "xor") { need(3); in.op = OP_XOR; in.x0 = reg(toks[1], 's'); in.x1 = reg(toks[2], 's'); in.x2 = reg(toks[3], 's'); }
        else throw std::runtime_error("GJ-ISA: unknown mnemonic '" + mn + "' at: " + line);
        mod.code.push_back(in);
    }
    return mod;
}

struct VM;
inline void execM(VM &vm, const Instr &in);

struct VM {
    std::vector<u64> s;
    std::vector<gjbin::BigInt> b;
    std::vector<std::vector<u64> > m;
    std::vector<std::vector<u64> > heap; // handles allocated by OP_MEMALLOC
    const Module *mod = nullptr;
    size_t pc = 0;
    bool zf = false, cf = false, ok = true, halted = false;
    size_t steps = 0, maxSteps = 1000000;
    std::vector<std::string> out;

    // v0.2: production binding toggle (false = reference oracle) + execution counters
    bool bindProd = true;
    // v0.2 template JIT engine (copyable: x86-64 kernels shared via shared_ptr)
    gjjit::Engine jit;
    struct Stat { u64 bindMadd, bindMsub, bindMmul1, bindMaddmul1, bindMsubmul1, bindLehmer, refOps, bindFma, bindLehmerPrim, bindNtt, jitHits, jitFallbacks; } stat;
    VM() : s(16, 0), b(16), m(16) { std::memset(&stat, 0, sizeof(stat)); }

    bool loadVerified(const Module &m, std::string &err) {
        err = verifyModule(m);
        if (!err.empty()) return false;
        mod = &m;
        return true;
    }

    void step() {
        if (!mod) throw std::runtime_error("GJ-ISA: module not loaded");
        if (pc >= mod->code.size()) { halted = true; return; }
        Instr in = mod->code[pc];
        auto S = [&](int i) -> u64& { return s[(size_t)i]; };
        auto B = [&](int i) -> gjbin::BigInt& { return b[(size_t)i]; };
        auto M = [&](int i) -> std::vector<u64>& { return m[(size_t)i]; };
        size_t next = pc + 1;
        switch (in.op) {
        case OP_NOP: break;
        case OP_HALT: halted = true; next = pc; break;
        case OP_MOV: S(in.x0) = S(in.x1); break;
        case OP_LDI: S(in.x0) = mod->consts.at(in.imm); break;
        case OP_JMP: next = in.imm; break;
        case OP_JZ: if (zf) next = in.imm; break;
        case OP_JNZ: if (!zf) next = in.imm; break;
        case OP_JC: if (cf) next = in.imm; break;
        case OP_JNC: if (!cf) next = in.imm; break;
        case OP_JOK: if (ok) next = in.imm; break;
        case OP_JNO: if (!ok) next = in.imm; break;
        case OP_CMP: zf = (S(in.x0) == S(in.x1)); cf = (S(in.x0) < S(in.x1)); break;
        case OP_OUTS: out.push_back(std::to_string(S(in.x0))); break;
        case OP_OUTB: out.push_back(B(in.x0).toDec()); break;
        case OP_ADD: {
            u64 r; cf = __builtin_add_overflow(S(in.x1), S(in.x2), &r);
            S(in.x0) = r; zf = (r == 0); break;
        }
        case OP_SUB: {
            u64 a = S(in.x1), bb = S(in.x2), r = a - bb;
            cf = (a < bb); S(in.x0) = r; zf = (r == 0); break;
        }
        case OP_MUL: {
            u128 z = (u128)S(in.x1) * S(in.x2);
            S(in.x0) = (u64)z; cf = ((z >> 64) != 0); zf = (S(in.x0) == 0); break;
        }
        case OP_MULHI: {
            u128 z = (u128)S(in.x1) * S(in.x2);
            S(in.x0) = (u64)(z >> 64); zf = (S(in.x0) == 0); break;
        }
        case OP_MULADD: {
            u128 z = (u128)S(in.x1) * S(in.x2) + S(in.x3);
            S(in.x0) = (u64)z; cf = ((z >> 64) != 0); zf = (S(in.x0) == 0); break;
        }
        case OP_UDIVMOD: {
            u64 a = S(in.x2), bb = S(in.x3);
            if (bb == 0) { S(in.x0) = 0; S(in.x1) = 0; ok = false; zf = true; }
            else { S(in.x0) = a / bb; S(in.x1) = a % bb; ok = true; zf = (S(in.x0) == 0); }
            break;
        }
        case OP_SHL: {
            unsigned sh = (unsigned)(S(in.x2) & 63); u64 r = S(in.x1) << sh;
            S(in.x0) = r; zf = (r == 0); break;
        }
        case OP_SHR: {
            unsigned sh = (unsigned)(S(in.x2) & 63); u64 r = S(in.x1) >> sh;
            S(in.x0) = r; zf = (r == 0); break;
        }
        case OP_BITLEN: {
            u64 v = S(in.x1); S(in.x0) = v ? (64u - (u64)__builtin_clzll(v)) : 0; break;
        }
        case OP_CTZ: {
            u64 v = S(in.x1); S(in.x0) = v ? (u64)__builtin_ctzll(v) : 64; break;
        }
        case OP_AND: S(in.x0) = S(in.x1) & S(in.x2); zf = (S(in.x0) == 0); break;
        case OP_OR: S(in.x0) = S(in.x1) | S(in.x2); zf = (S(in.x0) == 0); break;
        case OP_XOR: S(in.x0) = S(in.x1) ^ S(in.x2); zf = (S(in.x0) == 0); break;
        case OP_MEMALLOC: {
            u64 n = S(in.x1);
            if (n > 1000000ULL) { S(in.x0) = 0; ok = false; zf = true; break; }
            heap.emplace_back((size_t)n, 0ULL);
            S(in.x0) = (u64)(heap.size() - 1);
            ok = true; zf = (n == 0);
            break;
        }
        case OP_MEMLOAD: {
            u64 h = S(in.x1), idx = S(in.x2);
            if (h < heap.size() && idx < heap[(size_t)h].size()) {
                S(in.x0) = heap[(size_t)h][(size_t)idx]; ok = true; zf = (S(in.x0) == 0);
            } else { S(in.x0) = 0; ok = false; zf = true; }
            break;
        }
        case OP_MEMSTORE: {
            u64 h = S(in.x1), idx = S(in.x2), v = S(in.x3);
            if (h < heap.size() && idx < heap[(size_t)h].size()) {
                heap[(size_t)h][(size_t)idx] = v; S(in.x0) = v; ok = true; zf = (v == 0);
            } else { S(in.x0) = 0; ok = false; zf = true; }
            break;
        }
        /* m-domain opcodes 0x20..0x2D and 0x43..0x45 are routed through execM()'s dispatch table (see below). */
        case OP_MFMA: {
            u128 z = (u128)S(in.x1) * S(in.x2) + S(in.x3) + (cf ? 1u : 0u);
            S(in.x0) = (u64)z;
            cf = ((u64)(z >> 64) != 0);
            zf = (S(in.x0) == 0);
            stat.bindFma++;
            break;
        }
        case OP_MFMA2: {
            u128 z = (u128)S(in.x2) * S(in.x3) + S(in.x4) + (cf ? 1u : 0u);
            S(in.x0) = (u64)z;
            S(in.x1) = (u64)(z >> 64);
            cf = ((u64)(z >> 64) != 0);
            zf = (S(in.x0) == 0 && S(in.x1) == 0);
            stat.bindFma++;
            break;
        }
        case OP_LEHMER_EST: {
            stat.bindLehmerPrim++;
            const std::vector<u64> &A = M(in.x1), &BB = M(in.x2);
            if (BB.empty()) { S(in.x0) = 0; ok = false; cf = true; zf = true; break; }
            if (A.size() < BB.size()) { S(in.x0) = 0; ok = true; cf = false; zf = true; break; }
            u64 btop = BB.back();
            u128 q = 0;
            if (A.size() == 1 && BB.size() == 1) {
                q = A[0] / btop;
            } else {
                u64 a1 = A.back();
                u64 a0 = A.size() >= 2 ? A[A.size() - 2] : 0;
                u128 num = ((u128)a1 << 64) | a0;
                q = num / btop;
            }
            if (q > (u128)(~0ULL)) { S(in.x0) = ~0ULL; ok = false; cf = true; }
            else { S(in.x0) = (u64)q; ok = true; cf = false; }
            zf = (S(in.x0) == 0);
            break;
        }
        case OP_LEHMER_STEP:
        case OP_LEHMER_BACK: {
            const std::vector<u64> &x = M(in.x2), &y = M(in.x3);
            bool addMode = (in.op == OP_LEHMER_BACK);
            if (x.size() != y.size()) { M(in.x0).clear(); M(in.x1).clear(); ok = false; cf = true; zf = true; break; }
            size_t n = x.size();
            std::vector<u64> ox, oy; int rok = 0;
            if (bindProd) {
                if (n) {
                    std::vector<u64> tx(n + 1, 0), ty(n + 1, 0);
                    rok = addMode
                        ? gjbin::gjbin_lehmer2_add_eq(tx.data(), ty.data(), x.data(), y.data(), n, S(8), S(9), S(10), S(11))
                        : gjbin::gjbin_lehmer2_eq(tx.data(), ty.data(), x.data(), y.data(), n, S(8), S(9), S(10), S(11));
                    ox = tx; oy = ty; detail::trim(ox); detail::trim(oy);
                } else rok = 1;
            } else {
                rok = detail::lehmer2Ref(ox, oy, x, y, n, S(8), S(9), S(10), S(11), addMode);
                stat.refOps++;
            }
            stat.bindLehmerPrim++;
            M(in.x0).swap(ox); M(in.x1).swap(oy);
            ok = (rok != 0); cf = !ok;
            zf = (M(in.x0).empty() && M(in.x1).empty());
            break;
        }
        case OP_NTT_BUTTERFLY: {
            u64 p = S(15);
            std::vector<u64> ox, oy; bool okv = false, cfv = false, zfv = false;
            detail::nttButterflyRef(M(in.x0), M(in.x1), M(in.x2), p, ox, oy, okv, cfv, zfv);
            M(in.x0).swap(ox); M(in.x1).swap(oy);
            ok = okv; cf = cfv; zf = zfv;
            stat.bindNtt++;
            break;
        }
        case OP_JSCHOOL: {
            // mD = mA * mB; JIT native template when available, otherwise gjbin basecase reference.
            std::vector<u64> r;
            bool used = jit.executeMul(M(in.x1), M(in.x2), r);
            if (!used) { r = detail::mulSchoolRef(M(in.x1), M(in.x2)); stat.jitFallbacks++; }
            else stat.jitHits++;
            M(in.x0).swap(r);
            ok = true; cf = false; zf = M(in.x0).empty();
            break;
        }
        case OP_JADDC: {
            // mD = mA + mB + CF_in; CF = carry-out (out-of-n-limb overflow), result keeps overflow limb.
            std::vector<u64> r; bool cout = false;
            bool cin = cf;
            bool used = jit.executeAddc(M(in.x1), M(in.x2), cin, r, cout);
            if (!used) { detail::addcRef(M(in.x1), M(in.x2), cin, r, cout); stat.jitFallbacks++; }
            else stat.jitHits++;
            M(in.x0).swap(r);
            ok = true; cf = cout; zf = M(in.x0).empty();
            break;
        }
        case OP_JSUBC: {
            // mD = mA - mB - CF_in (mod 2^(64n)); CF = borrow-out; result trimmed (empty = 0).
            std::vector<u64> r; bool bout = false;
            bool bin = cf;
            bool used = jit.executeSubc(M(in.x1), M(in.x2), bin, r, bout);
            if (!used) { detail::subcRef(M(in.x1), M(in.x2), bin, r, bout); stat.jitFallbacks++; }
            else stat.jitHits++;
            M(in.x0).swap(r);
            ok = true; cf = bout; zf = M(in.x0).empty();
            break;
        }
        case OP_JNTT: {
            // Single-limb butterfly with p in s15; JIT path only for reduced single-limb operands,
            // otherwise BigInt reference (same semantics as ntt_butterfly, incl. arbitrary large inputs).
            u64 p = S(15);
            std::vector<u64> ox, oy; bool okv = false, cfv = false, zfv = false;
            u64 u = 0, v = 0, w = 0, nu = 0, nv = 0;
            bool single = detail::singleLimbValue(M(in.x0), u) &&
                          detail::singleLimbValue(M(in.x1), v) &&
                          detail::singleLimbValue(M(in.x2), w);
            if (p >= 2 && single && u < p && v < p && w < p && jit.canExecute()) {
                if (jit.executeNtt(u, v, w, p, nu, nv)) {
                    ox.clear(); oy.clear();
                    if (nu) ox.push_back(nu);
                    if (nv) oy.push_back(nv);
                    okv = true; cfv = false; zfv = (nu == 0 && nv == 0);
                    stat.jitHits++;
                } else {
                    detail::nttButterflyRef(M(in.x0), M(in.x1), M(in.x2), p, ox, oy, okv, cfv, zfv);
                    stat.jitFallbacks++;
                }
            } else {
                if (p >= 2) jit.noteFallback();
                detail::nttButterflyRef(M(in.x0), M(in.x1), M(in.x2), p, ox, oy, okv, cfv, zfv);
                stat.jitFallbacks++;
            }
            M(in.x0).swap(ox); M(in.x1).swap(oy);
            ok = okv; cf = cfv; zf = zfv;
            break;
        }
        case OP_BLD: B(in.x0) = gjbin::BigInt(mod->strs.at(in.imm)); break;
        case OP_BMOV: B(in.x0) = B(in.x1); break;
        case OP_BADD: B(in.x0) = gjbin::add(B(in.x1), B(in.x2)); break;
        case OP_BSUB: B(in.x0) = gjbin::sub(B(in.x1), B(in.x2)); break;
        case OP_BMUL: B(in.x0) = gjbin::mul(B(in.x1), B(in.x2)); break;
        case OP_BDIV: B(in.x0) = gjbin::div(B(in.x1), B(in.x2)); break;
        case OP_BMOD: B(in.x0) = gjbin::mod(B(in.x1), B(in.x2)); break;
        case OP_BDIVMOD: {
            gjbin::BigInt q, r; gjbin::divmod(B(in.x2), B(in.x3), q, r);
            B(in.x0) = q; B(in.x1) = r; break;
        }
        case OP_BGCD: B(in.x0) = gjbin::gcd(B(in.x1), B(in.x2)); break;
        case OP_BEGCD: {
            gjbin::BigInt x, y;
            gjbin::BigInt g = gjbin::egcd(B(in.x3), B(in.x4), x, y);
            B(in.x0) = g; B(in.x1) = x; B(in.x2) = y; break;
        }
        case OP_BMODINV: {
            gjbin::BigInt inv;
            ok = gjbin::modInverse(B(in.x1), B(in.x2), inv);
            B(in.x0) = ok ? inv : gjbin::BigInt(0); zf = ok; break;
        }
        case OP_BPOWMOD:
            B(in.x0) = gjbin::powMod(B(in.x1), B(in.x2), B(in.x3)); break;
        case OP_BISPRIME:
            S(in.x0) = gjbin::isProbablePrime(B(in.x1), 25) ? 1ULL : 0ULL; break;
        case OP_BNEXTPRIME:
            B(in.x0) = gjbin::nextPrime(B(in.x1)); break;
        case OP_BCMP: {
            int c = gjbin::cmp(B(in.x1), B(in.x2));
            S(in.x0) = c < 0 ? (u64)-1 : (u64)(c > 0 ? 1 : 0);
            zf = (c == 0);
            break;
        }
        case OP_BSHL: {
            u64 sh = S(in.x2);
            if (sh > 1000000ULL) { ok = false; zf = true; B(in.x0) = gjbin::BigInt(0); break; }
            gjbin::BigInt t = B(in.x1); t.shlBitsInPlace((size_t)sh); B(in.x0) = t; break;
        }
        case OP_BSHR: {
            u64 sh = S(in.x2);
            if (sh > 1000000ULL) { ok = false; zf = true; B(in.x0) = gjbin::BigInt(0); break; }
            gjbin::BigInt t = B(in.x1); t.shrBitsInPlace((size_t)sh); B(in.x0) = t; break;
        }
        case OP_BNEG:
            B(in.x0) = gjbin::negate(B(in.x1)); break;
        case OP_BADD3:
            B(in.x0) = gjbin::add(gjbin::add(B(in.x1), B(in.x2)), B(in.x3)); break;
        case OP_BLOW: {
            u64 lo = B(in.x1).d.empty() ? 0ULL : B(in.x1).d[0];
            S(in.x0) = lo; zf = (lo == 0); break;
        }
        case OP_BFROM:
            B(in.x0) = gjbin::BigInt(S(in.x1)); zf = (S(in.x1) == 0); break;
        case OP_BMONT: {
            gjbin::BigInt out;
            bool okm = detail::montMulBig(B(in.x1), B(in.x2), B(in.x3), out);
            if (!okm) { ok = false; cf = true; zf = true; B(in.x0) = gjbin::BigInt(0); break; }
            B(in.x0) = out; ok = true; cf = false; zf = out.isZero(); break;
        }
        default:
            if ((in.op >= OP_MZERO && in.op <= OP_MLOW) ||
                (in.op >= OP_MLEH2 && in.op <= OP_BLOWADDMUL)) {
                execM(*this, in); // v0.2 P0: m-domain dispatch table (production vs reference)
            } else {
                throw std::runtime_error("GJ-ISA: illegal opcode");
            }
        }
        pc = next;
        steps++;
    }

    void run() {
        halted = false;
        while (!halted) {
            if (steps > maxSteps) throw std::runtime_error("GJ-ISA: step limit exceeded");
            step();
        }
    }
};

// ============================================================================
// v0.2 P0: m-domain dispatch table.
// Bound handlers call production gjbin low-level primitives directly
// (gjbin_add_n / gjbin_sub_n / gjbin_mul_1 / gjbin_addmul1u /
//  gjbin_submul_ret / gjbin_lehmer2_eq / gjbin_lehmer2_add_eq).
// Reference handlers are the C++ oracle loops used by v0.1.
// ============================================================================
namespace detail {
inline void mZeroH(VM &vm, const Instr &in) { vm.m[in.x0].clear(); }
inline void mSetH(VM &vm, const Instr &in) {
    u64 v = vm.s[in.x1];
    std::vector<u64> r;
    if (v) r.push_back(v);
    vm.m[in.x0].swap(r);
}
inline void mCopyH(VM &vm, const Instr &in) { vm.m[in.x0] = vm.m[in.x1]; }

inline void mAddBound(VM &vm, const Instr &in) {
    const std::vector<u64> &a = vm.m[in.x1], &b = vm.m[in.x2];
    size_t n = a.size() > b.size() ? a.size() : b.size();
    std::vector<u64> r;
    if (n) {
        std::vector<u64> aa(n, 0), bb(n, 0), rr(n + 1, 0);
        for (size_t i = 0; i < a.size(); i++) aa[i] = a[i];
        for (size_t i = 0; i < b.size(); i++) bb[i] = b[i];
        u64 c = gjbin::gjbin_add_n(rr.data(), aa.data(), bb.data(), n);
        rr[n] = c;
        trim(rr); r.swap(rr);
        vm.cf = (c != 0);
    } else vm.cf = false;
    vm.m[in.x0].swap(r);
    vm.stat.bindMadd++;
}
inline void mAddRef(VM &vm, const Instr &in) {
    bool c = false;
    std::vector<u64> r = addVec(vm.m[in.x1], vm.m[in.x2], c);
    vm.m[in.x0].swap(r); vm.cf = c; vm.stat.refOps++;
}
inline void mSubBound(VM &vm, const Instr &in) {
    const std::vector<u64> &a = vm.m[in.x1], &b = vm.m[in.x2];
    size_t n = a.size() > b.size() ? a.size() : b.size();
    std::vector<u64> r;
    if (n) {
        std::vector<u64> aa(n, 0), bb(n, 0), rr(n, 0);
        for (size_t i = 0; i < a.size(); i++) aa[i] = a[i];
        for (size_t i = 0; i < b.size(); i++) bb[i] = b[i];
        u64 br = gjbin::gjbin_sub_n(rr.data(), aa.data(), bb.data(), n);
        trim(rr); r.swap(rr);
        vm.ok = (br == 0); vm.cf = (br != 0);
    } else { vm.ok = true; vm.cf = false; }
    vm.m[in.x0].swap(r);
    vm.stat.bindMsub++;
}
inline void mSubRef(VM &vm, const Instr &in) {
    bool br = false;
    std::vector<u64> r = subVec(vm.m[in.x1], vm.m[in.x2], br);
    vm.m[in.x0].swap(r); vm.ok = !br; vm.cf = br; vm.stat.refOps++;
}
inline void mMul1Bound(VM &vm, const Instr &in) {
    const std::vector<u64> &a = vm.m[in.x1];
    u64 k = vm.s[in.x2];
    std::vector<u64> r;
    if (!a.empty() && k) {
        std::vector<u64> rr(a.size() + 1, 0);
        u64 c = gjbin::gjbin_mul_1(rr.data(), a.data(), a.size(), k);
        rr[a.size()] = c;
        trim(rr); r.swap(rr);
    }
    vm.m[in.x0].swap(r);
    vm.stat.bindMmul1++;
}
inline void mMul1Ref(VM &vm, const Instr &in) {
    std::vector<u64> r = mul1Vec(vm.m[in.x1], vm.s[in.x2]);
    vm.m[in.x0].swap(r); vm.stat.refOps++;
}
inline void mAddmul1Bound(VM &vm, const Instr &in) {
    const std::vector<u64> &a = vm.m[in.x1], &b = vm.m[in.x2];
    u64 k = vm.s[in.x3];
    std::vector<u64> r;
    if (b.empty() || k == 0) {
        r = a;
        vm.cf = false;
    } else {
        size_t L = a.size() > (b.size() + 1) ? a.size() : (b.size() + 1);
        std::vector<u64> rr(L + 2, 0);
        for (size_t i = 0; i < a.size(); i++) rr[i] = a[i];
        u64 c = gjbin::gjbin_addmul1u(rr.data(), b.data(), b.size(), k);
        size_t pos = b.size();
        u128 z = (u128)rr[pos] + c; rr[pos] = (u64)z;
        u64 cy = (u64)(z >> 64); pos++;
        while (cy) {
            if (pos >= rr.size()) rr.push_back(0);
            u128 zz = (u128)rr[pos] + cy; rr[pos] = (u64)zz; cy = (u64)(zz >> 64); pos++;
        }
        bool carry = false;
        for (size_t i = L; i < rr.size(); i++) if (rr[i]) { carry = true; break; }
        trim(rr); r.swap(rr);
        vm.cf = carry;
    }
    vm.m[in.x0].swap(r);
    vm.stat.bindMaddmul1++;
}
inline void mAddmul1Ref(VM &vm, const Instr &in) {
    std::vector<u64> p = mul1Vec(vm.m[in.x2], vm.s[in.x3]);
    bool c = false;
    std::vector<u64> r = addVec(vm.m[in.x1], p, c);
    vm.m[in.x0].swap(r); vm.cf = c; vm.stat.refOps++;
}
inline void mSubmul1Bound(VM &vm, const Instr &in) {
    const std::vector<u64> &a = vm.m[in.x1], &b = vm.m[in.x2];
    u64 k = vm.s[in.x3];
    std::vector<u64> r;
    bool borrow = false;
    if (b.empty() || k == 0) {
        r = a;
    } else {
        size_t n = a.size() > (b.size() + 1) ? a.size() : (b.size() + 1);
        std::vector<u64> rr(n + 1, 0);
        for (size_t i = 0; i < a.size(); i++) rr[i] = a[i];
        u64 br = gjbin::gjbin_submul_ret(rr.data(), b.data(), b.size(), k);
        u64 v = rr[b.size()]; rr[b.size()] = v - br; bool bw = (v < br);
        size_t pos = b.size() + 1;
        while (bw && pos < n) {
            u64 vv = rr[pos]; rr[pos] = vv - 1; bw = (vv == 0); pos++;
        }
        borrow = bw;
        rr.resize(n);
        trim(rr); r.swap(rr);
    }
    vm.m[in.x0].swap(r);
    vm.ok = !borrow; vm.cf = borrow;
    vm.stat.bindMsubmul1++;
}
inline void mSubmul1Ref(VM &vm, const Instr &in) {
    std::vector<u64> p = mul1Vec(vm.m[in.x2], vm.s[in.x3]);
    bool br = false;
    std::vector<u64> r = subVec(vm.m[in.x1], p, br);
    vm.m[in.x0].swap(r); vm.ok = !br; vm.cf = br; vm.stat.refOps++;
}
inline void mLehmerH(VM &vm, const Instr &in) {
    const std::vector<u64> &x = vm.m[in.x2], &y = vm.m[in.x3];
    bool addMode = (in.op == OP_MLEH2ADD || in.op == OP_LEHMER_BACK);
    if (x.size() != y.size()) {
        vm.m[in.x0].clear(); vm.m[in.x1].clear();
        vm.ok = false; vm.cf = true; vm.zf = true; return;
    }
    size_t n = x.size();
    std::vector<u64> ox, oy; int rok = 0;
    if (vm.bindProd) {
        if (n) {
            std::vector<u64> tx(n + 1, 0), ty(n + 1, 0);
            rok = addMode
                ? gjbin::gjbin_lehmer2_add_eq(tx.data(), ty.data(), x.data(), y.data(), n, vm.s[8], vm.s[9], vm.s[10], vm.s[11])
                : gjbin::gjbin_lehmer2_eq(tx.data(), ty.data(), x.data(), y.data(), n, vm.s[8], vm.s[9], vm.s[10], vm.s[11]);
            ox = tx; oy = ty; trim(ox); trim(oy);
        } else rok = 1;
        if (in.op == OP_MLEH2 || in.op == OP_MLEH2ADD) vm.stat.bindLehmer++;
        else vm.stat.bindLehmerPrim++;
    } else {
        rok = lehmer2Ref(ox, oy, x, y, n, vm.s[8], vm.s[9], vm.s[10], vm.s[11], addMode);
        vm.stat.refOps++;
    }
    vm.m[in.x0].swap(ox); vm.m[in.x1].swap(oy);
    vm.ok = (rok != 0); vm.cf = !vm.ok;
    vm.zf = (vm.m[in.x0].empty() && vm.m[in.x1].empty());
}
inline void mShiftH(VM &vm, const Instr &in) {
    const std::vector<u64> &a = vm.m[in.x1];
    u64 bits = vm.s[in.x2];
    std::vector<u64> r;
    if (in.op == OP_MSHL) {
        if (!a.empty()) {
            size_t ws = (size_t)(bits >> 6); unsigned bs = (unsigned)(bits & 63);
            r.assign(a.size() + ws + 1, 0);
            for (size_t i = 0; i < a.size(); i++) {
                r[i + ws] |= a[i] << bs;
                if (bs) { u64 hi = a[i] >> (64 - bs); if (i + ws + 1 < r.size()) r[i + ws + 1] |= hi; }
            }
            trim(r);
        }
    } else {
        if (!a.empty()) {
            size_t ws = (size_t)(bits >> 6); unsigned bs = (unsigned)(bits & 63);
            if (ws < a.size()) {
                r.assign(a.size() - ws, 0);
                for (size_t i = 0; i + ws < a.size(); i++) {
                    u64 lo = a[i + ws] >> bs;
                    u64 hi = (bs && i + ws + 1 < a.size()) ? (a[i + ws + 1] << (64 - bs)) : 0;
                    r[i] = lo | hi;
                }
                trim(r);
            }
        }
    }
    vm.m[in.x0].swap(r);
}
inline void mBitlenH(VM &vm, const Instr &in) { vm.s[in.x0] = (u64)bitlenVec(vm.m[in.x1]); }
inline void mGetbitH(VM &vm, const Instr &in) {
    u64 idx = vm.s[in.x2]; size_t wi = (size_t)(idx >> 6); unsigned bi = (unsigned)(idx & 63);
    const std::vector<u64> &a = vm.m[in.x1];
    vm.s[in.x0] = (wi < a.size()) ? ((a[wi] >> bi) & 1ULL) : 0ULL;
}
inline void mCmpH(VM &vm, const Instr &in) {
    const std::vector<u64> &a = vm.m[in.x1], &b = vm.m[in.x2];
    int c = 0;
    if (a.size() != b.size()) c = a.size() < b.size() ? -1 : 1;
    else for (size_t i = a.size(); i-- > 0;) if (a[i] != b[i]) { c = a[i] < b[i] ? -1 : 1; break; }
    vm.s[in.x0] = (u64)(long long)c;
}
inline void mLowH(VM &vm, const Instr &in) { vm.s[in.x0] = vm.m[in.x1].empty() ? 0ULL : vm.m[in.x1][0]; }


} // namespace detail

inline void execM(VM &vm, const Instr &in) {
    typedef void (*MHandler)(VM &, const Instr &);
    struct Entry { u8 op; MHandler bound; MHandler ref; };
    static const Entry table[] = {
        { OP_MZERO,     detail::mZeroH,       detail::mZeroH },
        { OP_MSET,      detail::mSetH,        detail::mSetH },
        { OP_MCOPY,     detail::mCopyH,       detail::mCopyH },
        { OP_MADD,      detail::mAddBound,    detail::mAddRef },
        { OP_MSUB,      detail::mSubBound,    detail::mSubRef },
        { OP_MMUL1,     detail::mMul1Bound,   detail::mMul1Ref },
        { OP_MADDMUL1,  detail::mAddmul1Bound,detail::mAddmul1Ref },
        { OP_MSUBMUL1,  detail::mSubmul1Bound,detail::mSubmul1Ref },
        { OP_MSHL,      detail::mShiftH,      detail::mShiftH },
        { OP_MSHR,      detail::mShiftH,      detail::mShiftH },
        { OP_MBITLEN,   detail::mBitlenH,     detail::mBitlenH },
        { OP_MGETBIT,   detail::mGetbitH,     detail::mGetbitH },
        { OP_MCMP,      detail::mCmpH,        detail::mCmpH },
        { OP_MLOW,      detail::mLowH,        detail::mLowH },
        { OP_MLEH2,     detail::mLehmerH,     detail::mLehmerH },
        { OP_MLEH2ADD,  detail::mLehmerH,     detail::mLehmerH },
        { OP_BLOWADDMUL,detail::mAddmul1Bound,detail::mAddmul1Ref }
    };
    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
        if (table[i].op == in.op) {
            MHandler h = vm.bindProd ? table[i].bound : table[i].ref;
            h(vm, in);
            return;
        }
    }
    throw std::runtime_error("GJ-ISA: illegal m opcode");
}

} // namespace gjisa
#endif