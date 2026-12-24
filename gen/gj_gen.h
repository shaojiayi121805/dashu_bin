// GJ-GEN v0.1 (route C): parameterized mathematical formula -> GJ-IR.
//
// First template: radix-2 NTT butterfly network (forward transform).
// Parameters: n (transform length), mod (modulus), omega (primitive n-th root
// of unity), input vector, and retIndex (which output coefficient @main returns).
//
// Scope after route-C completion slice:
//   - n in {2,4,...,64} (kMaxNttN=64), forward and inverse NTT.
//   - generateNtt: fixed-input, single-block unrolled IR; n<=8 keeps the full
//     network, n>8 keeps only the backward slice feeding retIndex.
//   - generateNttRuntime: runtime inputs via function parameters %x0..%x{n-1}.
//   - generateNttLoop: loop/memory IR (mem.alloc/load/store + multi-block
//     back-edges). Host evaluator supports it; the v0.3 straight-line ISA
//     lowerer does not lower mem/loops yet.
//   - generateFormula: generic formula AST template (const/var/add/sub/mul/
//     mod/powmod/gcd) -> IR, with runtime arguments.
//   - Performance comparison: see gen/gj_gen_harness.cpp (host evaluator vs
//     GJ-ISA VM for fixed generated code vs C++ reference).
//
// Formula (forward DFT over the n-th roots of unity):
//   Y[k] = sum_{j=0}^{n-1} X[j] * omega^(j*k) mod mod
// lowered to iterative Cooley-Tukey with bit-reversed input and per-stage
// twiddle constants computed at generation time.
#ifndef GJ_GEN_H
#define GJ_GEN_H

#include "../ir/gj_ir.h"
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace gjgen {

constexpr int kMaxNttN = 64;
constexpr uint64_t kMaxMod = 2000000000ULL; // keeps a*b in uint64 during oracle evaluation

enum class ErrorCode {
    Ok = 0,
    BadN = 1,
    BadMod = 2,
    BadRoot = 3,
    BadInput = 4,
    BadRetIndex = 5
};

struct Error {
    ErrorCode code = ErrorCode::Ok;
    std::string message;
    bool ok() const { return code == ErrorCode::Ok; }
};

struct NttParams {
    int n = 8;
    uint64_t mod = 998244353ULL;
    uint64_t omega = 372528824ULL; // primitive 8th root of 998244353
    bool inverse = false;           // inverse NTT (uses omega^{-1} and n^{-1} scaling)
};

struct NttResult {
    gjir::Module module;
    std::string ir;
    std::vector<uint64_t> expected; // full length-n output vector
    uint64_t selected = 0;          // expected[retIndex]
    int butterflies = 0;
    int stages = 0;
    int irInstrCount = 0;
};

inline uint64_t mulMod(uint64_t a, uint64_t b, uint64_t mod) {
    return (a * b) % mod;
}

inline uint64_t powMod(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t r = 1 % mod;
    uint64_t a = base % mod;
    while (exp > 0) {
        if (exp & 1ULL) r = mulMod(r, a, mod);
        a = mulMod(a, a, mod);
        exp >>= 1ULL;
    }
    return r;
}

inline bool isPowerOfTwo(int x) { return x > 0 && (x & (x - 1)) == 0; }

inline bool validateNtt(const NttParams &p, const std::vector<uint64_t> &input,
                        int retIndex, Error &err) {
    err = Error{};
    auto fail = [&](ErrorCode c, const std::string &msg) {
        err.code = c;
        err.message = msg;
        return false;
    };
    if (p.n < 2 || p.n > kMaxNttN || !isPowerOfTwo(p.n)) {
        std::ostringstream o;
        o << "ntt: n must be a power of two in [2," << kMaxNttN
             << "] (register-resident single-block lowering limit); got "
          << p.n;
        return fail(ErrorCode::BadN, o.str());
    }
    if (p.mod < 3 || p.mod > kMaxMod) {
        std::ostringstream o;
        o << "ntt: mod must be in [3," << kMaxMod << "]; got " << p.mod;
        return fail(ErrorCode::BadMod, o.str());
    }
    if (p.omega == 0 || p.omega >= p.mod) {
        std::ostringstream o;
        o << "ntt: omega must be in [1,mod-1]; got " << p.omega;
        return fail(ErrorCode::BadRoot, o.str());
    }
    if (powMod(p.omega, (uint64_t)p.n, p.mod) != 1ULL) {
        std::ostringstream o;
        o << "ntt: omega^" << p.n << " mod " << p.mod << " != 1 (got "
          << powMod(p.omega, (uint64_t)p.n, p.mod) << "); omega must be a primitive "
          << p.n << "-th root of unity";
        return fail(ErrorCode::BadRoot, o.str());
    }
    if (powMod(p.omega, (uint64_t)(p.n / 2), p.mod) == 1ULL) {
        std::ostringstream o;
        o << "ntt: omega^" << (p.n / 2) << " mod " << p.mod
          << " == 1; omega does not have exact order " << p.n;
        return fail(ErrorCode::BadRoot, o.str());
    }
    if ((int)input.size() != p.n) {
        std::ostringstream o;
        o << "ntt: input length must be " << p.n << "; got " << input.size();
        return fail(ErrorCode::BadInput, o.str());
    }
    for (int i = 0; i < p.n; i++) {
        if (input[(size_t)i] >= p.mod) {
            std::ostringstream o;
            o << "ntt: input[" << i << "]=" << input[(size_t)i] << " is not < mod=" << p.mod;
            return fail(ErrorCode::BadInput, o.str());
        }
    }
    if (retIndex < 0 || retIndex >= p.n) {
        std::ostringstream o;
        o << "ntt: retIndex must be in [0," << (p.n - 1) << "]; got " << retIndex;
        return fail(ErrorCode::BadRetIndex, o.str());
    }
    return true;
}

// Host reference oracle for the same formula (naive O(n^2) forward DFT).
inline std::vector<uint64_t> nttReference(const NttParams &p, const std::vector<uint64_t> &input) {
    std::vector<uint64_t> y((size_t)p.n, 0);
    uint64_t root = p.inverse ? powMod(p.omega, (uint64_t)(p.n - 1), p.mod) : p.omega;
    for (int k = 0; k < p.n; k++) {
        uint64_t sum = 0;
        for (int j = 0; j < p.n; j++) {
            uint64_t w = powMod(root, (uint64_t)((long long)j * k), p.mod);
            uint64_t term = mulMod(input[(size_t)j] % p.mod, w, p.mod);
            sum = (sum + term) % p.mod;
        }
        y[(size_t)k] = sum;
    }
    if (p.inverse) {
        uint64_t invn = powMod((uint64_t)p.n, (uint64_t)(p.mod - 2), p.mod);
        for (int k = 0; k < p.n; k++) y[(size_t)k] = mulMod(y[(size_t)k], invn, p.mod);
    }
    return y;
}

// For n > 8 the full butterfly network keeps all n values live and exceeds the
// lowerer's 16 bigint registers.  Keep only the backward slice feeding `ret`
// and re-materialize every bigint.const immediately before each use.  The
// resulting straight-line block computes the same selected output with O(1)
// live temporaries instead of O(n) live array elements.
inline void inlineSliceToRet(gjir::Module &m) {
    if (m.funcs.empty() || m.funcs[0].blocks.empty()) return;
    auto &insts = m.funcs[0].blocks[0].insts;
    std::map<std::string, int> defIdx;
    for (int i = 0; i < (int)insts.size(); i++)
        if (!insts[(size_t)i].result.empty()) defIdx[insts[(size_t)i].result] = i;
    std::vector<bool> keep(insts.size(), false);
    std::vector<int> work;
    for (int i = 0; i < (int)insts.size(); i++)
        if (insts[(size_t)i].op == "ret") { keep[(size_t)i] = true; work.push_back(i); }
    while (!work.empty()) {
        int i = work.back(); work.pop_back();
        const auto &in = insts[(size_t)i];
        for (const auto &a : in.args) {
            auto it = defIdx.find(a);
            if (it == defIdx.end()) continue;
            int d = it->second;
            if (!keep[(size_t)d]) { keep[(size_t)d] = true; work.push_back(d); }
        }
    }
    std::vector<gjir::Instr> out;
    int ctr = 0;
    auto freshConst = [&](const gjir::Instr &cd) {
        gjir::Instr c;
        c.result = "%lc" + std::to_string(ctr++);
        c.type = gjir::Type::BigInt;
        c.op = "bigint.const";
        c.args = cd.args;
        return c;
    };
    for (size_t i = 0; i < insts.size(); i++) {
        if (!keep[i]) continue;
        const gjir::Instr &in = insts[i];
        if (in.op == "bigint.const") continue; // inlined at each use
        gjir::Instr cp = in;
        for (auto &a : cp.args) {
            auto it = defIdx.find(a);
            if (it != defIdx.end() && insts[(size_t)it->second].op == "bigint.const") {
                gjir::Instr lc = freshConst(insts[(size_t)it->second]);
                a = lc.result;
                out.push_back(lc);
            }
        }
        out.push_back(cp);
    }
    insts.swap(out);
}

// Generate GJ-IR for the forward NTT of `input`. Returns a default-initialized
// result with module.funcs empty on validation failure; check err.ok().
inline NttResult generateNtt(const NttParams &p, const std::vector<uint64_t> &input,
                             int retIndex, Error &err) {
    NttResult res;
    if (!validateNtt(p, input, retIndex, err)) return res;

    std::vector<uint64_t> expected = nttReference(p, input);
    res.expected = expected;
    res.selected = expected[(size_t)retIndex];

    gjir::Builder b("gjgen_ntt_n" + std::to_string(p.n));
    b.beginFunction("main", {}, gjir::Type::BigInt);
    b.addBlock("entry");

    auto cst = [&](uint64_t v) { return b.bigintConst(std::to_string(v)); };

    std::vector<std::string> x((size_t)p.n);
    for (int i = 0; i < p.n; i++) x[(size_t)i] = cst(input[(size_t)i]);

    // Bit-reversal permutation is a compile-time rewiring of SSA values.
    for (int i = 1, j = 0; i < p.n; i++) {
        int bit = p.n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[(size_t)i], x[(size_t)j]);
    }

    int butterflies = 0;
    int stages = 0;
    uint64_t root = p.inverse ? powMod(p.omega, (uint64_t)(p.n - 1), p.mod) : p.omega;
    for (int len = 2; len <= p.n; len <<= 1) {
        stages++;
        int half = len >> 1;
        uint64_t wlen = powMod(root, (uint64_t)(p.n / len), p.mod);
        for (int base = 0; base < p.n; base += len) {
            uint64_t w = 1;
            for (int j = 0; j < half; j++) {
                int ip = base + j;
                int iq = base + j + half;
                std::string u = x[(size_t)ip];
                std::string v0 = x[(size_t)iq];
                std::string v;
                if (w == 1) {
                    v = v0;
                } else {
                    std::string wc = cst(w);
                    std::string prod = b.bigintMul(v0, wc);
                    std::string mc = cst(p.mod);
                    v = b.bigintMod(prod, mc);
                }
                std::string sum = b.bigintAdd(u, v);
                std::string mc1 = cst(p.mod);
                std::string a = b.bigintMod(sum, mc1);

                std::string diff = b.bigintSub(u, v);
                std::string mc2 = cst(p.mod);
                std::string shifted = b.bigintAdd(diff, mc2);
                std::string mc3 = cst(p.mod);
                std::string bb = b.bigintMod(shifted, mc3);

                x[(size_t)ip] = a;
                x[(size_t)iq] = bb;
                butterflies++;
                w = mulMod(w, wlen, p.mod);
            }
        }
    }

    std::string outv = x[(size_t)retIndex];
    if (p.inverse) {
        uint64_t invn = powMod((uint64_t)p.n, (uint64_t)(p.mod - 2), p.mod);
        std::string iv = cst(invn);
        std::string mv = b.bigintMul(outv, iv);
        std::string mm = cst(p.mod);
        outv = b.bigintMod(mv, mm);
    }
    b.emitRet(outv);
    res.module = b.mod;
    if (p.n > 8) inlineSliceToRet(res.module);
    res.ir = gjir::printModule(res.module);
    res.butterflies = butterflies;
    res.stages = stages;
    res.irInstrCount = (int)res.module.funcs[0].blocks[0].insts.size();
    return res;
}

// Runtime-input variant: inputs are function parameters `%x0..%x{n-1}`
// instead of baked bigint.const values. The emitted @main can be evaluated
// with evalModuleArgs(module, "main", {x0,...,x{n-1}}, err).
struct NttRuntimeResult {
    gjir::Module module;
    std::string ir;
    int butterflies = 0;
    int stages = 0;
    int irInstrCount = 0;
};

inline NttRuntimeResult generateNttRuntime(const NttParams &p, int retIndex, Error &err) {
    NttRuntimeResult res;
    std::vector<uint64_t> dummy((size_t)p.n, 1);
    if (!validateNtt(p, dummy, retIndex, err)) return res;
    gjir::Builder b("gjgen_ntt_rt_n" + std::to_string(p.n));
    std::vector<gjir::Param> params;
    params.reserve((size_t)p.n);
    for (int i = 0; i < p.n; i++) {
        gjir::Param pr; pr.name = "x" + std::to_string(i); pr.type = gjir::Type::BigInt;
        params.push_back(pr);
    }
    b.beginFunction("main", params, gjir::Type::BigInt);
    b.addBlock("entry");
    auto cst = [&](uint64_t v) { return b.bigintConst(std::to_string(v)); };
    std::vector<std::string> x((size_t)p.n);
    for (int i = 0; i < p.n; i++) x[(size_t)i] = "%x" + std::to_string(i);
    for (int i = 1, j = 0; i < p.n; i++) {
        int bit = p.n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[(size_t)i], x[(size_t)j]);
    }
    int butterflies = 0, stages = 0;
    uint64_t root = p.inverse ? powMod(p.omega, (uint64_t)(p.n - 1), p.mod) : p.omega;
    for (int len = 2; len <= p.n; len <<= 1) {
        stages++;
        int half = len >> 1;
        uint64_t wlen = powMod(root, (uint64_t)(p.n / len), p.mod);
        for (int base = 0; base < p.n; base += len) {
            uint64_t w = 1;
            for (int j = 0; j < half; j++) {
                int ip = base + j, iq = base + j + half;
                std::string u = x[(size_t)ip], v0 = x[(size_t)iq], v;
                if (w == 1) v = v0;
                else {
                    std::string wc = cst(w);
                    std::string prod = b.bigintMul(v0, wc);
                    std::string mc = cst(p.mod);
                    v = b.bigintMod(prod, mc);
                }
                std::string sum = b.bigintAdd(u, v);
                std::string mc1 = cst(p.mod);
                std::string a = b.bigintMod(sum, mc1);
                std::string diff = b.bigintSub(u, v);
                std::string mc2 = cst(p.mod);
                std::string shifted = b.bigintAdd(diff, mc2);
                std::string mc3 = cst(p.mod);
                std::string bb = b.bigintMod(shifted, mc3);
                x[(size_t)ip] = a; x[(size_t)iq] = bb;
                butterflies++;
                w = mulMod(w, wlen, p.mod);
            }
        }
    }
    std::string outv = x[(size_t)retIndex];
    if (p.inverse) {
        uint64_t invn = powMod((uint64_t)p.n, (uint64_t)(p.mod - 2), p.mod);
        std::string iv = cst(invn);
        std::string mv = b.bigintMul(outv, iv);
        std::string mm = cst(p.mod);
        outv = b.bigintMod(mv, mm);
    }
    b.emitRet(outv);
    res.module = b.mod;
    if (p.n > 8) inlineSliceToRet(res.module);
    res.ir = gjir::printModule(res.module);
    res.butterflies = butterflies;
    res.stages = stages;
    res.irInstrCount = (int)res.module.funcs[0].blocks[0].insts.size();
    return res;
}
// Loop/memory IR variant: keeps the n-element array in mem.alloc memory and
// iterates each stage with runtime i64 loop counters. Inputs are function
// parameters `%x0..%x{n-1}`; the generated function returns selected output.
struct NttLoopResult {
    gjir::Module module;
    std::string ir;
    int butterflies = 0;
    int stages = 0;
    int irInstrCount = 0;
};

inline NttLoopResult generateNttLoop(const NttParams &p, int retIndex, Error &err) {
    NttLoopResult res;
    std::vector<uint64_t> dummy((size_t)p.n, 1);
    if (!validateNtt(p, dummy, retIndex, err)) return res;
    gjir::Builder b("gjgen_ntt_loop_n" + std::to_string(p.n));
    std::vector<gjir::Param> params;
    for (int i = 0; i < p.n; i++) { gjir::Param pr; pr.name = "x" + std::to_string(i); pr.type = gjir::Type::BigInt; params.push_back(pr); }
    b.beginFunction("main", params, gjir::Type::BigInt);
    b.addBlock("entry");
    std::string nC = b.i64Const(p.n);
    std::string mem = b.emit("mem.alloc", {nC}, gjir::Type::Mem);
    auto bitRev = [&](int idx) {
        int r = 0;
        for (int bit = 1; bit < p.n; bit <<= 1) r = (r << 1) | ((idx & bit) ? 1 : 0);
        return r;
    };
    for (int i = 0; i < p.n; i++) {
        std::string idx = b.i64Const(bitRev(i));
        std::string xl = b.emit("limb.from_bigint", {"%x" + std::to_string(i)}, gjir::Type::Limb);
        (void)b.emit("mem.store", {mem, idx, xl}, gjir::Type::Limb);
    }
    std::string modC = b.bigintConst(std::to_string(p.mod));
    std::string oneB = b.bigintConst("1");
    std::string zeroI = b.i64Const(0);
    std::string oneI = b.i64Const(1);
    int stages = 0;
    for (int len = 2; len <= p.n; len <<= 1) stages++;
    std::string firstBase = "s0_base";
    b.emitBr(firstBase, {zeroI});
    uint64_t root = p.inverse ? powMod(p.omega, (uint64_t)(p.n - 1), p.mod) : p.omega;
    int k = 0;
    for (int len = 2; len <= p.n; len <<= 1, k++) {
        int half = len >> 1;
        uint64_t wlen = powMod(root, (uint64_t)(p.n / len), p.mod);
        std::string sfx = std::to_string(k);
        std::string hdr = "s" + sfx + "_base";
        std::string jh = "s" + sfx + "_j";
        std::string body = "s" + sfx + "_body";
        std::string nextBase = "s" + sfx + "_nextbase";
        std::string after = (k + 1 < stages) ? ("s" + std::to_string(k + 1) + "_base") : "done";
        std::string pb = "%b" + sfx;
        std::string hb = "%hb" + sfx, hj = "%hj" + sfx, hw = "%hw" + sfx;
        std::string nb = "%nb" + sfx;
        std::string bb = "%bb" + sfx, bj = "%bj" + sfx, bw = "%bw" + sfx;
        // base loop: while base < n
        b.addBlock(hdr, {{"b" + sfx, gjir::Type::I64}});
        std::string nI = b.i64Const(p.n);
        std::string baseCmp = b.emit("i64.lt", {pb, nI}, gjir::Type::Bool);
        std::string j0 = b.i64Const(0);
        std::string w0 = b.bigintConst("1");
        b.emitCondBr(baseCmp, jh, {pb, j0, w0}, after, after == "done" ? std::vector<std::string>{} : std::vector<std::string>{zeroI});
        // j loop: j < half, w carries the twiddle
        b.addBlock(jh, {{"hb" + sfx, gjir::Type::I64}, {"hj" + sfx, gjir::Type::I64}, {"hw" + sfx, gjir::Type::BigInt}});
        std::string halfI = b.i64Const(half);
        std::string jCmp = b.emit("i64.lt", {hj, halfI}, gjir::Type::Bool);
        b.emitCondBr(jCmp, body, {hb, hj, hw}, nextBase, {hb});
        b.addBlock(nextBase, {{"nb" + sfx, gjir::Type::I64}});
        std::string lenI = b.i64Const(len);
        std::string baseNext = b.emit("i64.add", {nb, lenI}, gjir::Type::I64);
        b.emitBr(hdr, {baseNext});
        b.addBlock(body, {{"bb" + sfx, gjir::Type::I64}, {"bj" + sfx, gjir::Type::I64}, {"bw" + sfx, gjir::Type::BigInt}});
        std::string ip = b.emit("i64.add", {bb, bj}, gjir::Type::I64);
        std::string iq = b.emit("i64.add", {ip, halfI}, gjir::Type::I64);
        std::string uL = b.emit("mem.load", {mem, ip}, gjir::Type::Limb);
        std::string v0L = b.emit("mem.load", {mem, iq}, gjir::Type::Limb);
        std::string u = b.emit("bigint.from_limb", {uL}, gjir::Type::BigInt);
        std::string v0 = b.emit("bigint.from_limb", {v0L}, gjir::Type::BigInt);
        std::string prod = b.bigintMul(v0, bw);
        std::string v = b.bigintMod(prod, modC);
        std::string sum = b.bigintAdd(u, v);
        std::string a = b.bigintMod(sum, modC);
        std::string diff = b.bigintSub(u, v);
        std::string shifted = b.bigintAdd(diff, modC);
        std::string bval = b.bigintMod(shifted, modC);
        std::string aL = b.emit("limb.from_bigint", {a}, gjir::Type::Limb);
        std::string bL = b.emit("limb.from_bigint", {bval}, gjir::Type::Limb);
        (void)b.emit("mem.store", {mem, ip, aL}, gjir::Type::Limb);
        (void)b.emit("mem.store", {mem, iq, bL}, gjir::Type::Limb);
        std::string wlenC = b.bigintConst(std::to_string(wlen));
        std::string wprod = b.bigintMul(bw, wlenC);
        std::string wnext = b.bigintMod(wprod, modC);
        std::string jnext = b.emit("i64.add", {bj, oneI}, gjir::Type::I64);
        b.emitBr(jh, {bb, jnext, wnext});
    }    b.addBlock("done");
    std::string ridx = b.i64Const(retIndex);
    std::string outL = b.emit("mem.load", {mem, ridx}, gjir::Type::Limb);
    std::string outv = b.emit("bigint.from_limb", {outL}, gjir::Type::BigInt);
    if (p.inverse) {
        uint64_t invn = powMod((uint64_t)p.n, (uint64_t)(p.mod - 2), p.mod);
        std::string iv = b.bigintConst(std::to_string(invn));
        std::string mv = b.bigintMul(outv, iv);
        outv = b.bigintMod(mv, modC);
    }
    b.emitRet(outv);
    res.module = b.mod;
    res.ir = gjir::printModule(res.module);
    res.stages = stages;
    res.butterflies = stages * p.n / 2;
    res.irInstrCount = 0;
    for (const auto &blk : res.module.funcs[0].blocks) res.irInstrCount += (int)blk.insts.size();
    return res;
}

// ---------------- Generic formula template (AST -> IR) ----------------
struct FormulaNode {
    enum Kind { Const, Var, Add, Sub, Mul, Mod, PowMod, Gcd };
    Kind kind = Const;
    uint64_t value = 0;
    std::string var;
    std::vector<FormulaNode> args;
};

inline FormulaNode fconst(uint64_t v) { FormulaNode n; n.kind = FormulaNode::Const; n.value = v; return n; }
inline FormulaNode fvar(const std::string &name) { FormulaNode n; n.kind = FormulaNode::Var; n.var = name; return n; }
inline FormulaNode fadd(FormulaNode a, FormulaNode b) { FormulaNode n; n.kind = FormulaNode::Add; n.args = {a, b}; return n; }
inline FormulaNode fsub(FormulaNode a, FormulaNode b) { FormulaNode n; n.kind = FormulaNode::Sub; n.args = {a, b}; return n; }
inline FormulaNode fmul(FormulaNode a, FormulaNode b) { FormulaNode n; n.kind = FormulaNode::Mul; n.args = {a, b}; return n; }
inline FormulaNode fmod(FormulaNode a, FormulaNode b) { FormulaNode n; n.kind = FormulaNode::Mod; n.args = {a, b}; return n; }
inline FormulaNode fpowmod(FormulaNode a, FormulaNode e, FormulaNode m) { FormulaNode n; n.kind = FormulaNode::PowMod; n.args = {a, e, m}; return n; }
inline FormulaNode fgcd(FormulaNode a, FormulaNode b) { FormulaNode n; n.kind = FormulaNode::Gcd; n.args = {a, b}; return n; }

struct FormulaResult {
    gjir::Module module;
    std::string ir;
    int irInstrCount = 0;
};

inline std::string genFormulaNode(gjir::Builder &b, const FormulaNode &n,
                                  const std::vector<std::string> &params, Error &err) {
    auto bad = [&](const std::string &msg) { err.code = ErrorCode::BadInput; err.message = msg; return std::string(); };
    switch (n.kind) {
        case FormulaNode::Const:
            return b.bigintConst(std::to_string(n.value));
        case FormulaNode::Var:
            for (const auto &p : params) if (p == n.var) return "%" + n.var;
            return bad("formula: unknown variable '" + n.var + "'");
        case FormulaNode::Add: case FormulaNode::Sub: case FormulaNode::Mul:
        case FormulaNode::Mod: case FormulaNode::Gcd: {
            if (n.args.size() != 2) return bad("formula: binary op needs 2 args");
            std::string a = genFormulaNode(b, n.args[0], params, err); if (!err.ok()) return std::string();
            std::string c = genFormulaNode(b, n.args[1], params, err); if (!err.ok()) return std::string();
            if (n.kind == FormulaNode::Add) return b.bigintAdd(a, c);
            if (n.kind == FormulaNode::Sub) return b.bigintSub(a, c);
            if (n.kind == FormulaNode::Mul) return b.bigintMul(a, c);
            if (n.kind == FormulaNode::Mod) return b.bigintMod(a, c);
            return b.emit("bigint.gcd", {a, c}, gjir::Type::BigInt);
        }
        case FormulaNode::PowMod: {
            if (n.args.size() != 3) return bad("formula: powmod needs 3 args");
            std::string a = genFormulaNode(b, n.args[0], params, err); if (!err.ok()) return std::string();
            std::string e = genFormulaNode(b, n.args[1], params, err); if (!err.ok()) return std::string();
            std::string m = genFormulaNode(b, n.args[2], params, err); if (!err.ok()) return std::string();
            return b.bigintPowmod(a, e, m);
        }
    }
    return bad("formula: bad node kind");
}

// Generic formula template: params are runtime bigint arguments; root is the
// expression returned by @main. Supports const/var/add/sub/mul/mod/powmod/gcd.
inline FormulaResult generateFormula(const std::vector<std::string> &paramNames,
                                     const FormulaNode &root, Error &err) {
    FormulaResult res;
    err = Error{};
    gjir::Builder b("gjgen_formula");
    std::vector<gjir::Param> params;
    for (const auto &p : paramNames) { gjir::Param pr; pr.name = p; pr.type = gjir::Type::BigInt; params.push_back(pr); }
    b.beginFunction("main", params, gjir::Type::BigInt);
    b.addBlock("entry");
    std::string outv = genFormulaNode(b, root, paramNames, err);
    if (!err.ok()) return res;
    b.emitRet(outv);
    res.module = b.mod;
    res.ir = gjir::printModule(res.module);
    res.irInstrCount = (int)res.module.funcs[0].blocks[0].insts.size();
    return res;
}
} // namespace gjgen

#endif // GJ_GEN_H