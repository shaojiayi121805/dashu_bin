// GJ-DSL P4 runtime + x86-64 JIT for straight-line bigint functions.
// The runtime accepts runtime bigint arguments (including parameterized main),
// executes any DSL function, and compiles a straight-line native thunk on x86-64.
// Simple small-integer programs get a whole-program native u64 fast path that
// bypasses the C++ bigint helpers (including an inline modular-exponentiation
// loop for powmod); overflow/negative/multi-limb cases fall back to the
// helper-call loop. W^X is enforced via gjjit::ExecMem.
#ifndef GJ_DSL_RUNTIME_H
#define GJ_DSL_RUNTIME_H

#include "../v10/gj_dsl.h"
#include "../v10/gj_gjb.h"
#include "../jit/gj_jit.h"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace gjrt {

using BigInt = gjbin::BigInt;

// Explicit flat-frame limits. Register indices and packed FlatOp operands are
// 16-bit fields, so 65535 is the natural hard ceiling. These guards run before
// lowering and again at call time so oversized programs return a normal error
// instead of truncating or writing past the register frame.
inline constexpr size_t kMaxParams = 65535;
inline constexpr size_t kMaxRegisters = 65535;

enum class ExecMode { Interp, Jit, Auto };

struct RunOptions {
    ExecMode mode = ExecMode::Auto;
    bool forceCompileFail = false;
    size_t maxOps = 1000000;
};

struct RunResult {
    bool ok = false;
    bool usedJit = false;
    BigInt value;
    std::string error;
    size_t ops = 0;
    size_t codeBytes = 0;
};

namespace detail {

enum FlatKind : uint8_t {
    F_CONST = 1, F_MOV = 2, F_ADD = 3, F_SUB = 4,
    F_MUL = 5, F_NEG = 6, F_POWMOD = 7,
    F_ADDI = 8, F_SUBI = 9, F_MULI = 10, F_MULADD = 11
};

struct FlatOp {
    uint8_t op = 0;
    uint16_t dst = 0, a = 0, b = 0, c = 0;
    uint64_t imm = 0;
    uint64_t imm2 = 0;
};

struct FlatProgram {
    std::vector<FlatOp> ops;
    std::vector<BigInt> consts;
    uint16_t nregs = 0;
    uint16_t nargs = 0;
    uint16_t retReg = 0;
};

struct JitCtx {
    std::vector<BigInt> *regs = nullptr;
    const std::vector<BigInt> *consts = nullptr;
    // Reusable u64 slots for the whole-program scalar fast path; one slot per
    // flat register. Only allocated when a compiled program enables that path.
    uint64_t *scalars = nullptr;
    int failed = 0;
    char error[256] = {0};
};

inline void rt_fail(JitCtx *c, const char *msg) noexcept {
    if (!c->failed) {
        c->failed = 1;
        if (msg && msg[0]) std::snprintf(c->error, sizeof(c->error), "%s", msg);
        else std::snprintf(c->error, sizeof(c->error), "%s", "runtime bigint operation failed");
    }
}

inline void rt_const(JitCtx *c, uint64_t p) noexcept {
    if (c->failed) return;
    try {
        std::vector<BigInt> &r = *c->regs;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        r[dst] = (*c->consts)[a];
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}
inline void rt_mov(JitCtx *c, uint64_t p) noexcept {
    if (c->failed) return;
    try {
        std::vector<BigInt> &r = *c->regs;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        r[dst] = r[a];
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}
inline void rt_add(JitCtx *c, uint64_t p) noexcept {
    if (c->failed) return;
    try {
        std::vector<BigInt> &r = *c->regs;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        uint16_t b = (uint16_t)((p >> 32) & 0xffffu);
        gjbin::addTo(r[dst], r[a], r[b]);
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}
inline void rt_sub(JitCtx *c, uint64_t p) noexcept {
    if (c->failed) return;
    try {
        std::vector<BigInt> &r = *c->regs;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        uint16_t b = (uint16_t)((p >> 32) & 0xffffu);
        gjbin::subTo(r[dst], r[a], r[b]);
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}
inline void rt_mul(JitCtx *c, uint64_t p) noexcept {
    if (c->failed) return;
    try {
        std::vector<BigInt> &r = *c->regs;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        uint16_t b = (uint16_t)((p >> 32) & 0xffffu);
        gjbin::mulTo(r[dst], r[a], r[b]);
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}
inline void rt_neg(JitCtx *c, uint64_t p) noexcept {
    if (c->failed) return;
    try {
        std::vector<BigInt> &r = *c->regs;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        gjbin::negTo(r[dst], r[a]);
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}
inline void rt_setSmall(BigInt &o, uint64_t v) {
    if (v == 0) { o.d.clear(); o.neg = false; return; }
    if (o.d.size() == 1) o.d[0] = v;
    else { o.d.clear(); o.d.push_back(v); }
    o.neg = false;
}
inline void rt_muliaddSlow(JitCtx *c, uint64_t p, uint64_t mul, uint64_t add) noexcept {
    try {
        std::vector<BigInt> &r = *c->regs;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        BigInt t = gjbin::mulSmall(r[a], mul);
        t = gjbin::addSmall(t, add);
        r[dst] = std::move(t);
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}
inline void rt_muliadd(JitCtx *c, uint64_t p, uint64_t mul, uint64_t add) noexcept {
    if (c->failed) return;
    std::vector<BigInt> &r = *c->regs;
    uint16_t dst = (uint16_t)(p & 0xffffu);
    uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
    const BigInt &x = r[a];
    if (!x.neg && x.d.size() <= 1) {
        uint64_t xv = x.d.empty() ? 0ULL : x.d[0];
        unsigned __int128 v = (unsigned __int128)xv * mul + add;
        if ((v >> 64) == 0) {
            rt_setSmall(r[dst], (uint64_t)v);
            return;
        }
    }
    rt_muliaddSlow(c, p, mul, add);
}
inline void rt_powmod(JitCtx *c, uint64_t p) noexcept {
    if (c->failed) return;
    try {
        std::vector<BigInt> &r = *c->regs;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        uint16_t b = (uint16_t)((p >> 32) & 0xffffu);
        uint16_t m = (uint16_t)((p >> 48) & 0xffffu);
        gjbin::powModTo(r[dst], r[a], r[b], r[m]);
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}
// Fused big-constant powmod: operands come straight from the constant pool
// (packed as dst, idxBase, idxExp, idxMod; each 16 bits), skipping the three
// intermediate register copies for literal-only powmod such as rsa_like.
inline void rt_powmodConst(JitCtx *c, uint64_t p) noexcept {
    if (c->failed) return;
    try {
        std::vector<BigInt> &r = *c->regs;
        const std::vector<BigInt> &cs = *c->consts;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        uint16_t b = (uint16_t)((p >> 32) & 0xffffu);
        uint16_t m = (uint16_t)((p >> 48) & 0xffffu);
        gjbin::powModTo(r[dst], cs[a], cs[b], cs[m]);
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}
inline void rt_addi(JitCtx *c, uint64_t p, uint64_t imm) noexcept {
    if (c->failed) return;
    try {
        std::vector<BigInt> &r = *c->regs;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        const BigInt &x = r[a];
        if (!x.neg && x.d.size() <= 1) {
            uint64_t xv = x.d.empty() ? 0ULL : x.d[0];
            if (xv <= ~0ULL - imm) {
                rt_setSmall(r[dst], xv + imm);
                return;
            }
        }
        gjbin::addSmallTo(r[dst], r[a], imm);
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}
inline void rt_subi(JitCtx *c, uint64_t p, uint64_t imm) noexcept {
    if (c->failed) return;
    try {
        std::vector<BigInt> &r = *c->regs;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        gjbin::subSmallTo(r[dst], r[a], imm);
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}
inline void rt_muli(JitCtx *c, uint64_t p, uint64_t imm) noexcept {
    if (c->failed) return;
    try {
        std::vector<BigInt> &r = *c->regs;
        uint16_t dst = (uint16_t)(p & 0xffffu);
        uint16_t a = (uint16_t)((p >> 16) & 0xffffu);
        const BigInt &x = r[a];
        if (!x.neg && x.d.size() <= 1) {
            uint64_t xv = x.d.empty() ? 0ULL : x.d[0];
            unsigned __int128 v = (unsigned __int128)xv * imm;
            if ((v >> 64) == 0) {
                rt_setSmall(r[dst], (uint64_t)v);
                return;
            }
        }
        gjbin::mulSmallTo(r[dst], r[a], imm);
    } catch (const std::exception &e) { rt_fail(c, e.what()); }
      catch (...) { rt_fail(c, "unknown exception"); }
}

inline uint64_t packOp(uint16_t dst, uint16_t a = 0, uint16_t b = 0, uint16_t c = 0) {
    return (uint64_t)dst | ((uint64_t)a << 16) | ((uint64_t)b << 32) | ((uint64_t)c << 48);
}

// Flat straight-line lowering. User calls are statically inlined (acyclic,
// enforced by gjdsl::checkProgram), matching DSv1 semantics exactly.
class FlatLowerer {
public:
    FlatLowerer(const gjdsl::Program &prog, std::map<std::string, const gjdsl::Func *> &funcs,
                FlatProgram &out, std::string &err)
        : funcs_(funcs), out_(out), err_(err) {}

    bool lower(const gjdsl::Func &f) {
        if (f.params.size() > kMaxParams) {
            err_ = "too many parameters (max " + std::to_string(kMaxParams) + ")";
            return false;
        }
        out_.nargs = (uint16_t)f.params.size();
        out_.nregs = out_.nargs;
        std::map<std::string, uint16_t> env;
        for (size_t i = 0; i < f.params.size(); i++) env[f.params[i].first] = (uint16_t)i;
        uint16_t ret = 0;
        if (!lowerBody(f, env, 0, ret)) return false;
        out_.retReg = ret;
        return true;
    }

private:
    uint16_t newReg() {
        if ((size_t)out_.nregs >= kMaxRegisters) {
            regErr_ = true;
            err_ = "register limit exceeded (max " + std::to_string(kMaxRegisters) + ")";
            return 0;
        }
        return out_.nregs++;
    }
    bool emit(uint8_t op, uint16_t dst, uint16_t a = 0, uint16_t b = 0, uint16_t c = 0) {
        if (out_.ops.size() >= (size_t)gjdsl::kMaxIrInstructions) {
            err_ = "inlining expansion limit exceeded";
            return false;
        }
        FlatOp fo;
        fo.op = op; fo.dst = dst; fo.a = a; fo.b = b; fo.c = c;
        out_.ops.push_back(fo);
        return true;
    }
    bool lowerBody(const gjdsl::Func &f, const std::map<std::string, uint16_t> &argEnv,
                   int depth, uint16_t &ret) {
        std::map<std::string, uint16_t> env = argEnv;
        for (const auto &st : f.body) {
            if (st.kind == gjdsl::Stmt::Let) {
                uint16_t r = 0;
                if (!lowerExpr(*st.expr, env, depth, r)) return false;
                env[st.name] = r;
            } else {
                return lowerExpr(*st.expr, env, depth, ret);
            }
        }
        err_ = "internal lowering error: function has no return";
        return false;
    }
    bool lowerExpr(const gjdsl::Expr &e, const std::map<std::string, uint16_t> &env,
                   int depth, uint16_t &out) {
        switch (e.kind) {
            case gjdsl::Expr::Num: {
                uint16_t r = newReg();
                if (regErr_) return false;
                try {
                    out_.consts.emplace_back(e.text);
                } catch (...) {
                    err_ = "bad bigint literal '" + e.text + "'";
                    return false;
                }
                if (!emit(F_CONST, r, (uint16_t)(out_.consts.size() - 1))) return false;
                out = r;
                return true;
            }
            case gjdsl::Expr::Var: {
                auto it = env.find(e.text);
                if (it == env.end()) { err_ = "unbound variable '" + e.text + "'"; return false; }
                out = it->second;
                return true;
            }
            case gjdsl::Expr::Neg: {
                uint16_t a = 0;
                if (!lowerExpr(*e.args[0], env, depth, a)) return false;
                uint16_t r = newReg();
                if (regErr_) return false;
                if (!emit(F_NEG, r, a)) return false;
                out = r;
                return true;
            }
            case gjdsl::Expr::Bin: {
                uint16_t a = 0, b = 0;
                if (!lowerExpr(*e.args[0], env, depth, a)) return false;
                if (!lowerExpr(*e.args[1], env, depth, b)) return false;
                uint8_t op = e.op == '+' ? F_ADD : (e.op == '-' ? F_SUB : F_MUL);
                uint16_t r = newReg();
                if (regErr_) return false;
                if (!emit(op, r, a, b)) return false;
                out = r;
                return true;
            }
            case gjdsl::Expr::Call: {
                std::vector<uint16_t> av;
                for (const auto &arg : e.args) {
                    uint16_t r = 0;
                    if (!lowerExpr(*arg, env, depth, r)) return false;
                    av.push_back(r);
                }
                if (gjdsl::isBuiltinName(e.text)) {
                    uint16_t r = newReg();
                    if (regErr_) return false;
                    if (e.text == "powmod") {
                        if (!emit(F_POWMOD, r, av[0], av[1], av[2])) return false;
                    } else {
                        uint8_t op = e.text == "add" ? F_ADD : (e.text == "sub" ? F_SUB : F_MUL);
                        if (!emit(op, r, av[0], av[1])) return false;
                    }
                    out = r;
                    return true;
                }
                auto it = funcs_.find(e.text);
                if (it == funcs_.end()) { err_ = "undefined function '" + e.text + "'"; return false; }
                if (depth + 1 > gjdsl::kMaxCallDepth) {
                    err_ = "call nesting depth limit exceeded";
                    return false;
                }
                const gjdsl::Func *callee = it->second;
                std::map<std::string, uint16_t> calleeEnv;
                for (size_t i = 0; i < callee->params.size(); i++)
                    calleeEnv[callee->params[i].first] = av[i];
                return lowerBody(*callee, calleeEnv, depth + 1, out);
            }
        }
        err_ = "unknown expression kind";
        return false;
    }

    std::map<std::string, const gjdsl::Func *> &funcs_;
    FlatProgram &out_;
    std::string &err_;
    bool regErr_ = false;
};

// Straight-line peephole: propagate small constant literals into immediate
// helpers, fold constant-only arithmetic, then drop dead literal loads.
inline void optimizeFlat(FlatProgram &fp) {
    const size_t n = fp.ops.size();
    std::vector<BigInt> cval(fp.nregs);
    std::vector<uint8_t> isc(fp.nregs, 0);
    auto fitU64 = [](const BigInt &v, uint64_t &out) -> bool {
        if (v.neg || v.d.size() > 1) return false;
        out = v.d.empty() ? 0ULL : v.d[0];
        return true;
    };
    for (size_t i = 0; i < n; i++) {
        FlatOp &op = fp.ops[i];
        uint16_t dst = op.dst;
        bool hasDst = dst < isc.size();
        auto clearDst = [&]() { if (hasDst) isc[dst] = 0; };
        if (op.op == F_CONST) {
            if (op.a < fp.consts.size() && hasDst) {
                cval[dst] = fp.consts[op.a];
                isc[dst] = 1;
            }
            continue;
        }
        if (op.op == F_MOV) {
            if (op.a < isc.size() && isc[op.a] && hasDst) {
                cval[dst] = cval[op.a];
                isc[dst] = 1;
            } else clearDst();
            continue;
        }
        if (op.op == F_ADD || op.op == F_SUB || op.op == F_MUL) {
            bool ca = op.a < isc.size() && isc[op.a];
            bool cb = op.b < isc.size() && isc[op.b];
            uint8_t kind = op.op;
            if (ca && cb) {
                BigInt v;
                try {
                    if (kind == F_ADD) v = gjbin::add(cval[op.a], cval[op.b]);
                    else if (kind == F_SUB) v = gjbin::sub(cval[op.a], cval[op.b]);
                    else v = gjbin::mul(cval[op.a], cval[op.b]);
                } catch (...) { clearDst(); continue; }
                if (fp.consts.size() < 65535 && hasDst) {
                    fp.consts.push_back(v);
                    uint16_t ci = (uint16_t)(fp.consts.size() - 1);
                    op.op = F_CONST; op.a = ci; op.b = 0; op.c = 0; op.imm = 0;
                    cval[dst] = v; isc[dst] = 1;
                } else clearDst();
                continue;
            }
            uint64_t imm = 0;
            if ((kind == F_ADD || kind == F_MUL) && ca && !cb && fitU64(cval[op.a], imm)) {
                op.op = (kind == F_ADD) ? F_ADDI : F_MULI;
                op.a = op.b; op.b = 0; op.imm = imm;
                clearDst();
                continue;
            }
            if ((kind == F_ADD || kind == F_MUL) && cb && fitU64(cval[op.b], imm)) {
                op.op = (kind == F_ADD) ? F_ADDI : F_MULI;
                op.b = 0; op.imm = imm;
                clearDst();
                continue;
            }
            if (kind == F_SUB && cb && fitU64(cval[op.b], imm)) {
                op.op = F_SUBI;
                op.b = 0; op.imm = imm;
                clearDst();
                continue;
            }
            clearDst();
            continue;
        }
        clearDst();
    }
    // Drop literal loads / moves whose result is never read.
    std::vector<uint8_t> used(fp.nregs, 0);
    if (fp.retReg < used.size()) used[fp.retReg] = 1;
    for (const FlatOp &op : fp.ops) {
        if (op.op == F_CONST) continue;
        if (op.op == F_MOV || op.op == F_NEG || op.op == F_ADDI ||
            op.op == F_SUBI || op.op == F_MULI) {
            if (op.a < used.size()) used[op.a] = 1;
            continue;
        }
        if (op.a < used.size()) used[op.a] = 1;
        if (op.b < used.size()) used[op.b] = 1;
        if (op.c < used.size()) used[op.c] = 1;
    }
    std::vector<FlatOp> keep;
    keep.reserve(fp.ops.size());
    for (const FlatOp &op : fp.ops) {
        if ((op.op == F_CONST || op.op == F_MOV) &&
            (op.dst >= used.size() || !used[op.dst])) continue;
        keep.push_back(op);
    }
    fp.ops.swap(keep);
    // Fuse (tmp = a * imm) followed by (dst = tmp + imm2) when tmp is dead
    // after that single use: one flattened op instead of two (native scalar
    // path can inline it; helper path calls rt_muliadd once).
    std::vector<uint32_t> uses2(fp.nregs, 0);
    if (fp.retReg < uses2.size()) uses2[fp.retReg]++;
    for (const FlatOp &op : fp.ops) {
        if (op.op == F_CONST) continue;
        if (op.a < uses2.size()) uses2[op.a]++;
        if (op.b < uses2.size()) uses2[op.b]++;
        if (op.c < uses2.size()) uses2[op.c]++;
    }
    std::vector<FlatOp> fused;
    fused.reserve(fp.ops.size());
    for (size_t i = 0; i < fp.ops.size();) {
        if (i + 1 < fp.ops.size() && fp.ops[i].op == F_MULI &&
            fp.ops[i + 1].op == F_ADDI && fp.ops[i + 1].a == fp.ops[i].dst &&
            fp.ops[i].dst != fp.ops[i + 1].dst && fp.ops[i].dst < uses2.size() &&
            uses2[fp.ops[i].dst] == 1) {
            FlatOp f = fp.ops[i];
            f.op = F_MULADD;
            f.dst = fp.ops[i + 1].dst;
            f.imm2 = fp.ops[i + 1].imm;
            fused.push_back(f);
            i += 2;
            continue;
        }
        fused.push_back(fp.ops[i]);
        i++;
    }
    fp.ops.swap(fused);
}

#if defined(__x86_64__) || defined(_M_X64)
// Probe the concrete BigInt layout used by the emitted scalar path: 32-byte
// BigInt with a 24-byte libstdc++ 3-pointer vector (GjVec; its GjAlloc is
// stateless/empty) followed by neg at byte 24. This fast path is intentionally
// enabled only for libstdc++ non-debug builds: _GLIBCXX_DEBUG / non-libstdc++
// STL return false here. On any mismatch the JIT skips the scalar path and
// uses the classic helper loop.
inline bool nativeSmallLayoutOk() {
    static const bool ok = []() -> bool {
#if !defined(__GLIBCXX__) || defined(_GLIBCXX_DEBUG) || defined(_GLIBCXX_DEBUG_PEDANTIC)
        return false;
#else
        // The native scalar path relies on libstdc++'s 3-pointer vector (24 B)
        // followed by BigInt::neg at byte 24. Disable it if the ABI differs.
        using Vec = decltype(BigInt::d);
        if (!std::is_empty<Vec::allocator_type>::value) return false;
        if (sizeof(Vec) != 24) return false;
        if (sizeof(BigInt) != 32) return false;
        BigInt one(0x1122334455667788ULL);
        const uint64_t *w = reinterpret_cast<const uint64_t *>(&one);
        uintptr_t start = (uintptr_t)w[0], finish = (uintptr_t)w[1];
        if (!start || finish != start + sizeof(uint64_t)) return false;
        if (*reinterpret_cast<const uint64_t *>(start) != 0x1122334455667788ULL) return false;
        const unsigned char *raw = reinterpret_cast<const unsigned char *>(&one);
        if (raw[24] != 0) return false;
        BigInt neg(-5);
        const unsigned char *nraw = reinterpret_cast<const unsigned char *>(&neg);
        if (nraw[24] == 0) return false;
        BigInt cap;
        cap.d.reserve(4);
        const uint64_t *cw = reinterpret_cast<const uint64_t *>(&cap);
        if (!cw[0] || cw[1] != cw[0] || cw[2] != cw[0] + 4 * sizeof(uint64_t)) return false;
        return true;
#endif
    }();
    return ok;
}

// Copy a BigInt into an already-populated destination without going through
// std::vector::operator= (which is branchy for the 1-2 limb hot case). Returns
// false when the source does not fit the destination's current capacity or
// the layout probe failed; callers then fall back to normal assignment.
inline bool assignBigIntFast(BigInt &dst, const BigInt &src) {
    if (&dst == &src) return true;
    if (!nativeSmallLayoutOk()) return false;
    const uint64_t *sw = reinterpret_cast<const uint64_t *>(&src);
    const unsigned char *sraw = reinterpret_cast<const unsigned char *>(&src);
    uintptr_t sstart = sw[0], sfinish = sw[1];
    size_t n = (size_t)((sfinish - sstart) >> 3);
    if (n > 2) return false;
    uint64_t *dw = reinterpret_cast<uint64_t *>(&dst);
    uintptr_t dstart = dw[0], dend = dw[2];
    size_t dcap = dstart ? (size_t)((dend - dstart) >> 3) : 0;
    if (n > dcap) return false;
    if (n == 1) {
        *reinterpret_cast<uint64_t *>(dstart) = *reinterpret_cast<const uint64_t *>(sstart);
    } else if (n == 2) {
        uint64_t *dp = reinterpret_cast<uint64_t *>(dstart);
        const uint64_t *sp = reinterpret_cast<const uint64_t *>(sstart);
        dp[0] = sp[0];
        dp[1] = sp[1];
    }
    dw[1] = dstart + n * sizeof(uint64_t);
    reinterpret_cast<unsigned char *>(&dst)[24] = sraw[24];
    return true;
}

inline bool scalarFitsU64(const BigInt &v, uint64_t &out) {
    if (v.neg || v.d.size() > 1) return false;
    out = v.d.empty() ? 0ULL : v.d[0];
    return true;
}

// Conservative eligibility check for the whole-program u64 scalar fast path.
// Any unsupported op (only NEG is excluded), big literal, oversized frame or
// non-small constant keeps the classic helper-call JIT; limits bound
// code/slot size. F_POWMOD is allowed when base/exp/mod are proven u64 slots;
// mod==0 falls back to the helper so its exact error text is preserved.
inline bool scalarizableProgram(const FlatProgram &fp) {
    if (fp.ops.empty() || fp.ops.size() > 8192 || fp.nargs > 16 || fp.nregs > 8192)
        return false;
    if (fp.retReg >= fp.nregs) return false;
    std::vector<uint8_t> ok(fp.nregs, 0);
    for (size_t i = 0; i < fp.nargs && i < ok.size(); i++) ok[i] = 1;
    for (const FlatOp &op : fp.ops) {
        if (op.dst >= fp.nregs) return false;
        uint64_t dummy = 0;
        switch (op.op) {
            case F_CONST:
                if (op.a >= fp.consts.size() || !scalarFitsU64(fp.consts[op.a], dummy))
                    return false;
                ok[op.dst] = 1;
                break;
            case F_MOV:
                if (op.a >= fp.nregs || !ok[op.a]) return false;
                ok[op.dst] = 1;
                break;
            case F_ADDI: case F_SUBI: case F_MULI: case F_MULADD:
                if (op.a >= fp.nregs || !ok[op.a]) return false;
                ok[op.dst] = 1;
                break;
            case F_ADD: case F_SUB: case F_MUL:
                if (op.a >= fp.nregs || op.b >= fp.nregs || !ok[op.a] || !ok[op.b])
                    return false;
                ok[op.dst] = 1;
                break;
            case F_POWMOD:
                if (op.a >= fp.nregs || op.b >= fp.nregs || op.c >= fp.nregs ||
                    !ok[op.a] || !ok[op.b] || !ok[op.c])
                    return false;
                ok[op.dst] = 1;
                break;
            default:
                return false;
        }
    }
    return ok[fp.retReg] != 0;
}

using gjjit::x64::Code;

inline void emitTest64(Code &c, int a, int b) {
    c.rex(true, b, 0, a);
    c.emit8(0x85);
    c.modrm(3, b, a);
}
inline void emitCmpByteMemImm(Code &c, int base, int disp, uint8_t imm) {
    c.rex(false, 0, 0, base);
    c.emit8(0x80);
    c.modrmMem(7, base, disp);
    c.emit8(imm);
}
inline void emitMovByteMemImm(Code &c, int base, int disp, uint8_t imm) {
    c.rex(false, 0, 0, base);
    c.emit8(0xC6);
    c.modrmMem(0, base, disp);
    c.emit8(imm);
}

// Emit the straight-line x86-64 thunk. If the program is eligible, the first
// block is a whole-program native u64 fast path (arguments checked small/
// non-negative at entry, operations inlined with overflow/negative guards);
// any guard failure jumps to the helper-call loop emitted after it, starting
// from op 0. Ineligible programs emit only the helper-call loop, preserving
// the original code shape.
inline bool emitNative(const FlatProgram &fp, gjjit::ExecMem &mem, void *&fnOut,
                       size_t &codeBytes, std::string &err, bool *hasScalarOut = nullptr) {
    using namespace gjjit::x64;
    Code c;
    const bool useScalar = nativeSmallLayoutOk() && scalarizableProgram(fp);
    if (hasScalarOut) *hasScalarOut = useScalar;
    c.push64(R12);
    if (useScalar) { c.push64(R13); c.push64(R14); }
#ifdef _WIN32
    c.add_r_imm8(RSP, -32); // Win64 shadow space, keeps 16-byte alignment
#endif
    c.mov_rr64(R12, argReg(0)); // R12 = ctx
    int slowLabel = c.newLabel();
    if (useScalar) {
        // R13 = &regs[0], R14 = scalar fast-path values (one u64 per register).
        c.mov_rm64(R13, R12, (int)offsetof(JitCtx, regs));
        c.mov_rm64(R13, R13, 0);
        c.mov_rm64(R14, R12, (int)offsetof(JitCtx, scalars));
        // Every argument must be a non-negative 0/1-limb BigInt at entry.
        for (uint16_t i = 0; i < fp.nargs; i++) {
            c.lea_rr64(RAX, R13, (int)i * (int)sizeof(BigInt));
            emitCmpByteMemImm(c, RAX, 24, 0);
            c.jcc(JNE, slowLabel);
            c.mov_rm64(RCX, RAX, 0);
            c.mov_rm64(RDX, RAX, 8);
            c.sub_rr64(RDX, RCX);
            c.mov_ri64(R10, 8);
            c.cmp_rr64(RDX, R10);
            c.jcc(JA, slowLabel);
            c.xor_rr32(R9, R9);
            c.cmp_rr64(RDX, R10);
            int noLimb = c.newLabel();
            c.jcc(JB, noLimb);
            c.mov_rm64(R9, RCX, 0);
            c.bind(noLimb);
            c.mov_mr64(R14, (int)i * 8, R9);
        }
        // Whole-program scalar block: no BigInt helper calls on the fast path.
        // Any overflow / negative intermediate / non-small layout goes back to
        // the full BigInt helper loop from op 0 (arguments are still untouched).
        for (const FlatOp &op : fp.ops) {
            const int doff = (int)op.dst * 8;
            switch (op.op) {
                case F_CONST: {
                    uint64_t v = 0;
                    scalarFitsU64(fp.consts[op.a], v);
                    c.mov_ri64(R10, v);
                    c.mov_mr64(R14, doff, R10);
                    break;
                }
                case F_MOV:
                    c.mov_rm64(RAX, R14, (int)op.a * 8);
                    c.mov_mr64(R14, doff, RAX);
                    break;
                case F_ADDI:
                    c.mov_rm64(RAX, R14, (int)op.a * 8);
                    c.mov_ri64(RCX, op.imm);
                    c.add_rr64(RAX, RCX);
                    c.jcc(JB, slowLabel);
                    c.mov_mr64(R14, doff, RAX);
                    break;
                case F_SUBI:
                    c.mov_rm64(RAX, R14, (int)op.a * 8);
                    c.mov_ri64(RCX, op.imm);
                    c.cmp_rr64(RAX, RCX);
                    c.jcc(JB, slowLabel);
                    c.sub_rr64(RAX, RCX);
                    c.mov_mr64(R14, doff, RAX);
                    break;
                case F_MULI:
                    c.mov_rm64(RAX, R14, (int)op.a * 8);
                    c.mov_ri64(RCX, op.imm);
                    c.mul_rr64(RCX);
                    emitTest64(c, RDX, RDX);
                    c.jcc(JNE, slowLabel);
                    c.mov_mr64(R14, doff, RAX);
                    break;
                case F_MULADD:
                    c.mov_rm64(RAX, R14, (int)op.a * 8);
                    c.mov_ri64(RCX, op.imm);
                    c.mul_rr64(RCX);
                    c.mov_ri64(RCX, op.imm2);
                    c.add_rr64(RAX, RCX);
                    c.adc_r_imm8(RDX, 0);
                    c.jcc(JB, slowLabel);
                    emitTest64(c, RDX, RDX);
                    c.jcc(JNE, slowLabel);
                    c.mov_mr64(R14, doff, RAX);
                    break;
                case F_ADD:
                    c.mov_rm64(RAX, R14, (int)op.a * 8);
                    c.mov_rm64(RCX, R14, (int)op.b * 8);
                    c.add_rr64(RAX, RCX);
                    c.jcc(JB, slowLabel);
                    c.mov_mr64(R14, doff, RAX);
                    break;
                case F_SUB:
                    c.mov_rm64(RAX, R14, (int)op.a * 8);
                    c.mov_rm64(RCX, R14, (int)op.b * 8);
                    c.cmp_rr64(RAX, RCX);
                    c.jcc(JB, slowLabel);
                    c.sub_rr64(RAX, RCX);
                    c.mov_mr64(R14, doff, RAX);
                    break;
                case F_MUL:
                    c.mov_rm64(RAX, R14, (int)op.a * 8);
                    c.mov_rm64(RCX, R14, (int)op.b * 8);
                    c.mul_rr64(RCX);
                    emitTest64(c, RDX, RDX);
                    c.jcc(JNE, slowLabel);
                    c.mov_mr64(R14, doff, RAX);
                    break;
                case F_POWMOD: {
                    // R8=base, R9=exp, R10=mod, R11=result. All are u64
                    // scalars; mod==0 falls back so the helper reports the
                    // exact modulus-is-zero error. mulmod is 128-bit
                    // RDX:RAX / mod, valid because both factors are < mod.
                    c.mov_rm64(R8, R14, (int)op.a * 8);
                    c.mov_rm64(R9, R14, (int)op.b * 8);
                    c.mov_rm64(R10, R14, (int)op.c * 8);
                    emitTest64(c, R10, R10);
                    c.jcc(JE, slowLabel);
                    int modOk = c.newLabel();
                    int powLoop = c.newLabel();
                    int powEnd = c.newLabel();
                    c.mov_ri64(RAX, 1);
                    c.cmp_rr64(R10, RAX);
                    c.jcc(JNE, modOk);
                    c.xor_rr32(R11, R11); // mod == 1 => 0
                    c.jmp(powEnd);
                    c.bind(modOk);
                    c.mov_rr64(RAX, R8);
                    c.xor_rr32(RDX, RDX);
                    c.div_rr64(R10);
                    c.mov_rr64(R8, RDX);  // base %= mod
                    c.mov_ri64(R11, 1);   // result = 1
                    c.bind(powLoop);
                    emitTest64(c, R9, R9);
                    c.jcc(JE, powEnd);
                    c.bt_ri64(R9, 0);
                    int skipMul = c.newLabel();
                    c.jcc(JAE, skipMul);
                    c.mov_rr64(RAX, R11);
                    c.mul_rr64(R8);
                    c.div_rr64(R10);
                    c.mov_rr64(R11, RDX);
                    c.bind(skipMul);
                    c.shr_ri8(R9, 1);
                    emitTest64(c, R9, R9);
                    c.jcc(JE, powEnd);
                    c.mov_rr64(RAX, R8);
                    c.mul_rr64(R8);
                    c.div_rr64(R10);
                    c.mov_rr64(R8, RDX);
                    c.jmp(powLoop);
                    c.bind(powEnd);
                    c.mov_mr64(R14, doff, R11);
                    break;
                }
                default:
                    break;
            }
        }
        // Store the returned scalar into retReg's BigInt and reuse common epilogue.
        c.mov_rm64(RAX, R14, (int)fp.retReg * 8);
        c.lea_rr64(RCX, R13, (int)fp.retReg * (int)sizeof(BigInt));
        c.mov_rm64(R8, RCX, 0);   // d._M_start (non-null => capacity >= 1)
        c.mov_rm64(R9, RCX, 8);   // d._M_finish
        emitTest64(c, RAX, RAX);
        int retZero = c.newLabel(), retNegSet = c.newLabel();
        c.jcc(JE, retZero);
        emitTest64(c, R8, R8);
        c.jcc(JE, slowLabel);     // empty vector with no storage: fall back to alloc
        c.lea_rr64(R10, R8, 8);
        c.mov_mr64(RCX, 8, R10);  // finish = start + 1 limb (reuse capacity)
        c.mov_mr64(R8, 0, RAX);
        c.jmp(retNegSet);
        c.bind(retZero);
        c.cmp_rr64(R9, R8);
        int retZeroDone = c.newLabel();
        c.jcc(JE, retZeroDone);
        c.mov_mr64(RCX, 8, R8);   // zero: clear to size 0
        c.bind(retZeroDone);
        c.bind(retNegSet);
        emitMovByteMemImm(c, RCX, 24, 0);
        int doneLabel = c.newLabel();
        c.jmp(doneLabel);
        c.bind(slowLabel);
        // Slow path is emitted below; jump target for scalar success is after it.
        // (doneLabel is bound after the helper loop below.)
        // fall through to helper loop
        // Literal-only powmod fusion: if base/exp/mod are F_CONST results used
        // solely by this F_POWMOD, skip the three const copies and call the
        // const-pool helper directly.
        std::vector<int> constDef(fp.nregs, -1), useCnt(fp.nregs, 0);
        for (size_t i = 0; i < fp.ops.size(); i++) {
            const FlatOp &o = fp.ops[i];
            if (o.op == F_CONST) { if (o.dst < fp.nregs) constDef[o.dst] = (int)i; continue; }
            auto use = [&](uint16_t r) { if (r < fp.nregs) useCnt[r]++; };
            switch (o.op) {
                case F_MOV: case F_ADDI: case F_SUBI: case F_MULI: case F_MULADD: case F_NEG:
                    use(o.a); break;
                case F_ADD: case F_SUB: case F_MUL: use(o.a); use(o.b); break;
                case F_POWMOD: use(o.a); use(o.b); use(o.c); break;
                default: break;
            }
        }
        std::vector<uint64_t> constPow(fp.ops.size(), ~0ULL);
        std::vector<uint8_t> skipOp(fp.ops.size(), 0);
        for (size_t i = 0; i < fp.ops.size(); i++) {
            const FlatOp &o = fp.ops[i];
            if (o.op != F_POWMOD) continue;
            if (o.dst >= fp.nregs || o.a >= fp.nregs || o.b >= fp.nregs || o.c >= fp.nregs) continue;
            int da = constDef[o.a], db = constDef[o.b], dc = constDef[o.c];
            if (da < 0 || db < 0 || dc < 0) continue;
            if (o.dst == o.a || o.dst == o.b || o.dst == o.c) continue;
            int oa = 1 + (o.b == o.a ? 1 : 0) + (o.c == o.a ? 1 : 0);
            int ob = (o.b == o.a ? 0 : 1) + (o.c == o.b ? 1 : 0);
            int oc = (o.c == o.a || o.c == o.b) ? 0 : 1;
            if (useCnt[o.a] != oa) continue;
            if (o.b != o.a && useCnt[o.b] != ob) continue;
            if (o.c != o.a && o.c != o.b && useCnt[o.c] != oc) continue;
            if (skipOp[(size_t)da] || skipOp[(size_t)db] || skipOp[(size_t)dc]) continue;
            skipOp[(size_t)da] = skipOp[(size_t)db] = skipOp[(size_t)dc] = 1;
            uint64_t pk = (uint64_t)o.dst | ((uint64_t)fp.ops[(size_t)da].a << 16) |
                          ((uint64_t)fp.ops[(size_t)db].a << 32) | ((uint64_t)fp.ops[(size_t)dc].a << 48);
            constPow[i] = pk;
        }
        for (size_t i = 0; i < fp.ops.size(); i++) {
            if (skipOp[i]) continue;
            if (constPow[i] != ~0ULL) {
                c.mov_rr64(argReg(0), R12);
                c.mov_ri64(argReg(1), constPow[i]);
                c.mov_ri64(RAX, (uint64_t)(uintptr_t)&rt_powmodConst);
                c.emit8(0xFF); c.emit8(0xD0);
                continue;
            }
            const FlatOp &op = fp.ops[i];
            void *helper = nullptr;
            bool hasImm = false, hasImm2 = false;
            switch (op.op) {
                case F_CONST: helper = (void *)&rt_const; break;
                case F_MOV: helper = (void *)&rt_mov; break;
                case F_ADD: helper = (void *)&rt_add; break;
                case F_SUB: helper = (void *)&rt_sub; break;
                case F_MUL: helper = (void *)&rt_mul; break;
                case F_NEG: helper = (void *)&rt_neg; break;
                case F_POWMOD: helper = (void *)&rt_powmod; break;
                case F_ADDI: helper = (void *)&rt_addi; hasImm = true; break;
                case F_SUBI: helper = (void *)&rt_subi; hasImm = true; break;
                case F_MULI: helper = (void *)&rt_muli; hasImm = true; break;
                case F_MULADD: helper = (void *)&rt_muliadd; hasImm = true; hasImm2 = true; break;
                default: err = "unknown flat op"; return false;
            }
            c.mov_rr64(argReg(0), R12);
            c.mov_ri64(argReg(1), packOp(op.dst, op.a, op.b, op.c));
            if (hasImm) c.mov_ri64(argReg(2), op.imm);
            if (hasImm2) c.mov_ri64(argReg(3), op.imm2);
            c.mov_ri64(RAX, (uint64_t)(uintptr_t)helper);
            c.emit8(0xFF);
            c.emit8(0xD0); // call rax
        }
        c.bind(doneLabel);
    } else {
        std::vector<int> constDef(fp.nregs, -1), useCnt(fp.nregs, 0);
        for (size_t i = 0; i < fp.ops.size(); i++) {
            const FlatOp &o = fp.ops[i];
            if (o.op == F_CONST) { if (o.dst < fp.nregs) constDef[o.dst] = (int)i; continue; }
            auto use = [&](uint16_t r) { if (r < fp.nregs) useCnt[r]++; };
            switch (o.op) {
                case F_MOV: case F_ADDI: case F_SUBI: case F_MULI: case F_MULADD: case F_NEG:
                    use(o.a); break;
                case F_ADD: case F_SUB: case F_MUL: use(o.a); use(o.b); break;
                case F_POWMOD: use(o.a); use(o.b); use(o.c); break;
                default: break;
            }
        }
        std::vector<uint64_t> constPow(fp.ops.size(), ~0ULL);
        std::vector<uint8_t> skipOp(fp.ops.size(), 0);
        for (size_t i = 0; i < fp.ops.size(); i++) {
            const FlatOp &o = fp.ops[i];
            if (o.op != F_POWMOD) continue;
            if (o.dst >= fp.nregs || o.a >= fp.nregs || o.b >= fp.nregs || o.c >= fp.nregs) continue;
            int da = constDef[o.a], db = constDef[o.b], dc = constDef[o.c];
            if (da < 0 || db < 0 || dc < 0) continue;
            if (o.dst == o.a || o.dst == o.b || o.dst == o.c) continue;
            int oa = 1 + (o.b == o.a ? 1 : 0) + (o.c == o.a ? 1 : 0);
            int ob = (o.b == o.a ? 0 : 1) + (o.c == o.b ? 1 : 0);
            int oc = (o.c == o.a || o.c == o.b) ? 0 : 1;
            if (useCnt[o.a] != oa) continue;
            if (o.b != o.a && useCnt[o.b] != ob) continue;
            if (o.c != o.a && o.c != o.b && useCnt[o.c] != oc) continue;
            if (skipOp[(size_t)da] || skipOp[(size_t)db] || skipOp[(size_t)dc]) continue;
            skipOp[(size_t)da] = skipOp[(size_t)db] = skipOp[(size_t)dc] = 1;
            uint64_t pk = (uint64_t)o.dst | ((uint64_t)fp.ops[(size_t)da].a << 16) |
                          ((uint64_t)fp.ops[(size_t)db].a << 32) | ((uint64_t)fp.ops[(size_t)dc].a << 48);
            constPow[i] = pk;
        }
        for (size_t i = 0; i < fp.ops.size(); i++) {
            if (skipOp[i]) continue;
            if (constPow[i] != ~0ULL) {
                c.mov_rr64(argReg(0), R12);
                c.mov_ri64(argReg(1), constPow[i]);
                c.mov_ri64(RAX, (uint64_t)(uintptr_t)&rt_powmodConst);
                c.emit8(0xFF); c.emit8(0xD0);
                continue;
            }
            const FlatOp &op = fp.ops[i];
            void *helper = nullptr;
            bool hasImm = false, hasImm2 = false;
            switch (op.op) {
                case F_CONST: helper = (void *)&rt_const; break;
                case F_MOV: helper = (void *)&rt_mov; break;
                case F_ADD: helper = (void *)&rt_add; break;
                case F_SUB: helper = (void *)&rt_sub; break;
                case F_MUL: helper = (void *)&rt_mul; break;
                case F_NEG: helper = (void *)&rt_neg; break;
                case F_POWMOD: helper = (void *)&rt_powmod; break;
                case F_ADDI: helper = (void *)&rt_addi; hasImm = true; break;
                case F_SUBI: helper = (void *)&rt_subi; hasImm = true; break;
                case F_MULI: helper = (void *)&rt_muli; hasImm = true; break;
                case F_MULADD: helper = (void *)&rt_muliadd; hasImm = true; hasImm2 = true; break;
                default: err = "unknown flat op"; return false;
            }
            c.mov_rr64(argReg(0), R12);
            c.mov_ri64(argReg(1), packOp(op.dst, op.a, op.b, op.c));
            if (hasImm) c.mov_ri64(argReg(2), op.imm);
            if (hasImm2) c.mov_ri64(argReg(3), op.imm2);
            c.mov_ri64(RAX, (uint64_t)(uintptr_t)helper);
            c.emit8(0xFF);
            c.emit8(0xD0); // call rax
        }
    }
    c.mov_ri64(RAX, (uint64_t)fp.retReg);
#ifdef _WIN32
    c.add_r_imm8(RSP, 32);
#endif
    if (useScalar) { c.pop64(R14); c.pop64(R13); }
    c.pop64(R12);
    c.ret();
    if (!c.resolve()) { err = "unresolved JIT label"; return false; }
    if (!mem.allocate(c.b.size())) { err = "exec memory alloc failed"; return false; }
    std::memcpy(mem.ptr, c.b.data(), c.b.size());
    if (!mem.makeExecutable()) { err = "mprotect/VirtualProtect failed"; return false; }
    fnOut = mem.ptr;
    codeBytes = c.b.size();
    return true;
}
#else
inline bool assignBigIntFast(BigInt &, const BigInt &) { return false; }
#endif

} // namespace detail

struct GjbRunResult {
    bool ok = false;
    bool legacyV02 = false;
    int code = 0;
    std::string decimal;
    std::string error;
};

inline GjbRunResult runGjbBytes(const std::vector<unsigned char> &bytes, size_t maxSteps = 1000000) {
    GjbRunResult out;
    gjgjb::GjbImage img;
    gjgjb::Status st = gjgjb::loadAny(bytes, img);
    if (!st.ok()) { out.code = st.code; out.error = st.message; return out; }
    out.legacyV02 = img.legacyV02;
    std::string dec, err;
    gjgjb::Status rs = gjgjb::execImage(img, dec, err, maxSteps);
    if (!rs.ok()) { out.code = rs.code; out.error = err; return out; }
    out.ok = true;
    out.decimal = dec;
    return out;
}

class DslRuntime {
public:
    DslRuntime() {}

    bool load(const std::string &src, std::string &err) {
        err.clear();
        prog_ = gjdsl::Program();
        funcs_.clear();
        compiled_.clear();
        scratch_.clear();
        lastFuncName_.clear();
        lastFunc_ = nullptr;
        lastCompiled_ = nullptr;
        fastConst_ = nullptr;
        fastArgs_ = 0;
        fastOps_ = 0;
        fastCodeBytes_ = 0;
        src_ = src;
        try {
            prog_ = gjdsl::parseProgram(src);
            for (const auto &f : prog_.funcs) {
                if (f.params.size() > kMaxParams) {
                    std::ostringstream o;
                    o << "line " << f.loc.line << ", col " << f.loc.col
                      << ": function '" << f.name << "' has too many parameters ("
                      << f.params.size() << ", max " << kMaxParams << ")";
                    err = o.str();
                    return false;
                }
            }
            // Runtime permits a parameterized main; the v1.0 compiler path
            // still uses checkProgram(prog) with its original 0-arg rule.
            gjdsl::checkProgram(prog_, true);
        } catch (const gjdsl::DslError &e) {
            err = e.str();
            return false;
        } catch (const std::exception &e) {
            err = e.what();
            return false;
        }
        for (const auto &f : prog_.funcs) funcs_[f.name] = &f;
        return true;
    }

    const gjdsl::Program &program() const { return prog_; }

    bool hasFunction(const std::string &name) const { return funcs_.count(name) != 0; }

    bool precompile(const std::string &funcName, std::string &err) {
        err.clear();
        auto fit = funcs_.find(funcName);
        if (fit == funcs_.end()) { err = "unknown function '" + funcName + "'"; return false; }
        Compiled *c = nullptr;
        if (!getCompiled(*fit->second, c, err)) return false;
        return ensureJit(*c, false, err);
    }

    // Hot steady-state wrapper: tiny enough to inline. The single-constant
    // case returns a cached BigInt copy and skips all of callGeneral's checks.
    RunResult call(std::string_view funcName, const std::vector<BigInt> &args,
                   const RunOptions &opt = RunOptions()) {
        RunResult rr;
        const BigInt *fc = fastConst(funcName, args.size(), opt);
        if (fc) {
            rr.ok = true;
            rr.usedJit = true;
            rr.ops = fastOps_;
            rr.codeBytes = fastCodeBytes_;
            rr.value = *fc;
            return rr;
        }
        callGeneral(funcName, args, opt, rr, nullptr);
        return rr;
    }

    // Out-parameter form: on success copies the result into caller-owned
    // `out` (reusing its existing buffer/capacity), avoiding a fresh RunResult
    // BigInt allocation on every call. `out` is untouched on failure.
    bool callInto(std::string_view funcName, const std::vector<BigInt> &args,
                  BigInt &out, const RunOptions &opt = RunOptions(),
                  std::string *error = nullptr) {
        const BigInt *fc = fastConst(funcName, args.size(), opt);
        if (fc) {
            if (!detail::assignBigIntFast(out, *fc)) out = *fc;
            if (error) error->clear();
            return true;
        }
        RunResult rr;
        bool ok = callGeneral(funcName, args, opt, rr, &out);
        if (error) {
            if (ok) error->clear();
            else *error = rr.error;
        }
        return ok;
    }

    RunResult runMain(const std::vector<BigInt> &args, const RunOptions &opt = RunOptions()) {
        return call("main", args, opt);
    }

private:
    struct Compiled {
        detail::FlatProgram flat;
        bool jitTried = false;
        bool jitReady = false;
        bool hasScalar = false;
        std::string jitError;
        gjjit::ExecMem mem;
        void *fn = nullptr;
        size_t codeBytes = 0;
    };

    const BigInt *fastConst(std::string_view funcName, size_t nargs,
                            const RunOptions &opt) const {
        if (!fastConst_) return nullptr;
        if (opt.mode == ExecMode::Interp || opt.forceCompileFail) return nullptr;
        if (nargs != fastArgs_) return nullptr;
        if (opt.maxOps != 0 && fastOps_ > opt.maxOps) return nullptr;
        if (funcName != std::string_view(lastFuncName_)) return nullptr;
        return fastConst_;
    }

    void cacheFast(const Compiled &c, size_t nargs) {
        fastConst_ = nullptr;
        fastArgs_ = nargs;
        fastOps_ = c.flat.ops.size();
        fastCodeBytes_ = c.codeBytes;
        if (c.jitReady && c.flat.ops.size() == 1 &&
            c.flat.ops[0].op == detail::F_CONST &&
            c.flat.ops[0].dst == c.flat.retReg &&
            c.flat.ops[0].a < c.flat.consts.size()) {
            fastConst_ = &c.flat.consts[c.flat.ops[0].a];
        }
    }

    bool callGeneral(std::string_view funcName, const std::vector<BigInt> &args,
                     const RunOptions &opt, RunResult &rr, BigInt *out) {
        const gjdsl::Func *fp = nullptr;
        if (lastFunc_ && funcName == std::string_view(lastFuncName_)) {
            fp = lastFunc_;
        } else {
            auto fit = funcs_.find(std::string(funcName));
            if (fit == funcs_.end()) {
                rr.error = "unknown function '" + std::string(funcName) + "'";
                return false;
            }
            fp = fit->second;
            lastFuncName_.assign(funcName.data(), funcName.size());
            lastFunc_ = fp;
            lastCompiled_ = nullptr;
            fastConst_ = nullptr;
        }
        const gjdsl::Func &f = *fp;
        if (args.size() != f.params.size()) {
            std::ostringstream o;
            o << "function '" << funcName << "' expects " << f.params.size()
              << " arguments, got " << args.size();
            rr.error = o.str();
            return false;
        }
        if (args.size() > kMaxParams) {
            rr.error = "too many arguments (max " + std::to_string(kMaxParams) + ")";
            return false;
        }
        Compiled *c = lastCompiled_;
        if (!c) {
            std::string perr;
            if (!getCompiled(f, c, perr)) { rr.error = perr; return false; }
            lastCompiled_ = c;
        }
        if (args.size() > (size_t)c->flat.nregs) {
            rr.error = "argument register overflow (max " + std::to_string(c->flat.nregs) + ")";
            return false;
        }
        if (opt.maxOps != 0 && c->flat.ops.size() > opt.maxOps) {
            rr.error = "runtime op limit exceeded";
            return false;
        }
        rr.ops = c->flat.ops.size();

        bool wantJit = opt.mode != ExecMode::Interp;
        if (wantJit) {
            std::string jerr;
            if (ensureJit(*c, opt.forceCompileFail, jerr)) {
                cacheFast(*c, f.params.size());
#if defined(__x86_64__) || defined(_M_X64)
                try {
                    if (c->flat.ops.size() == 1 && c->flat.ops[0].op == detail::F_CONST &&
                        c->flat.ops[0].dst == c->flat.retReg && c->flat.ops[0].a < c->flat.consts.size()) {
                        rr.ok = true;
                        rr.usedJit = true;
                        rr.codeBytes = c->codeBytes;
                        const BigInt &cv = c->flat.consts[c->flat.ops[0].a];
                        if (out) {
                            if (!detail::assignBigIntFast(*out, cv)) *out = cv;
                        } else rr.value = cv;
                        return true;
                    }
                    if (scratch_.size() < c->flat.nregs) scratch_.resize(c->flat.nregs);
                    std::vector<BigInt> &regs = scratch_;
                    for (size_t i = 0; i < args.size(); i++) regs[i] = args[i];
                    if (c->hasScalar && scalar_.size() < c->flat.nregs)
                        scalar_.resize(c->flat.nregs);
                    detail::JitCtx ctx;
                    ctx.regs = &regs;
                    ctx.consts = &c->flat.consts;
                    ctx.scalars = scalar_.empty() ? nullptr : scalar_.data();
                    ctx.failed = 0;
                    ctx.error[0] = 0;
                    typedef uint64_t (*JitFn)(detail::JitCtx *);
                    JitFn fn = (JitFn)c->fn;
                    uint64_t ret = fn(&ctx);
                    if (ctx.failed) {
                        std::string detail = ctx.error[0] ? std::string(ctx.error)
                                                          : std::string("runtime bigint operation failed");
                        rr.error = std::string("runtime exception: ") + detail;
                        return false;
                    }
                    if (ret >= regs.size()) { rr.error = "JIT returned invalid register"; return false; }
                    rr.ok = true;
                    rr.usedJit = true;
                    // Keep a small scalar-path return register populated: the next call
                    // reuses its 1-limb storage without falling back to the helpers.
                    BigInt &rv = regs[(size_t)ret];
                    if (out) {
                        if (!detail::assignBigIntFast(*out, rv)) *out = rv;
                    } else if (c->hasScalar && !rv.neg && rv.d.size() <= 1) rr.value = rv;
                    else rr.value = std::move(rv);
                    rr.codeBytes = c->codeBytes;
                    return true;
                } catch (const std::exception &e) {
                    rr.error = std::string("JIT execution exception: ") + e.what();
                    return false;
                }
#endif
            } else if (opt.mode == ExecMode::Jit) {
                rr.error = jerr.empty() ? "JIT unavailable" : jerr;
                return false;
            }
        }
        // Interpreter fallback / Interp mode.
        try {
            BigInt value;
            std::string ierr;
            if (!evalFunc(f, args, value, 0, ierr)) { rr.error = ierr; return false; }
            rr.ok = true;
            rr.usedJit = false;
            if (out) {
                if (!detail::assignBigIntFast(*out, value)) *out = std::move(value);
            } else rr.value = std::move(value);
            return true;
        } catch (const std::exception &e) {
            rr.error = std::string("runtime exception: ") + e.what();
            return false;
        }
    }

    bool getCompiled(const gjdsl::Func &f, Compiled *&out, std::string &err) {
        auto it = compiled_.find(f.name);
        if (it != compiled_.end()) { out = it->second.get(); return true; }
        std::unique_ptr<Compiled> c(new Compiled());
        detail::FlatLowerer low(prog_, funcs_, c->flat, err);
        if (!low.lower(f)) return false;
        detail::optimizeFlat(c->flat);
        out = c.get();
        compiled_[f.name] = std::move(c);
        return true;
    }

    bool ensureJit(Compiled &c, bool forceFail, std::string &err) {
        if (forceFail) {
            // Deliberately bypass and do not touch the cached compile state:
            // the forced failure applies to this call only.
            err = "forced JIT compile failure";
            return false;
        }
        if (c.jitReady) return true;
        if (c.jitTried) { err = c.jitError; return false; }
        c.jitTried = true;
#if defined(__x86_64__) || defined(_M_X64)
        void *fn = nullptr;
        size_t bytes = 0;
        std::string e;
        if (!detail::emitNative(c.flat, c.mem, fn, bytes, e, &c.hasScalar)) {
            c.jitError = e.empty() ? "JIT compile failed" : e;
            err = c.jitError;
            return false;
        }
        c.fn = fn;
        c.codeBytes = bytes;
        c.jitReady = true;
        return true;
#else
        c.jitError = "JIT only supported on x86-64";
        err = c.jitError;
        return false;
#endif
    }

    bool evalFunc(const gjdsl::Func &f, const std::vector<BigInt> &args, BigInt &out,
                  int depth, std::string &err) const {
        if (depth > gjdsl::kMaxCallDepth) { err = "call nesting depth limit exceeded"; return false; }
        std::map<std::string, BigInt> env;
        for (size_t i = 0; i < f.params.size(); i++) env[f.params[i].first] = args[i];
        for (const auto &st : f.body) {
            if (st.kind == gjdsl::Stmt::Let) {
                BigInt v;
                if (!evalExpr(*st.expr, env, depth, v, err)) return false;
                env[st.name] = v;
            } else {
                return evalExpr(*st.expr, env, depth, out, err);
            }
        }
        err = "internal interpreter error: function has no return";
        return false;
    }

    bool evalExpr(const gjdsl::Expr &e, const std::map<std::string, BigInt> &env,
                  int depth, BigInt &out, std::string &err) const {
        switch (e.kind) {
            case gjdsl::Expr::Num:
                try { out = BigInt(e.text); }
                catch (...) { err = "bad bigint literal '" + e.text + "'"; return false; }
                return true;
            case gjdsl::Expr::Var: {
                auto it = env.find(e.text);
                if (it == env.end()) { err = "unbound variable '" + e.text + "'"; return false; }
                out = it->second;
                return true;
            }
            case gjdsl::Expr::Neg: {
                BigInt a;
                if (!evalExpr(*e.args[0], env, depth, a, err)) return false;
                out = gjbin::negate(a);
                return true;
            }
            case gjdsl::Expr::Bin: {
                BigInt a, b;
                if (!evalExpr(*e.args[0], env, depth, a, err)) return false;
                if (!evalExpr(*e.args[1], env, depth, b, err)) return false;
                if (e.op == '+') out = gjbin::add(a, b);
                else if (e.op == '-') out = gjbin::sub(a, b);
                else out = gjbin::mul(a, b);
                return true;
            }
            case gjdsl::Expr::Call: {
                std::vector<BigInt> av;
                for (const auto &arg : e.args) {
                    BigInt v;
                    if (!evalExpr(*arg, env, depth, v, err)) return false;
                    av.push_back(v);
                }
                if (gjdsl::isBuiltinName(e.text)) {
                    if (e.text == "powmod") out = gjbin::powMod(av[0], av[1], av[2]);
                    else if (e.text == "add") out = gjbin::add(av[0], av[1]);
                    else if (e.text == "sub") out = gjbin::sub(av[0], av[1]);
                    else out = gjbin::mul(av[0], av[1]);
                    return true;
                }
                auto it = funcs_.find(e.text);
                if (it == funcs_.end()) { err = "undefined function '" + e.text + "'"; return false; }
                return evalFunc(*it->second, av, out, depth + 1, err);
            }
        }
        err = "unknown expression kind";
        return false;
    }

    std::string src_;
    gjdsl::Program prog_;
    std::map<std::string, const gjdsl::Func *> funcs_;
    std::map<std::string, std::unique_ptr<Compiled> > compiled_;
    std::vector<BigInt> scratch_;
    std::vector<uint64_t> scalar_;
    std::string lastFuncName_;
    const gjdsl::Func *lastFunc_ = nullptr;
    Compiled *lastCompiled_ = nullptr;
    const BigInt *fastConst_ = nullptr;
    size_t fastArgs_ = 0;
    size_t fastOps_ = 0;
    size_t fastCodeBytes_ = 0;
};

} // namespace gjrt

#endif // GJ_DSL_RUNTIME_H