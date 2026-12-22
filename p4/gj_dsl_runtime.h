// GJ-DSL P4 runtime + x86-64 JIT for straight-line bigint functions.
// The runtime accepts runtime bigint arguments (including parameterized main),
// executes any DSL function, and compiles a straight-line native thunk on
// x86-64 that calls C++ bigint helpers. W^X is enforced via gjjit::ExecMem.
#ifndef GJ_DSL_RUNTIME_H
#define GJ_DSL_RUNTIME_H

#include "../v10/gj_dsl.h"
#include "../v10/gj_gjb.h"
#include "../jit/gj_jit.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <string>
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
        r[dst] = gjbin::powMod(r[a], r[b], r[m]);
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
    // after that single use: one helper call instead of two.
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
inline bool emitNative(const FlatProgram &fp, gjjit::ExecMem &mem, void *&fnOut,
                       size_t &codeBytes, std::string &err) {
    using namespace gjjit::x64;
    Code c;
    c.push64(R12);
#ifdef _WIN32
    c.add_r_imm8(RSP, -32); // Win64 shadow space, keeps 16-byte alignment
#endif
    c.mov_rr64(R12, argReg(0)); // R12 = ctx
    for (size_t i = 0; i < fp.ops.size(); i++) {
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
    c.mov_ri64(RAX, (uint64_t)fp.retReg);
#ifdef _WIN32
    c.add_r_imm8(RSP, 32);
#endif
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

    RunResult call(const std::string &funcName, const std::vector<BigInt> &args,
                   const RunOptions &opt = RunOptions()) {
        RunResult rr;
        const gjdsl::Func *fp = nullptr;
        if (lastFunc_ && funcName == lastFuncName_) {
            fp = lastFunc_;
        } else {
            auto fit = funcs_.find(funcName);
            if (fit == funcs_.end()) {
                rr.error = "unknown function '" + funcName + "'";
                return rr;
            }
            fp = fit->second;
            lastFuncName_ = funcName;
            lastFunc_ = fp;
            lastCompiled_ = nullptr;
        }
        const gjdsl::Func &f = *fp;
        if (args.size() != f.params.size()) {
            std::ostringstream o;
            o << "function '" << funcName << "' expects " << f.params.size()
              << " arguments, got " << args.size();
            rr.error = o.str();
            return rr;
        }
        if (args.size() > kMaxParams) {
            rr.error = "too many arguments (max " + std::to_string(kMaxParams) + ")";
            return rr;
        }
        Compiled *c = lastCompiled_;
        if (!c) {
            std::string perr;
            if (!getCompiled(f, c, perr)) { rr.error = perr; return rr; }
            lastCompiled_ = c;
        }
        if (args.size() > (size_t)c->flat.nregs) {
            rr.error = "argument register overflow (max " + std::to_string(c->flat.nregs) + ")";
            return rr;
        }
        if (opt.maxOps != 0 && c->flat.ops.size() > opt.maxOps) {
            rr.error = "runtime op limit exceeded";
            return rr;
        }
        rr.ops = c->flat.ops.size();

        bool wantJit = opt.mode != ExecMode::Interp;
        if (wantJit) {
            std::string jerr;
            if (ensureJit(*c, opt.forceCompileFail, jerr)) {
#if defined(__x86_64__) || defined(_M_X64)
                try {
                    if (c->flat.ops.size() == 1 && c->flat.ops[0].op == detail::F_CONST &&
                        c->flat.ops[0].dst == c->flat.retReg && c->flat.ops[0].a < c->flat.consts.size()) {
                        rr.ok = true;
                        rr.usedJit = true;
                        rr.value = c->flat.consts[c->flat.ops[0].a];
                        rr.codeBytes = c->codeBytes;
                        return rr;
                    }
                    if (scratch_.size() < c->flat.nregs) scratch_.resize(c->flat.nregs);
                    std::vector<BigInt> &regs = scratch_;
                    for (size_t i = 0; i < args.size(); i++) regs[i] = args[i];
                    detail::JitCtx ctx;
                    ctx.regs = &regs;
                    ctx.consts = &c->flat.consts;
                    ctx.failed = 0;
                    ctx.error[0] = 0;
                    typedef uint64_t (*JitFn)(detail::JitCtx *);
                    JitFn fn = (JitFn)c->fn;
                    uint64_t ret = fn(&ctx);
                    if (ctx.failed) {
                        std::string detail = ctx.error[0] ? std::string(ctx.error)
                                                          : std::string("runtime bigint operation failed");
                        rr.error = std::string("runtime exception: ") + detail;
                        return rr;
                    }
                    if (ret >= regs.size()) { rr.error = "JIT returned invalid register"; return rr; }
                    rr.ok = true;
                    rr.usedJit = true;
                    rr.value = std::move(regs[(size_t)ret]);
                    rr.codeBytes = c->codeBytes;
                    return rr;
                } catch (const std::exception &e) {
                    rr.error = std::string("JIT execution exception: ") + e.what();
                    return rr;
                }
#endif
            } else if (opt.mode == ExecMode::Jit) {
                rr.error = jerr.empty() ? "JIT unavailable" : jerr;
                return rr;
            }
        }
        // Interpreter fallback / Interp mode.
        try {
            BigInt value;
            std::string ierr;
            if (!evalFunc(f, args, value, 0, ierr)) { rr.error = ierr; return rr; }
            rr.ok = true;
            rr.usedJit = false;
            rr.value = value;
            return rr;
        } catch (const std::exception &e) {
            rr.error = std::string("runtime exception: ") + e.what();
            return rr;
        }
    }

    RunResult runMain(const std::vector<BigInt> &args, const RunOptions &opt = RunOptions()) {
        return call("main", args, opt);
    }

private:
    struct Compiled {
        detail::FlatProgram flat;
        bool jitTried = false;
        bool jitReady = false;
        std::string jitError;
        gjjit::ExecMem mem;
        void *fn = nullptr;
        size_t codeBytes = 0;
    };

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
        if (!detail::emitNative(c.flat, c.mem, fn, bytes, e)) {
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
    std::string lastFuncName_;
    const gjdsl::Func *lastFunc_ = nullptr;
    Compiled *lastCompiled_ = nullptr;
};

} // namespace gjrt

#endif // GJ_DSL_RUNTIME_H