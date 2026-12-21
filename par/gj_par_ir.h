// GJ-PAR v0.5 - IR adapter: consumes gjir "parallel" attribute on bigint.mul
// and dispatches to parallel Karatsuba on binary limbs. Optional: define
// GJ_PAR_NO_IR for portable scheduler/core tests without dashu_bin.
#ifndef GJ_PAR_IR_H
#define GJ_PAR_IR_H

#ifndef GJ_PAR_NO_IR

#include "gj_par.h"
#include "../ir/gj_ir.h"
#include <cctype>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace gjpar {

inline Limbs limbsFromDec(const std::string &s) {
    std::size_t i = 0;
    bool neg = false;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) {
        neg = (s[i] == '-');
        ++i;
    }
    Limbs v;
    for (; i < s.size(); ++i) {
        if (!std::isdigit((unsigned char)s[i])) throw std::invalid_argument("limbsFromDec: bad digit");
        u64 carry = (u64)(s[i] - '0');
        for (std::size_t j = 0; j < v.size(); ++j) {
            u128 cur = (u128)v[j] * 10u + carry;
            v[j] = (Limb)cur;
            carry = (u64)(cur >> 64);
        }
        if (carry) v.push_back(carry);
    }
    trimLimbs(v);
    if (neg && !v.empty()) throw std::invalid_argument("limbsFromDec: negative value unsupported");
    return v;
}

inline std::string decFromLimbs(const Limbs &in) {
    if (in.empty()) return "0";
    Limbs v = in;
    std::vector<u32> chunks;
    const u64 base = 1000000000ULL;
    while (!v.empty()) {
        u128 rem = 0;
        for (std::size_t i = v.size(); i-- > 0;) {
            u128 cur = (rem << 64) | v[i];
            v[i] = (Limb)(cur / base);
            rem = cur % base;
        }
        chunks.push_back((u32)rem);
        trimLimbs(v);
    }
    std::string out = std::to_string(chunks.back());
    char buf[16];
    for (std::size_t i = chunks.size() - 1; i-- > 0;) {
        std::snprintf(buf, sizeof(buf), "%09u", chunks[i]);
        out += buf;
    }
    return out;
}

struct IrParallelReport {
    std::size_t parallelMul = 0; // bigint.mul with parallel attr dispatched to parallel Karatsuba
    std::size_t serialMul = 0;   // unmarked or policy/single-thread fallback
    std::size_t multiplications = 0;
};

// PAR-02: parallel lowering/execution driven by IR [parallel] annotations.
// Only single-block, parameterless functions with bigint.const/add/sub/mul/ret
// are accepted; this is the host parallel execution path, not a bytecode change.
inline gjbin::BigInt evalModuleParallel(const gjir::Module &m, const std::string &funcName,
                                        ParallelContext &ctx, IrParallelReport &report,
                                        std::string &err) {
    const gjir::Function *fn = nullptr;
    for (const auto &f : m.funcs) {
        if (f.name == gjir::withSigil(funcName, '@')) fn = &f;
    }
    if (!fn) {
        err = "par-eval: function not found: " + funcName;
        return {};
    }
    if (!fn->params.empty()) {
        err = "par-eval: function parameters are not supported";
        return {};
    }
    if (fn->blocks.size() != 1) {
        err = "par-eval: only single-block functions are supported";
        return {};
    }
    const gjir::Block &b = fn->blocks[0];
    try {
        std::map<std::string, gjbin::BigInt> consts;
        for (const auto &c : m.consts) {
            if (c.type == gjir::Type::BigInt) consts[c.name] = gjbin::BigInt(c.literal);
            else throw std::runtime_error("par-eval: unsupported constant type for " + c.name);
        }
        std::map<std::string, gjbin::BigInt> vals;
        auto get = [&](const std::string &tok) -> gjbin::BigInt {
            if (!tok.empty() && tok[0] == '@') {
                auto it = consts.find(tok);
                if (it == consts.end()) throw std::runtime_error("undefined constant " + tok);
                return it->second;
            }
            auto it = vals.find(tok);
            if (it == vals.end()) throw std::runtime_error("undefined value " + tok);
            return it->second;
        };
        for (const auto &in : b.insts) {
            if (in.op == "ret") {
                if (in.args.empty()) throw std::runtime_error("par-eval: ret missing value");
                return get(in.args[0]);
            }
            if (in.op == "bigint.const") {
                vals[in.result] = gjbin::BigInt(in.args.at(0));
            } else if (in.op == "bigint.add") {
                vals[in.result] = gjbin::add(get(in.args[0]), get(in.args[1]));
            } else if (in.op == "bigint.sub") {
                vals[in.result] = gjbin::sub(get(in.args[0]), get(in.args[1]));
            } else if (in.op == "bigint.mul") {
                gjbin::BigInt a = get(in.args[0]);
                gjbin::BigInt c = get(in.args[1]);
                ++report.multiplications;
                if (gjir::hasAttr(in, "parallel")) {
                    Limbs la = limbsFromDec(a.toDec());
                    Limbs lb = limbsFromDec(c.toDec());
                    unsigned threads = ctx.policy.chooseKaraThreads(std::min(la.size(), lb.size()), ctx.requestedCap);
                    Limbs r = karatsubaParallel(la, lb, ctx);
                    if (threads > 1) ++report.parallelMul;
                    else ++report.serialMul;
                    vals[in.result] = gjbin::BigInt(decFromLimbs(r));
                } else {
                    vals[in.result] = gjbin::mul(a, c);
                    ++report.serialMul;
                }
            } else {
                throw std::runtime_error("par-eval: unsupported op '" + in.op + "'");
            }
        }
        err = "par-eval: fell off end of block (missing ret)";
        return {};
    } catch (const std::exception &ex) {
        err = std::string("par-eval exception: ") + ex.what();
        return {};
    }
}

} // namespace gjpar

#endif // GJ_PAR_NO_IR
#endif // GJ_PAR_IR_H