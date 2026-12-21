// GJ-GEN v0.1 (route C): parameterized mathematical formula -> GJ-IR.
//
// First template: radix-2 NTT butterfly network (forward transform).
// Parameters: n (transform length), mod (modulus), omega (primitive n-th root
// of unity), input vector, and retIndex (which output coefficient @main returns).
//
// Scope of this first generator slice:
//   - n in {2, 4, 8}: fully unrolled, single-block, register-resident IR.
//   - The current naive lowering has 16 bigint registers and no spill/loops.
//     n > 8 is rejected with a clear error rather than emitting IR that cannot
//     be lowered.
//   - All constants (input coefficients and twiddle factors) are embedded as
//     bigint.const in the generated IR; the generated program takes no runtime
//     arguments (matches the v0.3 lowerer's no-argument ABI).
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

constexpr int kMaxNttN = 8;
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
        o << "ntt: n must be a power of two in {2,4,8} (register-resident single-block "
             "lowering limit); got "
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
    for (int k = 0; k < p.n; k++) {
        uint64_t sum = 0;
        for (int j = 0; j < p.n; j++) {
            uint64_t w = powMod(p.omega, (uint64_t)((long long)j * k), p.mod);
            uint64_t term = mulMod(input[(size_t)j] % p.mod, w, p.mod);
            sum = (sum + term) % p.mod;
        }
        y[(size_t)k] = sum;
    }
    return y;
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
    for (int len = 2; len <= p.n; len <<= 1) {
        stages++;
        int half = len >> 1;
        uint64_t wlen = powMod(p.omega, (uint64_t)(p.n / len), p.mod);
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

    b.emitRet(x[(size_t)retIndex]);
    res.module = b.mod;
    res.ir = gjir::printModule(res.module);
    res.butterflies = butterflies;
    res.stages = stages;
    res.irInstrCount = (int)res.module.funcs[0].blocks[0].insts.size();
    return res;
}

} // namespace gjgen

#endif // GJ_GEN_H