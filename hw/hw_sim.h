// HW-02: tiny software model for the GJ-ISA limb primitives.
// This is an instruction-level *model*, not an FPGA implementation: it models
// 64x64->128 multiply from four 32x32->64 partial products so the test can be
// cross-checked against both a __int128 oracle and the GJ-ISA VM.
#ifndef GJ_HW_SIM_H
#define GJ_HW_SIM_H

#include <cstdint>
#include <string>
#include <vector>

namespace gjhw {

using u64 = std::uint64_t;

inline std::vector<u64> trim(std::vector<u64> v) {
    while (!v.empty() && v.back() == 0) v.pop_back();
    return v;
}

struct Wide {
    u64 lo = 0, hi = 0;
};

// 64x64 -> 128 modeled as four 32x32->64 partial products plus a 64-bit adder.
inline Wide mul64x64(u64 a, u64 b) {
    const u64 a0 = a & 0xffffffffULL, a1 = a >> 32;
    const u64 b0 = b & 0xffffffffULL, b1 = b >> 32;
    const u64 p0 = a0 * b0;
    const u64 p1 = a0 * b1;
    const u64 p2 = a1 * b0;
    const u64 p3 = a1 * b1;
    const u64 mid = (p1 & 0xffffffffULL) + (p2 & 0xffffffffULL);
    const u64 lo = p0 + (mid << 32);
    const u64 carry = (lo < p0) ? 1ULL : 0ULL;
    const u64 hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32) + carry;
    return {lo, hi};
}

struct Mfma2Result {
    u64 lo = 0, hi = 0;
    bool cf = false; // GJ-ISA MFMA2: cf = (hi != 0)
};

// GJ-ISA MFMA2: z = a*b + acc + cin; d0=lo, d1=hi, cf=(hi!=0).
inline Mfma2Result mfma2(u64 a, u64 b, u64 acc, bool cin) {
    Wide p = mul64x64(a, b);
    const u64 lo1 = p.lo + acc;
    const u64 c1 = (lo1 < p.lo) ? 1ULL : 0ULL;
    const u64 lo2 = lo1 + (cin ? 1ULL : 0ULL);
    const u64 c2 = (lo2 < lo1) ? 1ULL : 0ULL;
    const u64 hi = p.hi + c1 + c2; // wraps like a fixed-width 64-bit adder
    return {lo2, hi, hi != 0};
}

// GJ-ISA MADDMUL1: dst = a + b * k, trimmed like the VM.
inline std::vector<u64> maddmul1(const std::vector<u64>& a,
                                 const std::vector<u64>& b, u64 k) {
    if (b.empty() || k == 0) return trim(a);
    const size_t L = a.size() > (b.size() + 1) ? a.size() : (b.size() + 1);
    std::vector<u64> r(L + 2, 0);
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i];
    u64 carry = 0;
    for (size_t i = 0; i < b.size(); ++i) {
        // Use the full hi word as the next carry; mfma2()'s cf is only hi!=0.
        Wide p = mul64x64(b[i], k);
        const u64 s1 = p.lo + r[i];
        const u64 c1 = (s1 < p.lo) ? 1ULL : 0ULL;
        const u64 s2 = s1 + carry;
        const u64 c2 = (s2 < s1) ? 1ULL : 0ULL;
        r[i] = s2;
        carry = p.hi + c1 + c2;
    }
    size_t pos = b.size();
    while (carry) {
        if (pos >= r.size()) r.push_back(0);
        const u64 s = r[pos] + carry;
        carry = (s < r[pos]) ? 1ULL : 0ULL;
        r[pos] = s;
        ++pos;
    }
    return trim(std::move(r));
}

inline std::vector<u64> mmul1(const std::vector<u64>& a, u64 k) {
    if (a.empty() || k == 0) return {};
    std::vector<u64> r(a.size() + 1, 0);
    u64 carry = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        Wide p = mul64x64(a[i], k);
        const u64 s1 = p.lo + carry;
        r[i] = s1;
        carry = p.hi + (s1 < p.lo ? 1ULL : 0ULL);
    }
    r[a.size()] = carry;
    return trim(std::move(r));
}

} // namespace gjhw

#endif