// GJ_Radix<BASE>：33 个进制的“薄转换适配器”原型（解析/分块/输出），不含独立乘除/NTT/gcd 内核。
// 2 与 10 的既有生产路径保持不动；本模板只验证通用进制转换层可行。
#ifndef GJ_RADIX_H
#define GJ_RADIX_H

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace gjradix {

inline int digitOf(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'z') return c - 'a' + 10;
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    return -1;
}
inline char charOf(int d) { return d < 10 ? char('0' + d) : char('a' + d - 10); }

// 通用小整数乘加/除：所有 BASE 共用这一套，不复制 33 份大数算术。
inline uint32_t mulAddSmall(std::vector<uint32_t> &mag, uint32_t mul, uint32_t add) {
    uint64_t carry = add;
    for (size_t i = 0; i < mag.size(); i++) {
        uint64_t cur = (uint64_t)mag[i] * mul + carry;
        mag[i] = (uint32_t)cur;
        carry = cur >> 32;
    }
    if (carry) mag.push_back((uint32_t)carry);
    return (uint32_t)carry;
}
inline uint32_t divSmall(std::vector<uint32_t> &mag, uint32_t div) {
    uint64_t rem = 0;
    for (size_t i = mag.size(); i-- > 0;) {
        uint64_t cur = (rem << 32) | mag[i];
        mag[i] = (uint32_t)(cur / div);
        rem = cur % div;
    }
    while (!mag.empty() && mag.back() == 0) mag.pop_back();
    return (uint32_t)rem;
}

template <int BASE>
struct Adapter {
    static_assert(BASE >= 2 && BASE <= 36, "base must be 2..36");
    static constexpr uint32_t chunkMul() {
        uint32_t p = 1;
        while (p <= std::numeric_limits<uint32_t>::max() / (uint32_t)BASE) p *= (uint32_t)BASE;
        return p; // p = BASE^chunkDigits()，且 <= UINT32_MAX
    }
    static constexpr int chunkDigits() {
        uint32_t p = 1; int k = 0;
        while (p <= std::numeric_limits<uint32_t>::max() / (uint32_t)BASE) { p *= (uint32_t)BASE; k++; }
        return k;
    }

    // 解析：可选 +/-，允许前导零；无有效数字或非法字符返回 false。
    static bool parse(const std::string &text, std::vector<uint32_t> &mag, int &sign) {
        mag.clear(); sign = 0;
        size_t i = 0, j = text.size();
        while (i < j && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) i++;
        while (j > i && (text[j-1] == ' ' || text[j-1] == '\t' || text[j-1] == '\r' || text[j-1] == '\n')) j--;
        if (i >= j) return false;
        int s = 1;
        if (text[i] == '+' || text[i] == '-') { if (text[i] == '-') s = -1; i++; if (i >= j) return false; }
        // 跳前导零
        size_t start = i;
        while (i < j && text[i] == '0') i++;
        bool any = (i - start) > 0;
        const uint32_t M = chunkMul();
        const int K = chunkDigits();
        while (i < j) {
            uint32_t chunk = 0; int cnt = 0;
            while (i < j && cnt < K) {
                int d = digitOf(text[i]);
                if (d < 0 || d >= BASE) return false;
                chunk = chunk * (uint32_t)BASE + (uint32_t)d;
                i++; cnt++; any = true;
            }
            if (cnt == 0) break;
            // 若本块是最后一块且不足 K 位，按实际位数乘；否则乘 BASE^cnt
            uint32_t mul = 1;
            for (int t = 0; t < cnt; t++) mul *= (uint32_t)BASE;
            mulAddSmall(mag, cnt == K ? M : mul, chunk);
        }
        if (!any) return false;
        if (mag.empty()) { sign = 0; return true; } // 全零（含 "000" / "-0"）
        sign = s;
        return true;
    }

    // 输出：小写数字；mag 为小端 32 位幅值；sign<0 带负号。
    static std::string format(const std::vector<uint32_t> &mag, int sign) {
        if (mag.empty()) return "0";
        std::vector<uint32_t> tmp = mag;
        const uint32_t D = chunkMul();
        const int K = chunkDigits();
        std::string rev;
        while (!tmp.empty()) {
            uint32_t chunk = divSmall(tmp, D);
            for (int t = 0; t < K; t++) {
                rev.push_back(charOf((int)(chunk % (uint32_t)BASE)));
                chunk /= (uint32_t)BASE;
                if (tmp.empty() && chunk == 0) break; // 最高块不去前导零
            }
        }
        while (rev.size() > 1 && rev.back() == '0') rev.pop_back(); // 防御性
        std::string out;
        if (sign < 0) out.push_back('-');
        for (size_t i = rev.size(); i-- > 0;) out.push_back(rev[i]);
        return out;
    }
};

} // namespace gjradix
#endif