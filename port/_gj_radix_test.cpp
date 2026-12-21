#include "gj_radix.h"
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace gjradix;

static std::string canon(const std::string &s) {
    if (s.empty()) return s;
    size_t i = 0; int sign = 0;
    if (s[0] == '-') { sign = -1; i = 1; } else if (s[0] == '+') { i = 1; }
    while (i < s.size() && s[i] == '0') i++;
    if (i == s.size()) return "0";
    return (sign < 0 ? "-" : "") + s.substr(i);
}

template <int BASE>
static bool testBase(int &fails, std::mt19937 &rng) {
    using A = Adapter<BASE>;
    // 1) 固定样例（按 BASE 构造合法数字串）
    std::string maxd(1, charOf(BASE - 1));
    std::string big = maxd + "0" + charOf(BASE - 1) + charOf(1 % BASE) + "0";
    std::vector<std::string> cases;
    cases.push_back("0"); cases.push_back("1"); cases.push_back("10"); cases.push_back("11");
    cases.push_back("100"); cases.push_back("-10"); cases.push_back("+0001"); cases.push_back("  10  ");
    cases.push_back(maxd); cases.push_back(big);
    for (size_t ci = 0; ci < cases.size(); ci++) {
        const std::string &c = cases[ci];
        std::vector<uint32_t> mag; int sign;
        if (!A::parse(c, mag, sign)) { std::cout << "parse fail base " << BASE << " text " << c << "\n"; fails++; continue; }
        std::string out = A::format(mag, sign);
        std::vector<uint32_t> m2; int s2;
        if (!A::parse(out, m2, s2) || m2 != mag || s2 != sign) {
            std::cout << "roundtrip fail base " << BASE << " text " << c << " out " << out << "\n"; fails++;
        }
        if (c == "0" || c == "+0001") {
            // 零与 +0001 的规范化检查
            if (c == "0" && out != "0") { std::cout << "zero canon fail base " << BASE << "\n"; fails++; }
            if (c == "+0001" && out != "1") { std::cout << "plus canon fail base " << BASE << "\n"; fails++; }
        }
    }
    // 2) 非法输入（必非法；charOf(BASE) 若 <= 'z' 是该进制越界数字）
    std::vector<std::string> bad;
    bad.push_back(""); bad.push_back(" "); bad.push_back("+"); bad.push_back("-"); bad.push_back("1#");
    bad.push_back("@0"); bad.push_back("0@");
    if (BASE < 36) { std::string s; s.push_back(charOf(BASE)); s += "1"; bad.push_back(s); }
    for (size_t bi = 0; bi < bad.size(); bi++) {
        const std::string &b = bad[bi];
        std::vector<uint32_t> mag; int sign;
        bool ok = A::parse(b, mag, sign);
        if (ok) { std::cout << "bad-case unexpectedly ok base " << BASE << " text '" << b << "'\n"; fails++; }
    }
    // 3) 随机往返（含前导零/符号）
    for (int t = 0; t < 60; t++) {
        int len = 1 + (int)(rng() % 90);
        std::string digits; digits.reserve(len + 2);
        int sgn = (rng() % 3 == 0) ? -1 : 1;
        if (sgn < 0) digits.push_back('-');
        for (int i = 0; i < (int)(rng() % 4); i++) digits.push_back('0');
        for (int i = 0; i < len; i++) {
            int d = (int)(rng() % (uint32_t)BASE);
            digits.push_back(charOf(d));
        }
        // 偶尔变大写
        if (rng() & 1) for (auto &c : digits) if (c >= 'a' && c <= 'z') c = char('A' + (c - 'a'));
        std::vector<uint32_t> mag; int sign;
        if (!A::parse(digits, mag, sign)) { std::cout << "rand parse fail base " << BASE << "\n"; fails++; continue; }
        std::string out = A::format(mag, sign);
        std::vector<uint32_t> m2; int s2;
        if (!A::parse(out, m2, s2) || m2 != mag || s2 != sign) {
            std::cout << "rand roundtrip fail base " << BASE << " len " << len << "\n"; fails++;
        }
    }
    return fails == 0;
}

int main() {
    int fails = 0;
    std::mt19937 rng(123456789u);
    // 手动核对小样例
    {
        std::vector<uint32_t> m; int s;
        if (!Adapter<16>::parse("ff", m, s) || m.size()!=1 || m[0]!=255 || Adapter<16>::format(m,s)!="ff") { std::cout << "hex255 fail\n"; fails++; }
        if (!Adapter<2>::parse("101010", m, s) || Adapter<2>::format(m,s)!="101010") { std::cout << "bin fail\n"; fails++; }
        if (!Adapter<10>::parse("-0012345", m, s) || Adapter<10>::format(m,s)!="-12345") { std::cout << "dec fail\n"; fails++; }
    }
    for (int b = 2; b <= 34; b++) {
        switch (b) {
            case 2: testBase<2>(fails, rng); break; case 3: testBase<3>(fails, rng); break; case 4: testBase<4>(fails, rng); break;
            case 5: testBase<5>(fails, rng); break; case 6: testBase<6>(fails, rng); break; case 7: testBase<7>(fails, rng); break;
            case 8: testBase<8>(fails, rng); break; case 9: testBase<9>(fails, rng); break; case 10: testBase<10>(fails, rng); break;
            case 11: testBase<11>(fails, rng); break; case 12: testBase<12>(fails, rng); break; case 13: testBase<13>(fails, rng); break;
            case 14: testBase<14>(fails, rng); break; case 15: testBase<15>(fails, rng); break; case 16: testBase<16>(fails, rng); break;
            case 17: testBase<17>(fails, rng); break; case 18: testBase<18>(fails, rng); break; case 19: testBase<19>(fails, rng); break;
            case 20: testBase<20>(fails, rng); break; case 21: testBase<21>(fails, rng); break; case 22: testBase<22>(fails, rng); break;
            case 23: testBase<23>(fails, rng); break; case 24: testBase<24>(fails, rng); break; case 25: testBase<25>(fails, rng); break;
            case 26: testBase<26>(fails, rng); break; case 27: testBase<27>(fails, rng); break; case 28: testBase<28>(fails, rng); break;
            case 29: testBase<29>(fails, rng); break; case 30: testBase<30>(fails, rng); break; case 31: testBase<31>(fails, rng); break;
            case 32: testBase<32>(fails, rng); break; case 33: testBase<33>(fails, rng); break; case 34: testBase<34>(fails, rng); break;
        }
    }
    std::cout << "bases=33 fails=" << fails << "\n" << (fails ? "GJ_RADIX_FAILED" : "GJ_RADIX_ALL_OK") << "\n";
    return fails ? 1 : 0;
}