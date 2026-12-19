// 乘法分派正确性测试: schoolbook vs Karatsuba vs NTT (含平方路径)
#include "dashu.h"
#include <cstdio>
#include <random>
#include <vector>
using namespace gjbin;

static std::mt19937_64 rng(777001);

static BigInt schoolMul(const BigInt &a, const BigInt &b) {
    if (a.isZero() || b.isZero()) return BigInt();
    BigInt r;
    r.d.assign(a.d.size() + b.d.size(), 0);
    mulRaw(a.d.data(), a.d.size(), b.d.data(), b.d.size(), r.d.data());
    r.norm();
    return r;
}
static BigInt randBig(size_t limbs) {
    BigInt x;
    x.d.resize(limbs);
    for (size_t i = 0; i < limbs; i++) x.d[i] = rng();
    x.d.back() |= (1ULL << 63);
    if (limbs == 1) x.d[0] |= 1;
    return x;
}
static bool eq(const BigInt &a, const BigInt &b) {
    return a.neg == b.neg && a.d == b.d;
}

int main() {
    int fail = 0, tot = 0;
    std::vector<std::pair<size_t, size_t>> cases = {
        {1,1},{2,2},{31,31},{32,32},{33,33},{40,40},{64,64},{100,100},{128,77},
        {200,200},{255,255},{256,256},{300,300},{400,150},{500,500},{511,511},
        {512,512},{513,513},{600,600},{700,400},{1024,1024},{1040,1040},
        {1180,1150},{1500,900},{2048,2048},{2400,2400},{3000,1500},
        // 覆盖代价模型判给 NTT 的尺寸(含 n=16384/32768/65536 各台阶边界)
        {3500,3500},{4096,4096},{4097,4097},{5000,3000},{6000,6000},
        {8192,8192},{8193,8193},{10000,10000}
    };
    for (auto &cs : cases) {
        tot++;
        if (gjntt::nttWins(cs.first, cs.second, cs.first == cs.second))
            printf("  [NTT path] %d x %d\n", (int)cs.first, (int)cs.second);
    }
    for (auto &cs : cases) {
        for (int t = 0; t < 3; t++) {
            BigInt a = randBig(cs.first), b = randBig(cs.second);
            BigInt got = mul(a, b);
            BigInt ref = schoolMul(a, b);
            tot++;
            if (!eq(got, ref)) { fail++; printf("FAIL mul %d x %d (t=%d)\n", (int)cs.first, (int)cs.second, t); }
            // 平方 (同对象)
            if (cs.first == cs.second) {
                BigInt sq = mul(a, a);
                BigInt sqr = schoolMul(a, a);
                tot++;
                if (!eq(sq, sqr)) { fail++; printf("FAIL sqr %d\n", (int)cs.first); }
                // mulAbs(a,a) 直接同对象引用
                BigInt sq2 = mulAbs(a, a);
                tot++;
                if (!eq(sq2, sqr)) { fail++; printf("FAIL sqr(mulAbs same) %d\n", (int)cs.first); }
            }
            // 符号
            BigInt na = negate(a);
            BigInt got2 = mul(na, b);
            tot++;
            if (!(got2.neg == !got.isZero() && got2.d == got.d)) { fail++; printf("FAIL sign %d x %d\n", (int)cs.first, (int)cs.second); }
        }
    }
    // 带进位边界: 全 F 的 limb
    {
        BigInt a, b;
        a.d.assign(600, ~0ULL);
        b.d.assign(600, ~0ULL);
        a.norm(); b.norm();
        tot++;
        if (!eq(mul(a, b), schoolMul(a, b))) { fail++; printf("FAIL all-ones 600\n"); }
    }
    // 100k 位十进制一次端到端核验 (前面已由 t_big3 的 hex 核对, 这里只比 schoolbook 小规模结论)
    printf("tot=%d fail=%d\n", tot, fail);
    printf(fail == 0 ? "MULTEST OK\n" : "MULTEST FAIL\n");
    return fail ? 1 : 0;
}