#include <cstdio>
#include "dashu_bin.h"

using namespace gjbin;

int main() {
    BigInt a("123456789012345678901234567890");
    BigInt b(1ULL);
    b.shlBitsInPlace(256);
    b.addSmallInPlace(1);  // b = 2^256 + 1

    BigInt p = mul(a, b), q, r;
    divmod(p, a, q, r);

    std::printf("a = %s\n", a.toDec().c_str());
    std::printf("a (hex) = %s\n", a.toHex().c_str());
    std::printf("bits of b = %zu\n", b.bitLength());
    std::printf("divmod exact = %s\n", (cmp(q, b) == 0 && r.isZero()) ? "yes" : "no");
    std::printf("(2^64 + 1) / 3 = %s\n", EvalStr("(2^64 + 1) / 3").c_str());
    std::printf("1/3 + 1/6 = %s\n", EvalFrac("1/3 + 1/6").c_str());

    BigInt m("10000000000000000000000000000000000000000000000000000000000000151");
    MontCtx ctx;
    ctx.init(m);
    BigInt c = powMod(a, BigInt("65537"), m, ctx);
    BigInt inv;
    bool ok = modInverse(a, m, inv);

    std::printf("powMod nonzero = %s\n", c.isZero() ? "no" : "yes");
    std::printf("modInverse ok = %s\n", ok ? "yes" : "no");
    if (ok) {
        BigInt check = modPos(mul(a, inv), m);
        std::printf("a * inv mod m == 1: %s\n", check.isOne() ? "yes" : "no");
    }
    return 0;
}