#include <cstdio>
#include "dashu_bin.h"

using namespace gjbin;

static int g_checks = 0;
static int g_failed = 0;

static void check(bool ok, const char *name) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::printf("FAIL: %s\n", name);
    }
}

int main() {
    const char *dec = "123456789012345678901234567890";
    BigInt a(dec);
    BigInt b(1ULL);
    b.shlBitsInPlace(256);
    b.addSmallInPlace(1);

    check(a.toDec() == dec, "decimal constructor and toDec");
    check(a.toHex() == "18ee90ff6c373e0ee4e3f0ad2", "toHex");
    check(b.bitLength() == 257, "bitLength");

    BigInt p = mul(a, b);
    BigInt q, r;
    divmod(p, a, q, r);
    check(cmp(q, b) == 0 && r.isZero(), "exact divmod");

    check(cmp(sub(add(a, b), b), a) == 0, "add/sub");
    check(cmp(gcd(a, b), BigInt(1ULL)) == 0, "gcd");

    BigInt neg = sub(BigInt(3), BigInt(5));
    check(neg.toDec() == "-2", "negative result");

    check(EvalFrac("1/3 + 1/6") == "1/2", "EvalFrac");
    check(EvalStr("(2^64 + 1) / 3").find("6148914691236517205.") == 0, "EvalStr");

    BigInt mod = BigInt(1000ULL);
    check(powMod(BigInt(2), BigInt(10), mod).toDec() == "24", "powMod small");

    BigInt m = BigInt(11ULL), inv;
    bool invOk = modInverse(BigInt(3), m, inv);
    check(invOk && cmp(inv, BigInt(4)) == 0, "modInverse small");
    check(cmp(modPos(mul(BigInt(3), inv), m), BigInt(1)) == 0, "modInverse verify");

    check(isProbablePrime(BigInt(97), 25), "isProbablePrime(97)");
    check(!isProbablePrime(BigInt(91), 25), "isProbablePrime(91)");
    check(nextPrime(BigInt(10)).toDec() == "11", "nextPrime");

    if (g_failed == 0) {
        std::printf("all basic checks passed (%d checks)\n", g_checks);
        return 0;
    }
    std::printf("%d of %d checks failed\n", g_failed, g_checks);
    return 1;
}