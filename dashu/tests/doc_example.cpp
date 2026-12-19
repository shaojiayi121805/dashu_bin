#include <cstdio>
#include "dashu.h"
using namespace gjbin;

int main() {
    BigInt m(1ULL);
    m.shlBitsInPlace(1023);
    m = addSmall(m, 12345);

    BigInt p = nextPrime(m);
    printf("p = %s\n", p.toDec().c_str());
    printf("is prime: %d\n", (int)isProbablePrime(p));

    BigInt g(std::string("12345678901234567890"));
    BigInt e(std::string("98765432109876543210"));
    BigInt c = powMod(g, e, p);
    printf("c = %s\n", c.toDec().c_str());

    BigInt inv;
    if (!modInverse(g, p, inv)) { puts("not invertible"); return 1; }
    BigInt chk = modPos(mul(modPos(g, p), inv), p);
    printf("g*inv mod p = %s\n", chk.toDec().c_str());

    BigInt x, y;
    BigInt gg = egcd(g, p, x, y);
    BigInt lhs = add(mul(g, x), mul(p, y));
    printf("egcd g=%s  identity holds=%d\n",
           gg.toDec().c_str(), (int)(lhs == gg));
    printf("nextprime(2)=%s\n", nextPrime(BigInt(2)).toDec().c_str());
    printf("mod(-3,5)=%s modPos(-3,5)=%s\n", mod(BigInt(-3),BigInt(5)).toDec().c_str(), modPos(BigInt(-3),BigInt(5)).toDec().c_str());
    printf("hex=%s\n", BigInt(std::string("0x1f2e3d")).toDec().c_str());
    return 0;
}
