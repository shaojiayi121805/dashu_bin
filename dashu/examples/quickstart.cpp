#include <cstdio>
#include <string>
#include "dashu.h"
using namespace gjbin;

int main() {
    BigInt a(std::string("123456789012345678901234567890"));
    BigInt b(std::string("98765432109876543210"));

    printf("a + b = %s\n", add(a, b).toDec().c_str());
    printf("a - b = %s\n", sub(a, b).toDec().c_str());
    printf("a * b = %s\n", mul(a, b).toDec().c_str());
    printf("a / b = %s\n", div(a, b).toDec().c_str());
    printf("a %% b = %s\n", mod(a, b).toDec().c_str());
    printf("isqrt(a) = %s\n", Isqrt(a).toDec().c_str());

    // Expression evaluator (exact integer / decimal / fraction)
    BigInt e = Eval("2^100 + 3 * 7");
    printf("Eval(2^100 + 3*7) = %s\n", e.toDec().c_str());
    printf("EvalStr(sqrt(2)) = %s\n", EvalStr("sqrt(2)", 30).c_str());

    // Optional CUDA backend: build dashu_cuda.dll first, then compile with
    //   -DGJBIN_ENABLE_CUDA=1
    // and call gjbin::Gpu::Enable() only when GPU acceleration is wanted.
    return 0;
}
