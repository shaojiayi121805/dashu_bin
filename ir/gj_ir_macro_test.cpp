// Compile-time override macro check (compiled with -DGJ_IR_MUL_SCHOOL_MAX_BITS=64)
#include "gj_ir.h"
#include <iostream>

int main() {
    int fails = 0;
    gjir::ThresholdConfig c;
    if (c.schoolMaxBits != 64) { std::cout << "FAIL default schoolMaxBits=" << c.schoolMaxBits << "\n"; fails++; }
    std::string reason;
    if (gjir::decideMulStrategy(64, c, reason) != gjir::MulStrategy::School) { std::cout << "FAIL 64 bits should be school: " << reason << "\n"; fails++; }
    if (reason.find("schoolMax(64)") == std::string::npos) { std::cout << "FAIL macro threshold not visible in reason: " << reason << "\n"; fails++; }
    if (gjir::decideMulStrategy(65, c, reason) != gjir::MulStrategy::Karatsuba) { std::cout << "FAIL 65 bits should be karatsuba: " << reason << "\n"; fails++; }
    // pass decision log uses the overridden macro boundary for a 100-bit constant mul
    std::string lit = "0x8" + std::string(23, '0'); // 96 bits
    std::string src = "module @m {\n  func @main() -> bigint {\n  ^entry:\n"
                      "    %a: bigint = bigint.const " + lit + "\n"
                      "    %b: bigint = bigint.const " + lit + "\n"
                      "    %r: bigint = bigint.mul %a, %b\n"
                      "    ret %r\n  }\n}\n";
    gjir::Module m = gjir::parseModule(src);
    gjir::PassOptions opt; gjir::PassReport rep;
    gjir::runPasses(m, opt, rep);
    const gjir::MulDecision *d = gjir::findMulDecision(rep, "@main", "%r");
    if (!d || d->strategy != gjir::MulStrategy::Karatsuba || d->bits != 96) {
        std::cout << "FAIL pass decision with overridden macro: " << (d ? d->reason : "none") << "\n";
        fails++;
    }
    if (fails == 0) { std::cout << "GJ_IR_V03_MACRO OK fails=0 schoolMaxBits=64\n"; return 0; }
    std::cout << "GJ_IR_V03_MACRO FAIL fails=" << fails << "\n";
    return 1;
}