#include "gj_isa.h"
#include <iostream>

static int fails = 0;
static void check(bool ok, const std::string &what) {
    if (!ok) { std::cout << "FAIL: " << what << "\n"; fails++; }
    else std::cout << "ok: " << what << "\n";
}

static void testEncoding(const gjisa::Module &m) {
    for (size_t i = 0; i < m.code.size(); i++) {
        gjisa::Instr a = m.code[i];
        gjisa::Instr b = gjisa::decode(gjisa::encode(a));
        if (a.op != b.op || a.x0 != b.x0 || a.x1 != b.x1 || a.x2 != b.x2 ||
            a.x3 != b.x3 || a.x4 != b.x4 || a.imm != b.imm) {
            check(false, "encoding roundtrip at " + std::to_string(i)); return;
        }
    }
    check(true, "encoding roundtrip (" + std::to_string(m.code.size()) + " instructions)");
}

static const char *PROG_SCALAR_LIMB = R"(
start:
  ldi s0, 123456789
  ldi s1, 987654321
  mul s2, s0, s1
  mulhi s3, s0, s1
  udivmod s4, s5, s2, s1
  outs s2
  outs s3
  outs s4
  outs s5

  ldi s7, 5
  mset m0, s7
  ldi s8, 64
  mshl m0, m0, s8
  ldi s9, 7
  mset m1, s9
  madd m0, m0, m1
  ldi s10, 3
  mmul1 m2, m0, s10
  mbitlen s11, m2
  outs s11
  mshr m3, m2, s8
  mlow s12, m3
  outs s12
  ldi s6, 4
  maddmul1 m4, m0, m1, s6
  mlow s13, m4
  outs s13
  msubmul1 m5, m0, m1, s6
  mlow s14, m5
  outs s14
  mgetbit s15, m2, s8
  outs s15
  mcmp s0, m0, m2
  halt
)";

static const char *PROG_LOOP = R"(
  ldi s0, 10
  ldi s1, 1
loop:
  mul s1, s1, s0
  ldi s2, 1
  sub s0, s0, s2
  ldi s3, 0
  cmp s0, s3
  jnz loop
  outs s1
  halt
)";

static const char *PROG_BIG = R"(
  bld b0, "123456789012345678901234567890"
  bld b1, "98765432109876543210"
  badd b2, b0, b1
  bmul b3, b0, b1
  bgcd b4, b0, b1
  begcd b5, b6, b7, b0, b1
  bmul b8, b0, b6
  bmul b9, b1, b7
  badd b10, b8, b9
  bld b11, "17"
  bld b12, "3"
  bmodinv b13, b12, b11
  bld b14, "10"
  bpowmod b15, b12, b14, b11
  outb b2
  outb b3
  outb b4
  outb b5
  outb b10
  outb b13
  outb b15
  bld b0, "1000000007"
  bisprime s0, b0
  outs s0
  bnextprime b1, b0
  outb b1
  halt
)";

int main() {
    using namespace gjisa;
    using namespace gjbin;
    {
        Module m = assemble(PROG_SCALAR_LIMB);
        testEncoding(m);
        VM vm; vm.mod = &m; vm.run();
        const char *expect[] = {
            "121932631112635269", "0", "123456789", "0", "68", "15", "35",
            "18446744073709551595", "1"
        };
        check(vm.out.size() == 9, "scalar/limb output count");
        for (size_t i = 0; i < 9 && i < vm.out.size(); i++)
            check(vm.out[i] == expect[i], std::string("scalar/limb out[") + std::to_string(i) + "]=" + vm.out[i]);
        check(vm.s[0] == (u64)-1, "mcmp m0<m2 returns -1");
        check(vm.ok, "msubmul1 non-negative ok flag");
        check(vm.m[0].size() == 2 && vm.m[0][0] == 7 && vm.m[0][1] == 5, "m0 limbs = [7,5]");
        check(vm.m[2].size() == 2 && vm.m[2][0] == 21 && vm.m[2][1] == 15, "m2 limbs = [21,15]");
    }
    {
        Module m = assemble(PROG_LOOP);
        VM vm; vm.mod = &m; vm.run();
        check(vm.out.size() == 1 && vm.out[0] == "3628800", "jump loop factorial 10 = 3628800");
    }
    {
        Module m = assemble(PROG_BIG);
        testEncoding(m);
        VM vm; vm.mod = &m;
        check(vm.ok, "initial ok flag");
        vm.run();
        BigInt a("123456789012345678901234567890");
        BigInt b("98765432109876543210");
        BigInt x, y;
        BigInt g = egcd(a, b, x, y);
        BigInt inv;
        bool invOk = modInverse(BigInt("3"), BigInt("17"), inv);
        std::vector<std::string> exp;
        exp.push_back(add(a, b).toDec());
        exp.push_back(mul(a, b).toDec());
        exp.push_back(gcd(a, b).toDec());
        exp.push_back(g.toDec());
        exp.push_back(add(mul(a, x), mul(b, y)).toDec());
        exp.push_back(invOk ? inv.toDec() : "0");
        exp.push_back(powMod(BigInt("3"), BigInt("10"), BigInt("17")).toDec());
        exp.push_back(isProbablePrime(BigInt("1000000007"), 25) ? "1" : "0");
        exp.push_back(nextPrime(BigInt("1000000007")).toDec());
        check(vm.out.size() == exp.size(), "bigint output count");
        for (size_t i = 0; i < exp.size() && i < vm.out.size(); i++)
            check(vm.out[i] == exp[i], std::string("bigint out[") + std::to_string(i) + "]=" + vm.out[i]);
    }
    std::cout << (fails == 0 ? "GJ-ISA ALL OK" : "GJ-ISA FAILED") << " fails=" << fails << "\n";
    return fails ? 1 : 0;
}