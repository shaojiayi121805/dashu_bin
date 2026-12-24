// v0.3 GJ-IR tests: covers IR-01..IR-11 (driver IR-12 is exercised by harness)
#include "gj_ir.h"
#include <iostream>
#include <sstream>

using namespace gjir;

static int gFails = 0;
static int gChecks = 0;
static void check(bool ok, const std::string &what, int line) {
    gChecks++;
    if (!ok) {
        gFails++;
        std::cout << "FAIL line " << line << ": " << what << "\n";
    }
}
#define CHECK(x) check((x), #x, __LINE__)
#define CHECK_MSG(x, msg) check((x), std::string(msg) + " :: " #x, __LINE__)

static std::string makeModule(const std::string &body, const std::string &consts = "") {
    return "module @t {\n" + consts + "  func @main() -> bigint {\n  ^entry:\n" + body + "    ret %r\n  }\n}\n";
}

static std::string powmodSample() {
    Builder b("powmod_demo");
    b.beginFunction("main", {}, Type::BigInt);
    b.addBlock("entry");
    std::string a = b.bigintConst("0x123456789abcdef123456789abcdef");
    std::string e = b.bigintConst("65537");
    std::string m = b.bigintConst("1000000007");
    std::string mm = b.bigintMul(a, a);
    std::string r = b.bigintPowmod(mm, e, m);
    b.emitRet(r);
    return b.dump();
}

static std::string hashConv(const std::string &s) {
    // FNV-1a 32-bit for compact output
    unsigned int h = 2166136261u;
    for (unsigned char c : s) { h ^= c; h *= 16777619u; }
    std::ostringstream o; o << std::hex << h;
    return o.str();
}

static bool runVm(const LowerResult &lr, std::string &outDec, std::string &err) {
    gjisa::VM vm;
    vm.maxSteps = 5000000;
    if (!vm.loadVerified(lr.mod, err)) return false;
    try { vm.run(); } catch (const std::exception &e) { err = std::string("vm exception: ") + e.what(); return false; }
    outDec = vm.b[0].toDec();
    return true;
}

static void expectParseError(const std::string &src, const std::string &substr, int line) {
    try {
        Module m = parseModule(src);
        check(false, "expected ParseError containing '" + substr + "' but parsed ok", line);
    } catch (const ParseError &e) {
        std::string msg = e.what();
        CHECK_MSG(msg.find("line ") != std::string::npos && msg.find(", col ") != std::string::npos, "parse error location: " + msg);
        CHECK_MSG(msg.find(substr) != std::string::npos, "parse error text: " + msg);
    }
}

static void expectVerifyError(const std::string &src, const std::string &substr, int line) {
    try {
        Module m = parseModule(src);
        auto errs = verifyModuleDetailed(m);
        bool found = false;
        std::string all;
        for (const auto &e : errs) { all += e + " | "; if (e.find(substr) != std::string::npos) found = true; }
        if (!found) check(false, "verify error '" + substr + "' not found in: " + all, line);
        else check(true, "verify negative", line);
    } catch (const std::exception &e) {
        check(false, std::string("unexpected parse exception: ") + e.what(), line);
    }
}

int main() {
    // ---------------- IR-01 spec sample: types, consts, ops, blocks ----------------
    std::string specSrc = R"IR(module @spec_sample {
  const @p : bigint = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F

  func @sample(%a: bigint, %b: bigint) -> bigint {
  ^entry:
    %x: bigint = bigint.mul %a, %b
    %y: i64 = bigint.cmp %x, @p
    %z: bigint = bigint.mod %x, @p
    %s: bigint = bigint.shl %z, %y
    %r: bigint = bigint.powmod %s, %a, @p
    ret %r
  }
}
)IR";
    {
        Module m = parseModule(specSrc);
        CHECK(verifyModule(m).empty());
        CHECK(m.consts.size() == 1 && m.funcs.size() == 1);
        CHECK(m.funcs[0].params.size() == 2);
        CHECK(m.funcs[0].blocks[0].insts.size() == 6);
        std::string p1 = printModule(m);
        CHECK(p1.find("bigint.powmod") != std::string::npos);
        CHECK(p1.find("bigint.shl") != std::string::npos);
        Module m2 = parseModule(p1);
        CHECK(printModule(m2) == p1);
    }
    // loop with block params: parse + verify + now lowered via general CFG lowering
    std::string loopSrc = R"IR(module @loop_demo {
  func @loop(%n: i64, %acc: bigint) -> bigint {
  ^entry:
    %zero: i64 = i64.const 0
    %c: bool = i64.eq %n, %zero
    br %c, ^exit(%acc), ^step(%n, %acc)
  ^step(%k: i64, %v: bigint):
    %one: i64 = i64.const 1
    %k2: i64 = i64.sub %k, %one
    %v2: bigint = bigint.add %v, %v
    %z: i64 = i64.const 0
    %c2: bool = i64.eq %k2, %z
    br %c2, ^exit(%v2), ^step(%k2, %v2)
  ^exit(%res: bigint):
    ret %res
  }
}
)IR";
    {
        Module m = parseModule(loopSrc);
        CHECK(verifyModule(m).empty());
        std::string p1 = printModule(m), p2 = printModule(parseModule(p1));
        CHECK(p1 == p2);
        Value vn; vn.type = Type::I64; vn.i64 = 3;
        Value va; va.type = Type::BigInt; va.bi = BigInt(1);
        LowerResult lr = lowerModule(m, "loop", {vn, va});
        CHECK(lr.ok);
        if (lr.ok) {
            std::string out, e;
            CHECK(runVm(lr, out, e));
            CHECK_MSG(out == "8", out);
        }
    }

    // ---------------- IR-02 parser/printer roundtrip + location errors ----------------
    {
        Module m = parseModule(powmodSample());
        std::string p1 = printModule(m);
        std::string p2 = printModule(parseModule(p1));
        CHECK(p1 == p2);
        CHECK(p1.find("bigint.mul") != std::string::npos);
        CHECK(p1.find("bigint.powmod") != std::string::npos);
        // comments / whitespace tolerate
        Module mc = parseModule("; comment\nmodule @c {\n} // tail\n");
        CHECK(printModule(mc) == "module @c {\n}\n");
    }
    expectParseError("module @t {\nfunc @main() -> bigint {\n^entry:\n%r: bigint = nope.add %a, %b\nret %r\n}\n}\n", "unknown op", __LINE__);
    expectParseError("module @t {\nfunc @main() -> bigint {\n^entry:\n%r: bogus = bigint.const 1\nret %r\n}\n}\n", "unknown type", __LINE__);
    expectParseError("module @t {\nfunc @main() -> bigint {\n^entry:\n%r: bigint = bigint.add %a\nret %r\n}\n}\n", "expects 2 operands", __LINE__);
    expectParseError("module @t {\nfunc @main() -> bigint {\n^entry:\n%r bigint = bigint.const 1\nret %r\n}\n}\n", "expected ':'", __LINE__);
    expectParseError("module @t {\nfunc @main() -> bigint {\n^entry:\n%r: bigint = bigint.const 1\nret %r\n}\n", "missing closing '}'", __LINE__);
    expectParseError("module @t {\nfunc @main() -> bigint {\n^entry:\n%r: bigint = bigint.const 1\n$bad\nret %r\n}\n}\n", "unexpected character", __LINE__);

    // ---------------- IR-03 verifier ----------------
    {
        Module m = parseModule(specSrc);
        CHECK(verifyModule(m).empty());
        Module l = parseModule(loopSrc);
        CHECK(verifyModule(l).empty());
        // unreachable block
        expectVerifyError("module @t {\nfunc @main() -> bigint {\n^entry:\n%x: bigint = bigint.const 1\nret %x\n^dead:\n%y: bigint = bigint.const 2\nret %y\n}\n}\n", "unreachable block", __LINE__);
        // duplicate SSA def
        expectVerifyError("module @t {\nfunc @main() -> bigint {\n^entry:\n%x: bigint = bigint.const 1\n%x: bigint = bigint.const 2\nret %x\n}\n}\n", "duplicate SSA definition", __LINE__);
        // undefined value
        expectVerifyError(makeModule("    %r: bigint = bigint.add %missing, %missing\n", ""), "undefined value", __LINE__);
        // dominance violation
        expectVerifyError(R"IR(module @t {
  func @main() -> bigint {
  ^entry:
    %c: bool = bool.const true
    br %c, ^left, ^right
  ^left:
    %x: bigint = bigint.const 1
    br ^join(%x)
  ^right:
    %y: bigint = bigint.add %x, %x
    br ^join(%y)
  ^join(%p: bigint):
    ret %p
  }
}
)IR", "dominance violation", __LINE__);
        // type mismatch
        expectVerifyError(makeModule("    %a: i64 = i64.const 1\n    %r: bigint = bigint.add %a, %a\n", ""), "operand type mismatch", __LINE__);
        // result type mismatch
        expectVerifyError(makeModule("    %a: bigint = bigint.const 1\n    %r: i64 = bigint.add %a, %a\n", ""), "result type mismatch", __LINE__);
        // block arg count mismatch
        expectVerifyError(R"IR(module @t {
  func @main() -> bigint {
  ^entry:
    %x: bigint = bigint.const 1
    br ^join(%x, %x)
  ^join(%p: bigint):
    ret %p
  }
}
)IR", "expects 1 arguments, got 2", __LINE__);
        // block arg type mismatch
        expectVerifyError(R"IR(module @t {
  func @main() -> bigint {
  ^entry:
    %x: i64 = i64.const 1
    br ^join(%x)
  ^join(%p: bigint):
    ret %p
  }
}
)IR", "block argument type mismatch", __LINE__);
        // no terminator
        expectVerifyError("module @t {\nfunc @main() -> bigint {\n^entry:\n%x: bigint = bigint.const 1\n}\n}\n", "has no terminator", __LINE__);
        // instruction after terminator
        expectVerifyError("module @t {\nfunc @main() -> bigint {\n^entry:\n%x: bigint = bigint.const 1\nret %x\n%y: bigint = bigint.const 2\n}\n}\n", "instruction after terminator", __LINE__);
        // duplicate block label
        expectVerifyError("module @t {\nfunc @main() -> bigint {\n^entry:\n%x: bigint = bigint.const 1\nret %x\n^entry:\nret %x\n}\n}\n", "duplicate block label", __LINE__);
        // wrong ret type
        expectVerifyError(makeModule("    %r: i64 = i64.const 1\n", ""), "ret type mismatch", __LINE__);
        // use before def
        expectVerifyError("module @t {\nfunc @main() -> bigint {\n^entry:\n%r: bigint = bigint.add %x, %x\n%x: bigint = bigint.const 1\nret %r\n}\n}\n", "use before definition", __LINE__);
        // unknown attribute
        expectVerifyError(makeModule("    %r: bigint = bigint.const 1 [bogus]\n", ""), "unknown attribute", __LINE__);
        // undefined global constant
        expectVerifyError(makeModule("    %r: bigint = bigint.add @nope, @nope\n", ""), "undefined constant", __LINE__);
        // entry block params forbidden
        expectVerifyError("module @t {\nfunc @main() -> bigint {\n^entry(%p: bigint):\nret %p\n}\n}\n", "entry block must not declare block parameters", __LINE__);
        // bad literal
        expectParseError(makeModule("    %r: bigint = bigint.const 12zz\n", ""), "bad numeric literal", __LINE__);
        // first block must be ^entry
        expectVerifyError("module @t {\nfunc @main() -> bigint {\n^start:\n%x: bigint = bigint.const 1\nret %x\n}\n}\n", "first block must be named ^entry", __LINE__);
    }

    // ---------------- IR-04 builder API + dump ----------------
    std::string builtSrc;
    {
        Builder b("builder_demo");
        b.beginFunction("main", {}, Type::BigInt);
        b.addBlock("entry");
        std::string a = b.bigintConst("12345678901234567890");
        std::string c = b.bigintConst("98765432109876543210");
        std::string m = b.bigintMul(a, c);
        std::string md = b.bigintConst("1000000007");
        std::string e = b.bigintConst("65537");
        std::string r = b.bigintPowmod(m, e, md);
        b.emitRet(r);
        builtSrc = b.dump();
        CHECK(builtSrc.find("bigint.mul") != std::string::npos);
        CHECK(builtSrc.find("bigint.powmod") != std::string::npos);
        Module pm = parseModule(builtSrc);
        CHECK(verifyModule(pm).empty());
        std::string err;
        std::string got = evalToDec(pm, "main", err);
        CHECK(err.empty());
        BigInt expect = gjbin::powMod(gjbin::mul(BigInt("12345678901234567890"), BigInt("98765432109876543210")),
                                      BigInt("65537"), BigInt("1000000007"));
        CHECK(got == expect.toDec());
    }

    // ---------------- IR-05 naive lowering + VM vs host gjbin ----------------
    {
        // mul
        std::string src = makeModule("    %a: bigint = bigint.const 123456789012345678901234567890\n"
                                     "    %b: bigint = bigint.const 987654321098765432109876543210\n"
                                     "    %r: bigint = bigint.mul %a, %b\n", "");
        Module m = parseModule(src);
        CHECK(verifyModule(m).empty());
        std::string err;
        std::string host = evalToDec(m, "main", err);
        CHECK(err.empty());
        LowerResult lr = lowerModule(m);
        CHECK(lr.ok);
        if (lr.ok) {
            std::string vmOut, verr;
            CHECK(runVm(lr, vmOut, verr));
            CHECK(vmOut == host);
            CHECK(vmOut == gjbin::mul(BigInt("123456789012345678901234567890"), BigInt("987654321098765432109876543210")).toDec());
            gjisa::Module assembled = gjisa::assemble(lr.asmText);
            gjisa::VM vm2; std::string e2;
            CHECK(vm2.loadVerified(assembled, e2));
            vm2.run();
            CHECK(vm2.b[0].toDec() == host);
        }
        // powmod + mod + sub + add
        Module pm = parseModule(powmodSample());
        std::string hostP = evalToDec(pm, "main", err);
        CHECK(err.empty());
        LowerResult lp = lowerModule(pm);
        CHECK(lp.ok);
        if (lp.ok) { std::string vo, ve; CHECK(runVm(lp, vo, ve)); CHECK(vo == hostP); }
        // shl / shr / cmp
        {
            Builder b("shift_cmp");
            b.beginFunction("main", {}, Type::BigInt);
            b.addBlock("entry");
            std::string a = b.bigintConst("0x123456789abcdef");
            std::string k = b.i64Const(13);
            std::string sh = b.bigintShl(a, k);
            std::string k2 = b.i64Const(5);
            std::string sr = b.emit("bigint.shr", {sh, k2}, Type::BigInt);
            std::string c = b.bigintCmp(sr, a);
            std::string r = b.emit("bigint.add", {sr, a}, Type::BigInt);
            (void)c;
            b.emitRet(r);
            Module m = parseModule(b.dump());
            CHECK(verifyModule(m).empty());
            std::string hs = evalToDec(m, "main", err);
            CHECK(err.empty());
            LowerResult lr = lowerModule(m);
            CHECK(lr.ok);
            if (lr.ok) { std::string vo, ve; CHECK(runVm(lr, vo, ve)); CHECK(vo == hs); }
        }
        // add_chain + neg + global const
        {
            std::string src = R"IR(module @chain_demo {
  const @g : bigint = 1000
  func @main() -> bigint {
  ^entry:
    %a: bigint = bigint.const 111111111111111111111111111111
    %b: bigint = bigint.const 222222222222222222222222222222
    %c: bigint = bigint.const 333333333333333333333333333333
    %d: bigint = bigint.const 444444444444444444444444444444
    %s: bigint = bigint.add_chain %a, %b, %c, %d, @g
    %r: bigint = bigint.neg %s
    ret %r
  }
}
)IR";
            Module m = parseModule(src);
            CHECK(verifyModule(m).empty());
            std::string hs = evalToDec(m, "main", err);
            CHECK(err.empty());
            LowerResult lr = lowerModule(m);
            CHECK(lr.ok);
            if (lr.ok) { std::string vo, ve; CHECK(runVm(lr, vo, ve)); CHECK(vo == hs); }
        }
        // register pressure error (17 live bigints in a sum chain? consts are independent then used later -> >16)
        {
            std::ostringstream body;
            for (int i = 0; i < 17; i++) body << "    %a" << i << ": bigint = bigint.const " << (i + 1000) << "\n";
            body << "    %r: bigint = bigint.add_chain";
            for (int i = 0; i < 17; i++) body << " %a" << i;
            body << "\n";
            std::string src = makeModule(body.str());
            Module m = parseModule(src);
            CHECK(verifyModule(m).empty());
            LowerResult lr = lowerModule(m);
            CHECK(!lr.ok);
            CHECK(lr.error.find("register pressure exceeds 16") != std::string::npos);
        }
        // unsupported scalar op error is explicit
        {
            Builder b("unsup");
            b.beginFunction("main", {}, Type::BigInt);
            b.addBlock("entry");
            std::string a = b.bigintConst("1"), c = b.bigintConst("2");
            std::string s = b.emit("i64.add", {a, c}, Type::I64); // invalid types -> verification fails
            (void)s;
            b.emitRet(a);
            Module m = parseModule(b.dump());
            CHECK(!verifyModule(m).empty());
        }
    }

    // ---------------- IR-06 threshold analysis ----------------
    {
        ThresholdConfig def;
        std::string reason;
        CHECK(decideMulStrategy(1, def, reason) == MulStrategy::School);
        CHECK(decideMulStrategy(1024, def, reason) == MulStrategy::School);
        CHECK(decideMulStrategy(1025, def, reason) == MulStrategy::Karatsuba);
        CHECK(decideMulStrategy(4096, def, reason) == MulStrategy::Karatsuba);
        CHECK(decideMulStrategy(4097, def, reason) == MulStrategy::Toom);
        CHECK(decideMulStrategy(16384, def, reason) == MulStrategy::Toom);
        CHECK(decideMulStrategy(16385, def, reason) == MulStrategy::FFT);
        ThresholdConfig lowCache = def; lowCache.cacheKB = 128;
        CHECK(decideMulStrategy(4097, lowCache, reason) == MulStrategy::FFT);
        CHECK(reason.find("cache<256KB") != std::string::npos);
        ThresholdConfig t32 = def; t32.targetBits = 32;
        CHECK(decideMulStrategy(4097, t32, reason) == MulStrategy::FFT);
        CHECK(reason.find("target<=32") != std::string::npos);
        ThresholdConfig ov = def; ov.overrideStrategy = (int)MulStrategy::School;
        CHECK(decideMulStrategy(100000, ov, reason) == MulStrategy::School);
        CHECK(reason.find("override=school") != std::string::npos);
        // pass decision log on module with 512-bit and 2048-bit multiplications
        std::string s512 = "0x8" + std::string(127, '0'); // 509 bits
        std::string s2048 = "0x8" + std::string(511, '0'); // 2045 bits
        std::string src = "module @thr {\n  func @main() -> bigint {\n  ^entry:\n"
                          "    %a: bigint = bigint.const " + s512 + "\n"
                          "    %b: bigint = bigint.const " + s512 + "\n"
                          "    %p: bigint = bigint.mul %a, %b\n"
                          "    %c: bigint = bigint.const " + s2048 + "\n"
                          "    %r: bigint = bigint.mul %c, %c\n"
                          "    ret %r\n  }\n}\n";
        Module m = parseModule(src);
        CHECK(verifyModule(m).empty());
        PassOptions opt;
        PassReport rep;
        runPasses(m, opt, rep);
        CHECK(rep.mulDecisions.size() == 2);
        const MulDecision *d1 = findMulDecision(rep, "@main", "%p");
        const MulDecision *d2 = findMulDecision(rep, "@main", "%r");
        CHECK(d1 && d1->strategy == MulStrategy::School);
        CHECK(d2 && d2->strategy == MulStrategy::Karatsuba);
        bool hasLog = false;
        for (const auto &l : rep.lines) if (l.find("[threshold]") != std::string::npos && l.find("strategy=karatsuba") != std::string::npos) hasLog = true;
        CHECK(hasLog);
        // override strategy via config affects decisions
        Module m2 = parseModule(src);
        PassOptions opt2; opt2.thr.overrideStrategy = (int)MulStrategy::FFT;
        PassReport rep2;
        runPasses(m2, opt2, rep2);
        const MulDecision *d3 = findMulDecision(rep2, "@main", "%p");
        CHECK(d3 && d3->strategy == MulStrategy::FFT);
    }

    // ---------------- IR-07 carry chain fusion ----------------
    {
        std::string src = R"IR(module @carry {
  func @main() -> bigint {
  ^entry:
    %a: bigint = bigint.const 111111111111111111111111111111111111111111
    %b: bigint = bigint.const 222222222222222222222222222222222222222222
    %c: bigint = bigint.const 333333333333333333333333333333333333333333
    %d: bigint = bigint.const 444444444444444444444444444444444444444444
    %t1: bigint = bigint.add %a, %b
    %t2: bigint = bigint.add %t1, %c
    %r: bigint = bigint.add %t2, %d
    ret %r
  }
}
)IR";
        Module before = parseModule(src);
        LowerResult lo = lowerModule(before);
        CHECK(lo.ok);
        std::string err;
        std::string beforeVal = evalToDec(before, "main", err);
        CHECK(err.empty());
        CHECK(before.funcs[0].blocks[0].insts.size() == 8);
        PassOptions opt; PassReport rep;
        runPasses(before, opt, rep);
        std::string afterVal = evalToDec(before, "main", err);
        CHECK(err.empty());
        CHECK(afterVal == beforeVal);
        CHECK(before.funcs[0].blocks[0].insts.size() == 6);
        CHECK(rep.carryChains == 1 && rep.carryRemoved == 2);
        int chainOps = 0;
        for (const auto &in : before.funcs[0].blocks[0].insts) if (in.op == "bigint.add_chain") chainOps++;
        CHECK(chainOps == 1);
        std::string txt = printModule(before);
        CHECK(txt.find("bigint.add_chain") != std::string::npos);
        CHECK(txt.find("%r") != std::string::npos);
        bool log = false;
        for (const auto &l : rep.lines) if (l.find("[carry]") != std::string::npos && l.find("removed=2") != std::string::npos) log = true;
        CHECK(log);
        // lowering fused program works too
        LowerResult lr = lowerModule(before);
        CHECK(lr.ok);
        if (lr.ok) {
            CHECK(lr.mod.code.size() < lo.mod.code.size());
            bool hasBadd3 = false;
            for (const auto &ci : lr.mod.code) if (ci.op == gjisa::OP_BADD3) hasBadd3 = true;
            CHECK(hasBadd3);
            std::string vo, ve; CHECK(runVm(lr, vo, ve)); CHECK(vo == beforeVal);
        }
        // only two adds: not fused
        Module two = parseModule(R"IR(module @two {
  func @main() -> bigint {
  ^entry:
    %a: bigint = bigint.const 1
    %b: bigint = bigint.const 2
    %c: bigint = bigint.const 3
    %t: bigint = bigint.add %a, %b
    %r: bigint = bigint.add %t, %c
    ret %r
  }
}
)IR");
        PassReport rep2;
        runPasses(two, opt, rep2);
        CHECK(rep2.carryChains == 0);
        int chains2 = 0;
        for (const auto &in : two.funcs[0].blocks[0].insts) if (in.op == "bigint.add_chain") chains2++;
        CHECK(chains2 == 0);
    }

    // ---------------- IR-08 Montgomery insertion ----------------
    {
        Builder b("mont");
        b.beginFunction("main", {}, Type::BigInt);
        b.addBlock("entry");
        std::string base = b.bigintConst("123456789");
        std::string e = b.bigintConst("65537");
        std::string mod = b.bigintConst("1000000007");
        std::string p = b.bigintPowmod(base, e, mod);
        b.emitRet(p);
        Module orig = parseModule(b.dump());
        std::string err;
        std::string hostNormal = evalToDec(orig, "main", err);
        CHECK(err.empty());
        Module m = parseModule(b.dump());
        PassOptions opt;
        PassReport rep;
        runPasses(m, opt, rep);
        bool sawMont = false;
        for (const auto &in : m.funcs[0].blocks[0].insts)
            if (in.op == "bigint.mont_powmod" && hasAttr(in, "mont-combo")) sawMont = true;
        CHECK(sawMont);
        CHECK(rep.montRecognized == 1 && rep.montCombo == 1 && rep.montHw == 0);
        std::string hostMont = evalToDec(m, "main", err);
        CHECK(err.empty());
        CHECK(hostMont == hostNormal);
        LowerResult lr = lowerModule(m);
        CHECK(lr.ok);
        if (lr.ok) {
            std::string vo, ve;
            CHECK(runVm(lr, vo, ve));
            CHECK(vo == hostNormal);
            bool note = false;
            for (const auto &n : lr.notes) if (n.find("combo") != std::string::npos) note = true;
            CHECK(note);
        }
        bool log = false;
        for (const auto &l : rep.lines) if (l.find("[mont]") != std::string::npos && l.find("combo") != std::string::npos) log = true;
        CHECK(log);
        // montAvailable flag: marked hw but still combo lowerable (honest)
        Module mh = parseModule(b.dump());
        PassOptions oh; oh.montAvailable = true;
        PassReport rh; runPasses(mh, oh, rh);
        CHECK(rh.montHw == 1 && rh.montCombo == 0);
        LowerResult lh = lowerModule(mh);
        CHECK(lh.ok);
        if (lh.ok) { std::string vo, ve; CHECK(runVm(lh, vo, ve)); CHECK(vo == hostNormal); }
    }

    // ---------------- IR-09 NTT planning ----------------
    {
        std::string s2048 = "0x8" + std::string(511, '0'); // 2048 bits
        std::string s8192 = "0x8" + std::string(2047, '0'); // 8192 bits
        std::string s512 = "0x8" + std::string(127, '0');
        std::string src = "module @ntt {\n  func @main() -> bigint {\n  ^entry:\n"
                          "    %a: bigint = bigint.const " + s2048 + "\n"
                          "    %b: bigint = bigint.const " + s2048 + "\n"
                          "    %m1: bigint = bigint.mul %a, %b\n"
                          "    %c: bigint = bigint.const " + s8192 + "\n"
                          "    %m2: bigint = bigint.mul %c, %c\n"
                          "    %d: bigint = bigint.const " + s512 + "\n"
                          "    %m3: bigint = bigint.mul %d, %d\n"
                          "    %r: bigint = bigint.add %m1, %m2\n"
                          "    ret %r\n  }\n}\n";
        Module m = parseModule(src);
        CHECK(verifyModule(m).empty());
        PassOptions opt; PassReport rep;
        runPasses(m, opt, rep);
        CHECK(rep.nttPlans.size() == 3);
        const NttPlan *p1 = findNttPlan(rep, "@main", "%m1");
        const NttPlan *p2 = findNttPlan(rep, "@main", "%m2");
        const NttPlan *p3 = findNttPlan(rep, "@main", "%m3");
        CHECK(p1 && p1->useNtt && p1->nttLen == 4096 && p1->twiddleEntries == 2048 && p1->constPoolAdd == 1);
        CHECK(p2 && !p2->useNtt && p2->reason.find("exceeds maxDim") != std::string::npos && p2->fallback == MulStrategy::Toom);
        CHECK(p3 && !p3->useNtt && p3->reason.find("below nttMinBits") != std::string::npos);
        CHECK(rep.nttPlanned == 1 && rep.nttFallback == 2);
        bool logNtt = false, logFb = false;
        for (const auto &l : rep.lines) {
            if (l.find("[ntt]") != std::string::npos && l.find("decision=NTT") != std::string::npos && l.find("twiddleTableEntries=2048") != std::string::npos) logNtt = true;
            if (l.find("[ntt]") != std::string::npos && l.find("decision=fallback") != std::string::npos) logFb = true;
        }
        CHECK(logNtt && logFb);
        // const pool capacity fallback
        Module mc = parseModule(src);
        PassOptions oc; oc.ntt.constPoolCapacity = 0;
        PassReport rc; runPasses(mc, oc, rc);
        const NttPlan *pc1 = findNttPlan(rc, "@main", "%m1");
        CHECK(pc1 && !pc1->useNtt && pc1->reason.find("const_pool_capacity") != std::string::npos);
        // lowering still works (NTT plan is a decision, bigint.mul -> bmul)
        LowerResult lr = lowerModule(m);
        CHECK(lr.ok);
    }

    // ---------------- IR-10 memory layout / blocking ----------------
    {
        LayoutConfig c;
        LayoutDecision d = resolveLayout(c);
        CHECK(!d.fallback && d.limbBits == 64 && d.alignBytes == 8 && d.blocking == 64);
        LayoutConfig c2 = c; c2.blocking = 128; c2.cacheKB = 256;
        d = resolveLayout(c2);
        CHECK(!d.fallback && d.blocking == 128);
        LayoutConfig c3 = c; c3.blocking = 3;
        d = resolveLayout(c3);
        CHECK(d.fallback && d.blocking == 64 && d.reason.find("invalid blocking") != std::string::npos);
        LayoutConfig c4 = c; c4.blocking = 128; c4.cacheKB = 64;
        d = resolveLayout(c4);
        CHECK(d.fallback && d.blocking == 32 && d.reason.find("cacheKB<128") != std::string::npos);
        LayoutConfig c5 = c; c5.alignBytes = 12;
        d = resolveLayout(c5);
        CHECK(d.fallback && d.alignBytes == 8);
        LayoutConfig c6 = c; c6.limbBits = 16;
        d = resolveLayout(c6);
        CHECK(d.fallback && d.limbBits == 64);
        // pass log
        Module m = parseModule(powmodSample());
        PassOptions opt; opt.layout.blocking = 128;
        PassReport rep; runPasses(m, opt, rep);
        CHECK(rep.layoutDecision.blocking == 128);
        bool log = false;
        for (const auto &l : rep.lines) if (l.find("[layout]") != std::string::npos && l.find("blocking=128") != std::string::npos) log = true;
        CHECK(log);
    }

    // ---------------- IR-11 parallel annotation ----------------
    {
        std::string s2048 = "0x8" + std::string(511, '0');
        std::string s512 = "0x8" + std::string(127, '0');
        std::string src = "module @par {\n  func @main() -> bigint {\n  ^entry:\n"
                          "    %a: bigint = bigint.const " + s2048 + "\n"
                          "    %b: bigint = bigint.const " + s2048 + "\n"
                          "    %big: bigint = bigint.mul %a, %b\n"
                          "    %c: bigint = bigint.const " + s512 + "\n"
                          "    %d: bigint = bigint.const " + s512 + "\n"
                          "    %small: bigint = bigint.mul %c, %d\n"
                          "    %r: bigint = bigint.add %big, %small\n"
                          "    ret %r\n  }\n}\n";
        Module m = parseModule(src);
        std::string err;
        std::string hostVal = evalToDec(m, "main", err);
        CHECK(err.empty());
        PassOptions opt; PassReport rep;
        runPasses(m, opt, rep);
        CHECK(rep.parallelMarked == 1);
        bool bigParallel = false, smallParallel = false;
        for (const auto &in : m.funcs[0].blocks[0].insts) {
            if (in.result == "%big" && in.op == "bigint.mul" && hasAttr(in, "parallel")) bigParallel = true;
            if (in.result == "%small" && hasAttr(in, "parallel")) smallParallel = true;
        }
        CHECK(bigParallel && !smallParallel);
        std::string txt = printModule(m);
        CHECK(txt.find("%big: bigint = bigint.mul %a, %b [ntt] [nttN64] [parallel]") != std::string::npos);
        // roundtrip attr
        Module m2 = parseModule(txt);
        CHECK(verifyModule(m2).empty());
        CHECK(printModule(m2) == txt);
        // serial lowering still correct and notes ignored parallel
        std::string hostOpt = evalToDec(m2, "main", err);
        CHECK(err.empty());
        CHECK(hostOpt == hostVal);
        LowerResult lr = lowerModule(m2);
        CHECK(lr.ok);
        if (lr.ok) {
            std::string vo, ve;
            CHECK(runVm(lr, vo, ve));
            CHECK(vo == hostVal);
            bool note = false;
            for (const auto &n : lr.notes) if (n.find("parallel") != std::string::npos) note = true;
            CHECK(note);
        }
    }

    // ---------------- summary ----------------
    if (gFails == 0) {
        std::cout << "GJ_IR_V03 OK fails=0 checks=" << gChecks << "\n";
        return 0;
    }
    std::cout << "GJ_IR_V03 FAIL fails=" << gFails << " checks=" << gChecks << "\n";
    return 1;
}

