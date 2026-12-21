// P4 DSL runtime + JIT tests: parity, runtime args, negatives, fallback, random differential, GJB runtime.
#include "gj_dsl_runtime.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using gjrt::BigInt;
using gjrt::DslRuntime;
using gjrt::ExecMode;
using gjrt::RunOptions;
using gjrt::RunResult;

static int gChecks = 0, gFails = 0;

static void expect(bool cond, const std::string &msg) {
    gChecks++;
    if (!cond) {
        gFails++;
        std::printf("FAIL: %s\n", msg.c_str());
    }
}

static bool readFile(const std::string &path, std::string &out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss; ss << f.rdbuf(); out = ss.str();
    return true;
}

static bool sameResult(const RunResult &a, const RunResult &b) {
    return a.ok == b.ok && a.value.toDec() == b.value.toDec();
}

static void checkCall(DslRuntime &rt, const std::string &fn, const std::vector<BigInt> &args,
                      const std::string &label) {
    RunOptions io; io.mode = ExecMode::Interp;
    RunOptions jo; jo.mode = ExecMode::Jit;
    RunResult ri = rt.call(fn, args, io);
    RunResult rj = rt.call(fn, args, jo);
    expect(ri.ok, label + ": interp ok (" + ri.error + ")");
    expect(rj.ok, label + ": jit ok (" + rj.error + ")");
    expect(sameResult(ri, rj), label + ": interp==jit result");
#if defined(__x86_64__) || defined(_M_X64)
    expect(rj.usedJit, label + ": usedJit true");
    expect(!ri.usedJit, label + ": interp usedJit false");
    expect(rj.codeBytes > 0, label + ": codeBytes > 0");
#endif
    expect(ri.ops == rj.ops, label + ": ops parity");
}

static BigInt evalRefPoly(const BigInt &x) {
    BigInt a = gjbin::mul(x, x);
    BigInt b = gjbin::mul(a, x);
    return gjbin::add(gjbin::add(gjbin::add(b, a), x), BigInt(1));
}

static uint64_t rngState = 0x9e3779b97f4a7c15ULL;
static uint64_t rnd() {
    rngState ^= rngState << 7; rngState ^= rngState >> 9; rngState ^= rngState << 8;
    return rngState;
}

// Generate a random straight-line expression string and its reference value.
struct Gen { std::string s; BigInt v; };
static Gen genExpr(int depth, const BigInt &a, const BigInt &b) {
    if (depth <= 0 || (rnd() % 4) == 0) {
        if (rnd() % 3 == 0) return {"a", a};
        if (rnd() % 2 == 0) return {"b", b};
        int v = (int)(rnd() % 201) - 100;
        return {std::to_string(v), BigInt(v)};
    }
    Gen l = genExpr(depth - 1, a, b);
    Gen r = genExpr(depth - 1, a, b);
    int op = (int)(rnd() % 3);
    if (op == 0) return {"(" + l.s + " + " + r.s + ")", gjbin::add(l.v, r.v)};
    if (op == 1) return {"(" + l.s + " - " + r.s + ")", gjbin::sub(l.v, r.v)};
    return {"(" + l.s + " * " + r.s + ")", gjbin::mul(l.v, r.v)};
}

static std::string manyParamsSrc(size_t n, bool addOne) {
    std::string src;
    src.reserve(64 + n * 16);
    src = "module Many;\nfn f(";
    for (size_t i = 0; i < n; i++) {
        if (i) src += ", ";
        src += "p" + std::to_string(i) + ": bigint";
    }
    src += ") -> bigint { return p0";
    if (addOne) src += " + 1";
    src += "; }\nfn main() -> bigint { return 0; }\n";
    return src;
}

static std::string nestedParenSrc(size_t n) {
    std::string src = "module Nest;\nfn main() -> bigint { return ";
    src.append(n, '(');
    src += "1";
    src.append(n, ')');
    src += "; }\n";
    return src;
}

int main() {
    const std::string exDir = "../v10/examples/";
    const char *examples[5] = {"mul_add.gj", "powmod_builtin.gj", "rsa_like.gj",
                               "sub_chain.gj", "function_calls.gj"};
    const char *goldens[5] = {
        "1097393689176954732318930041160754458164008230452999588477363",
        "688423210",
        "78167350794855861796154949602490019989672064825500128180802666878635096222757",
        "123456787",
        "152415787532388367501905199875019051902"
    };
    for (int i = 0; i < 5; i++) {
        std::string src;
        expect(readFile(exDir + examples[i], src), std::string("read ") + examples[i]);
        DslRuntime rt; std::string err;
        expect(rt.load(src, err), std::string("load ") + examples[i] + " " + err);
        checkCall(rt, "main", {}, examples[i]);
        RunResult r = rt.call("main", {}, RunOptions());
        expect(r.ok && r.value.toDec() == goldens[i], std::string("golden ") + examples[i]);
    }

    // Parameterized main + helper call + negative/zero/huge args.
    const std::string paramSrc =
        "module Param;\n"
        "fn poly(x: bigint) -> bigint {\n"
        "  let xx: bigint = x * x;\n"
        "  let xxx: bigint = xx * x;\n"
        "  return xxx + xx + x + 1;\n"
        "}\n"
        "fn main(x: bigint, y: bigint) -> bigint {\n"
        "  return poly(x) + poly(y);\n"
        "}\n";
    {
        DslRuntime rt; std::string err;
        expect(rt.load(paramSrc, err), "load param program: " + err);
        std::vector<std::pair<std::string, std::string> > cases = {
            {"0", "0"}, {"1", "2"}, {"-7", "5"}, {"12345678901234567890", "-42"}
        };
        for (auto &c : cases) {
            BigInt x(c.first), y(c.second);
            std::vector<BigInt> args = {x, y};
            BigInt want = gjbin::add(evalRefPoly(x), evalRefPoly(y));
            checkCall(rt, "main", args, "param main " + c.first + "," + c.second);
            RunResult rj = rt.call("main", args, RunOptions());
            expect(rj.ok && rj.value.toDec() == want.toDec(), "param main value");
        }
        // Direct call of a non-main function with runtime args.
        BigInt x("999999999999999999999999999999999999"), y("12345");
        std::vector<BigInt> args = {x, y};
        checkCall(rt, "main", args, "param main huge");
        std::vector<BigInt> onearg = {x};
        checkCall(rt, "poly", onearg, "direct poly");
        RunResult rp = rt.call("poly", onearg, RunOptions());
        expect(rp.ok && rp.value.toDec() == evalRefPoly(x).toDec(), "direct poly value");

        // Old v1.0 compiler checker still rejects parameterized main by default.
        bool oldRejected = false;
        try {
            gjdsl::Program p = gjdsl::parseProgram(paramSrc);
            gjdsl::checkProgram(p);
        } catch (const gjdsl::DslError &) { oldRejected = true; }
        expect(oldRejected, "v1.0 checkProgram still rejects parameterized main");

        // Runtime errors.
        RunResult bad1 = rt.call("main", onearg, RunOptions());
        expect(!bad1.ok && bad1.error.find("expects 2 arguments") != std::string::npos, "wrong argc error");
        RunResult bad2 = rt.call("nope", {}, RunOptions());
        expect(!bad2.ok && bad2.error.find("unknown function") != std::string::npos, "unknown fn error");
        RunOptions lim; lim.maxOps = 1;
        RunResult bad3 = rt.call("main", args, lim);
        expect(!bad3.ok && bad3.error.find("op limit") != std::string::npos, "maxOps error");

        // Fallback behavior.
        RunOptions ib; ib.mode = ExecMode::Interp;
        RunResult rib = rt.call("main", args, ib);
        RunOptions fb; fb.mode = ExecMode::Auto; fb.forceCompileFail = true;
        RunResult rf = rt.call("main", args, fb);
        expect(rf.ok && !rf.usedJit && rib.ok && rf.value.toDec() == rib.value.toDec(), "Auto forced-fail falls back to interp");
        RunOptions fj; fj.mode = ExecMode::Jit; fj.forceCompileFail = true;
        RunResult rfj = rt.call("main", args, fj);
        expect(!rfj.ok && rfj.error.find("forced") != std::string::npos, "Jit forced-fail reports error");
#if defined(__x86_64__) || defined(_M_X64)
        std::string perr;
        expect(rt.precompile("main", perr), "precompile main: " + perr);
#endif
    }

    // Builtins, unary neg, operator precedence.
    {
        const std::string src =
            "module Bi;\n"
            "fn f(a: bigint, b: bigint, m: bigint) -> bigint {\n"
            "  let x: bigint = add(a, b) * 2 - -3;\n"
            "  let y: bigint = powmod(a, b, m);\n"
            "  return sub(x, y);\n"
            "}\n"
            "fn main() -> bigint { return 0; }\n";
        DslRuntime rt; std::string err;
        expect(rt.load(src, err), "load builtins: " + err);
        std::vector<BigInt> args = {BigInt(2), BigInt(10), BigInt(1000)};
        checkCall(rt, "f", args, "builtins powmod");
        RunResult r = rt.call("f", args, RunOptions());
        expect(r.ok && r.value.toDec() == "3", "builtins value 3 (x=27, y=24)");
    }

    // Random differential: DSL vs direct BigInt reference, JIT vs interp.
    for (int seed = 0; seed < 60; seed++) {
        rngState = 0x9e3779b97f4a7c15ULL + (uint64_t)seed * 0x100000001b3ULL;
        BigInt a((long long)((int)(rnd() % 2001) - 1000));
        BigInt b((long long)((int)(rnd() % 2001) - 1000));
        if (seed % 10 == 0) {
            a = BigInt("1234567890123456789012345678901234567890");
            b = BigInt("-987654321098765432109876543210");
        }
        Gen e = genExpr(5, a, b);
        const std::string src =
            "module R;\nfn main(a: bigint, b: bigint) -> bigint { return " + e.s + "; }\n";
        DslRuntime rt; std::string err;
        if (!rt.load(src, err)) {
            expect(false, "random load: " + err);
            continue;
        }
        std::vector<BigInt> args = {a, b};
        RunOptions io; io.mode = ExecMode::Interp;
        RunOptions jo; jo.mode = ExecMode::Jit;
        RunResult ri = rt.call("main", args, io);
        RunResult rj = rt.call("main", args, jo);
        bool ok = ri.ok && rj.ok && ri.value.toDec() == e.v.toDec() &&
                  rj.value.toDec() == e.v.toDec() && rj.usedJit;
        expect(ok, "random seed " + std::to_string(seed));
    }

    // powmod runtime error reasons must match interpreter exactly in JIT.
    {
        const std::string src =
            "module Err;\n"
            "fn f(a: bigint, b: bigint, m: bigint) -> bigint { return powmod(a, b, m); }\n"
            "fn main() -> bigint { return 0; }\n";
        struct ErrCase { const char *a; const char *b; const char *m; const char *needle; };
        ErrCase cases[] = {
            {"2", "3", "0", "modulus is zero"},
            {"2", "3", "-5", "negative modulus"},
            {"2", "-1", "5", "negative exponent"}
        };
        for (const auto &c : cases) {
            DslRuntime rt; std::string err;
            expect(rt.load(src, err), std::string("load powmod error case: ") + err);
            std::vector<BigInt> args = {BigInt(c.a), BigInt(c.b), BigInt(c.m)};
            RunOptions io; io.mode = ExecMode::Interp;
            RunOptions jo; jo.mode = ExecMode::Jit;
            RunResult ri = rt.call("f", args, io);
            RunResult rj = rt.call("f", args, jo);
            expect(!ri.ok && !rj.ok, std::string("powmod error both reject ") + c.needle);
            expect(ri.error.find(c.needle) != std::string::npos &&
                       rj.error.find(c.needle) != std::string::npos,
                   std::string("powmod error reason preserved: ") + c.needle);
            expect(ri.error == rj.error, std::string("powmod error text interp==jit: ") + c.needle);
        }
    }

    // forceCompileFail must be per-call and must not poison later normal JIT/precompile.
    {
        const std::string src =
            "module FF;\n"
            "fn f(x: bigint) -> bigint { return x + 1; }\n"
            "fn main() -> bigint { return 0; }\n";
        std::vector<BigInt> args = {BigInt(5)};
        RunOptions fj; fj.mode = ExecMode::Jit; fj.forceCompileFail = true;
        RunOptions fa; fa.mode = ExecMode::Auto; fa.forceCompileFail = true;
        RunOptions jo; jo.mode = ExecMode::Jit;
#if defined(__x86_64__) || defined(_M_X64)
        {
            DslRuntime rt; std::string err;
            expect(rt.load(src, err), "load force-fail case1: " + err);
            RunResult r0 = rt.call("f", args, fa);
            expect(r0.ok && !r0.usedJit && r0.value.toDec() == "6", "forceFail Auto first falls back to interp");
            RunResult r1 = rt.call("f", args, jo);
            expect(r1.ok && r1.usedJit && r1.value.toDec() == "6", "normal Jit after forced fallback recovers");
            std::string perr;
            expect(rt.precompile("f", perr), "precompile after forced fallback: " + perr);
        }
        {
            DslRuntime rt; std::string err;
            expect(rt.load(src, err), "load force-fail case2: " + err);
            RunResult r0 = rt.call("f", args, fj);
            expect(!r0.ok && r0.error.find("forced") != std::string::npos, "forceFail Jit first reports forced error");
            std::string perr;
            expect(rt.precompile("f", perr), "precompile after forced Jit failure: " + perr);
            RunResult r1 = rt.call("f", args, jo);
            expect(r1.ok && r1.usedJit && r1.value.toDec() == "6", "normal Jit after forced Jit failure succeeds");
        }
        {
            DslRuntime rt; std::string err;
            expect(rt.load(src, err), "load force-fail case3: " + err);
            RunResult r0 = rt.call("f", args, jo);
            expect(r0.ok && r0.usedJit, "baseline Jit compiles");
            RunResult r1 = rt.call("f", args, fj);
            expect(!r1.ok && r1.error.find("forced") != std::string::npos, "already-compiled forced failure still applies");
            RunResult r2 = rt.call("f", args, jo);
            expect(r2.ok && r2.usedJit && r2.value.toDec() == "6", "already-compiled Jit recovers after forced failure");
        }
#endif
    }

    // Parser/AST depth guards: 2000 nested parentheses pass, 2500/5000 and a
    // >1024-node left-deep chain are rejected with normal DSL errors, no crash.
    {
        DslRuntime rt2000; std::string err2000;
        std::string s2000 = nestedParenSrc(2000);
        expect(rt2000.load(s2000, err2000), "2000 nested parens load: " + err2000);
        if (rt2000.hasFunction("main")) {
            RunResult r = rt2000.call("main", {}, RunOptions());
            expect(r.ok && r.value.toDec() == "1", "2000 nested parens run");
        }
        std::string s2500 = nestedParenSrc(2500);
        DslRuntime rt2500;
        std::string err2500;
        expect(!rt2500.load(s2500, err2500) && err2500.find("nesting depth limit") != std::string::npos,
               "2500 nested parens rejected with nesting-depth error: " + err2500);
        std::string s5000 = nestedParenSrc(5000);
        DslRuntime rt5000;
        std::string err5000;
        expect(!rt5000.load(s5000, err5000) && err5000.find("nesting depth limit") != std::string::npos,
               "5000 nested parens rejected with nesting-depth error");
        std::string chain = "module ChainDepth;\nfn main() -> bigint { return 1";
        for (int i = 0; i < 1199; i++) chain += " + 1";
        chain += "; }\n";
        DslRuntime rtChain;
        std::string errChain;
        expect(!rtChain.load(chain, errChain) && errChain.find("AST depth limit") != std::string::npos,
               "1200-term left-deep chain rejected with AST-depth error: " + errChain);
    }

    // Parameter and register hard limits: 65535 accepted; 65536/100000 rejected;
    // one more temporary than the 65535 register ceiling fails gracefully.
    {
        std::string s65536 = manyParamsSrc(65536, false);
        DslRuntime rt; std::string err;
        expect(!rt.load(s65536, err) && err.find("too many parameters") != std::string::npos,
               "65536 params rejected at load: " + err);
    }
    {
        std::string s100000 = manyParamsSrc(100000, false);
        DslRuntime rt; std::string err;
        expect(!rt.load(s100000, err) && err.find("too many parameters") != std::string::npos,
               "100000 params rejected at load: " + err);
    }
    {
        std::string s65535id = manyParamsSrc(65535, false);
        DslRuntime rt; std::string err;
        expect(rt.load(s65535id, err), "65535 params load: " + err);
        std::vector<BigInt> args(65535);
        args[0] = BigInt(7);
        args[65534] = BigInt(9);
        RunOptions io; io.mode = ExecMode::Interp;
        RunOptions jo; jo.mode = ExecMode::Jit;
        RunResult ri = rt.call("f", args, io);
        RunResult rj = rt.call("f", args, jo);
        expect(ri.ok && ri.value.toDec() == "7", "65535 params interp identity");
        expect(rj.ok && rj.usedJit && rj.ops == 0 && rj.codeBytes == 26 && rj.value.toDec() == "7",
               "65535 params JIT identity boundary");
    }
    {
        std::string s65533add = manyParamsSrc(65533, true);
        DslRuntime rt; std::string err;
        expect(rt.load(s65533add, err), "65533 params load: " + err);
        std::vector<BigInt> args(65533);
        args[0] = BigInt(41);
        RunOptions jo; jo.mode = ExecMode::Jit;
        RunResult r = rt.call("f", args, jo);
        expect(r.ok && r.usedJit && r.value.toDec() == "42", "65533 params + 2 temps uses last register and succeeds");
    }
    {
        std::string s65534add = manyParamsSrc(65534, true);
        DslRuntime rt; std::string err;
        expect(rt.load(s65534add, err), "65534 params + 1 load: " + err);
        std::vector<BigInt> args(65534);
        args[0] = BigInt(41);
        RunResult r = rt.call("f", args, RunOptions());
        expect(!r.ok && r.error.find("register limit exceeded") != std::string::npos,
               "65534 params + 2 temps rejected at register ceiling: " + r.error);
    }

    // GJB container runtime path (VM interpreter) via handcrafted module 42*7.
    {
        gjisa::Module m;
        m.strs.push_back("42");
        m.strs.push_back("7");
        gjisa::Instr i0; i0.op = gjisa::OP_BLD; i0.x0 = 1; i0.imm = 0;
        gjisa::Instr i1; i1.op = gjisa::OP_BLD; i1.x0 = 2; i1.imm = 1;
        gjisa::Instr i2; i2.op = gjisa::OP_BMUL; i2.x0 = 0; i2.x1 = 1; i2.x2 = 2;
        gjisa::Instr i3; i3.op = gjisa::OP_HALT;
        m.code = {i0, i1, i2, i3};
        std::vector<unsigned char> bytes;
        gjgjb::Status es = gjgjb::gjbEncode(m, "p4-test", bytes);
        expect(es.ok(), "gjbEncode ok");
        gjrt::GjbRunResult gr = gjrt::runGjbBytes(bytes);
        expect(gr.ok && gr.decimal == "294", "runGjbBytes 42*7=294");
    }

    std::printf("P4 runtime tests: checks=%d fails=%d\n", gChecks, gFails);
    return gFails ? 1 : 0;
}