#include "gj_ir.h"
#include <iostream>
using namespace gjir;

static int fails = 0, checks = 0;
static void chk(bool ok, const char *what) { checks++; if (!ok) { fails++; std::cout << "FAIL: " << what << "\n"; } }

int main() {
    const char *src =
        "module @ext {\n"
        "  func @sum(%n: i64) -> bigint {\n"
        "  ^entry:\n"
        "    %z: bigint = bigint.const 0\n"
        "    %i0: i64 = i64.const 0\n"
        "    %m: mem = mem.alloc %n\n"
        "    br ^loop(%i0, %z, %m)\n"
        "  ^loop(%i: i64, %acc: bigint, %mem: mem):\n"
        "    %c: bool = i64.lt %i, %n\n"
        "    br %c, ^body(%i, %acc, %mem), ^done(%acc)\n"
        "  ^body(%bi: i64, %bacc: bigint, %bmem: mem):\n"
        "    %one: bigint = bigint.const 1\n"
        "    %na: bigint = bigint.add %bacc, %one\n"
        "    %oi: i64 = i64.const 1\n"
        "    %ni: i64 = i64.add %bi, %oi\n"
        "    br ^loop(%ni, %na, %bmem)\n"
        "  ^done(%r: bigint):\n"
        "    ret %r\n"
        "  }\n"
        "  func @limbmem() -> limb {\n"
        "  ^entry:\n"
        "    %n: i64 = i64.const 2\n"
        "    %m: mem = mem.alloc %n\n"
        "    %i0: i64 = i64.const 0\n"
        "    %i1: i64 = i64.const 1\n"
        "    %v0: limb = limb.const 40\n"
        "    %v1: limb = limb.const 2\n"
        "    %s0: limb = mem.store %m, %i0, %v0\n"
        "    %s1: limb = mem.store %m, %i1, %v1\n"
        "    %a: limb = mem.load %m, %i0\n"
        "    %b: limb = mem.load %m, %i1\n"
        "    %sum: limb = limb.add %a, %b\n"
        "    %prod: limb = limb.mul %sum, %b\n"
        "    ret %prod\n"
        "  }\n"
        "}\n";
    std::string err;
    Module m = parseModule(src);
    std::string verr = verifyModule(m);
    chk(verr.empty(), ("verify: " + verr).c_str());
    std::string e;
    Value v = evalModuleArgs(m, "sum", {BigInt(5ULL)}, e);
    chk(e.empty(), ("eval sum: " + e).c_str());
    chk(v.type == Type::BigInt && v.bi.toDec() == "5", "sum(5) == 5");
    // loop with 2000 iterations exercises the multi-block back-edge
    Value v2 = evalModuleArgs(m, "sum", {BigInt(2000ULL)}, e);
    chk(e.empty() && v2.bi.toDec() == "2000", "sum(2000) == 2000");
    Value lv = evalModule(m, "limbmem", e);
    chk(e.empty(), ("eval limbmem: " + e).c_str());
    chk(lv.type == Type::Limb && lv.bi.toDec() == "84", "limb/mem == 84");
    // Lower multi-block/param/mem function and limb/mem function to GJ-ISA and execute on VM.
    for (long long narg : {0LL, 5LL, 2000LL}) {
        Value av; av.type = Type::I64; av.i64 = narg;
        LowerResult sl = lowerModule(m, "sum", {av});
        chk(sl.ok, ("sum lower(" + std::to_string(narg) + ") ok: " + sl.error).c_str());
        if (sl.ok) {
            chk(sl.asmText.find("memalloc") != std::string::npos, "sum lowering emits memalloc");
            std::string ve;
            gjisa::VM vm;
            bool loaded = vm.loadVerified(sl.mod, ve);
            chk(loaded, ("sum VM load: " + ve).c_str());
            if (loaded) {
                vm.run();
                chk(vm.ok, "sum VM ok");
                chk(vm.b[0].toDec() == std::to_string(narg), ("sum VM result == " + std::to_string(narg)).c_str());
            }
            gjisa::Module asm2 = gjisa::assemble(sl.asmText);
            chk(gjisa::verifyModule(asm2).empty(), "sum asm roundtrip verify");
        }
    }
    {
        LowerResult ll = lowerModule(m, "limbmem");
        chk(ll.ok, ("limbmem lower ok: " + ll.error).c_str());
        if (ll.ok) {
            chk(ll.asmText.find("memalloc") != std::string::npos, "limbmem lowering emits memalloc");
            chk(ll.asmText.find("memload") != std::string::npos, "limbmem lowering emits memload");
            chk(ll.asmText.find("memstore") != std::string::npos, "limbmem lowering emits memstore");
            std::string ve;
            gjisa::VM vm;
            bool loaded = vm.loadVerified(ll.mod, ve);
            chk(loaded, ("limbmem VM load: " + ve).c_str());
            if (loaded) { vm.run(); chk(vm.ok && vm.s[0] == 84, "limbmem VM result == 84"); }
            gjisa::Module asm2 = gjisa::assemble(ll.asmText);
            chk(gjisa::verifyModule(asm2).empty(), "limbmem asm roundtrip verify");
        }
    }
    // limb.xor/sub/mul lowering + bigint<->limb bridge (truncates to low 64 bits)
    {
        std::string lsrc =
            "module @limbmore {\n"
            "  func @limbops() -> limb {\n"
            "  ^entry:\n"
            "    %a: limb = limb.const 240\n"
            "    %b: limb = limb.const 15\n"
            "    %x: limb = limb.xor %a, %b\n"
            "    %s: limb = limb.sub %x, %b\n"
            "    %p: limb = limb.mul %x, %s\n"
            "    ret %p\n"
            "  }\n"
            "  func @cast() -> bigint {\n"
            "  ^entry:\n"
            "    %big: bigint = bigint.const 18446744073709551617\n"
            "    %lo: limb = limb.from_bigint %big\n"
            "    %back: bigint = bigint.from_limb %lo\n"
            "    ret %back\n"
            "  }\n"
            "}\n";
        Module lm = parseModule(lsrc);
        chk(verifyModule(lm).empty(), "limbmore verify");
        Value lvo = evalModule(lm, "limbops", e);
        chk(e.empty() && lvo.type == Type::Limb && lvo.bi.toDec() == "61200", "limbops host == 61200");
        LowerResult lo = lowerModule(lm, "limbops");
        chk(lo.ok, ("limbops lower ok: " + lo.error).c_str());
        if (lo.ok) {
            std::string ve; gjisa::VM vm;
            bool loaded = vm.loadVerified(lo.mod, ve);
            chk(loaded, ("limbops VM load: " + ve).c_str());
            if (loaded) { vm.run(); chk(vm.ok && vm.s[0] == 61200ULL, "limbops VM == 61200"); }
            gjisa::Module asm2 = gjisa::assemble(lo.asmText);
            chk(gjisa::verifyModule(asm2).empty(), "limbops asm roundtrip verify");
        }
        std::string ce = evalToDec(lm, "cast", e);
        chk(e.empty() && ce == "1", "limb cast host truncates to low 64 == 1");
        LowerResult lc = lowerModule(lm, "cast");
        chk(lc.ok, ("cast lower ok: " + lc.error).c_str());
        if (lc.ok) {
            chk(lc.asmText.find("blow") != std::string::npos, "cast lowering emits blow");
            chk(lc.asmText.find("bfrom") != std::string::npos, "cast lowering emits bfrom");
            std::string ve; gjisa::VM vm;
            bool loaded = vm.loadVerified(lc.mod, ve);
            chk(loaded, ("cast VM load: " + ve).c_str());
            if (loaded) { vm.run(); chk(vm.ok && vm.b[0].toDec() == "1", "cast VM == 1"); }
            gjisa::Module asm2 = gjisa::assemble(lc.asmText);
            chk(gjisa::verifyModule(asm2).empty(), "cast asm roundtrip verify");
        }
    }
    // scalar i64 arithmetic/bitwise lowering (covers new AND/OR/XOR and UDIVMOD ops)
    {
        std::string isrc =
            "module @i64ops {\n"
            "  func @main() -> i64 {\n"
            "  ^entry:\n"
            "    %a: i64 = i64.const 42\n"
            "    %b: i64 = i64.const 5\n"
            "    %q: i64 = i64.div %a, %b\n"
            "    %m: i64 = i64.mod %a, %b\n"
            "    %x: i64 = i64.xor %q, %m\n"
            "    %y: i64 = i64.or %x, %q\n"
            "    %z: i64 = i64.and %y, %m\n"
            "    %r: i64 = i64.add %q, %m\n"
            "    %s: i64 = i64.sub %r, %z\n"
            "    ret %s\n"
            "  }\n"
            "}\n";
        Module im = parseModule(isrc);
        chk(verifyModule(im).empty(), "i64ops verify");
        Value iv = evalModule(im, "main", e);
        chk(e.empty() && iv.type == Type::I64 && iv.i64 == 8, "i64ops host == 8");
        LowerResult il = lowerModule(im, "main");
        chk(il.ok, ("i64ops lower ok: " + il.error).c_str());
        if (il.ok) {
            for (const char *mn : {"and s", "or s", "xor s", "udivmod s"})
                chk(il.asmText.find(mn) != std::string::npos, (std::string("i64ops emits ") + mn).c_str());
            std::string ve; gjisa::VM vm;
            bool loaded = vm.loadVerified(il.mod, ve);
            chk(loaded, ("i64ops VM load: " + ve).c_str());
            if (loaded) { vm.run(); chk(vm.ok && vm.s[0] == 8ULL, "i64ops VM == 8"); }
            gjisa::Module asm2 = gjisa::assemble(il.asmText);
            chk(gjisa::verifyModule(asm2).empty(), "i64ops asm roundtrip verify");
        }
    }
    // signed i64.lt and bool ops lowering
    {
        std::string ssrc =
            "module @signedbool {\n"
            "  func @ltneg() -> bool {\n"
            "  ^entry:\n"
            "    %a: i64 = i64.const -1\n"
            "    %b: i64 = i64.const 1\n"
            "    %c: bool = i64.lt %a, %b\n"
            "    ret %c\n"
            "  }\n"
            "  func @boolops() -> bool {\n"
            "  ^entry:\n"
            "    %t: bool = bool.const true\n"
            "    %f: bool = bool.const false\n"
            "    %n: bool = bool.not %t\n"
            "    %a: bool = bool.and %t, %f\n"
            "    %o: bool = bool.or %a, %t\n"
            "    %x: bool = bool.xor %o, %t\n"
            "    ret %x\n"
            "  }\n"
            "}\n";
        Module sm = parseModule(ssrc);
        chk(verifyModule(sm).empty(), "signedbool verify");
        for (const char *fn : {"ltneg", "boolops"}) {
            Value hv = evalModule(sm, fn, e);
            bool want = (std::string(fn) == "ltneg");
            chk(e.empty() && hv.type == Type::Bool && hv.b == want, (std::string(fn) + " host bool").c_str());
            LowerResult sl = lowerModule(sm, fn);
            chk(sl.ok, (std::string(fn) + " lower ok: " + sl.error).c_str());
            if (sl.ok) {
                std::string ve; gjisa::VM vm;
                bool loaded = vm.loadVerified(sl.mod, ve);
                chk(loaded, (std::string(fn) + " VM load: " + ve).c_str());
                if (loaded) { vm.run(); chk(vm.ok && vm.s[0] == (want ? 1ULL : 0ULL), (std::string(fn) + " VM bool").c_str()); }
                gjisa::Module asm2 = gjisa::assemble(sl.asmText);
                chk(gjisa::verifyModule(asm2).empty(), (std::string(fn) + " asm roundtrip verify").c_str());
            }
        }
    }
    // Montgomery standalone op: host evaluator + GJ-ISA lowering + VM + assemble round-trip
    {
        std::string msrc =
            "module @mont {\n"
            "  func @main() -> bigint {\n"
            "  ^entry:\n"
            "    %a: bigint = bigint.const 12\n"
            "    %b: bigint = bigint.const 7\n"
            "    %m: bigint = bigint.const 97\n"
            "    %r: bigint = bigint.mont_mul %a, %b, %m\n"
            "    ret %r\n"
            "  }\n"
            "}\n";
        Module mm = parseModule(msrc);
        chk(verifyModule(mm).empty(), "mont verify");
        std::string me = evalToDec(mm, "main", e);
        chk(e.empty() && me == "30", "mont_mul 12*7 mod 97 == 30 (host evaluator)");
        LowerResult ml = lowerModule(mm);
        chk(ml.ok, "mont lower ok");
        if (ml.ok) {
            chk(ml.asmText.find("bmont") != std::string::npos, "lowering emits bmont");
            chk(ml.asmText.find("bpowmod") == std::string::npos, "bigint.mont_mul does not lower through bpowmod");
            bool standaloneNote = false;
            for (const auto &n : ml.notes) if (n.find("standalone") != std::string::npos && n.find("OP_BMONT") != std::string::npos) standaloneNote = true;
            chk(standaloneNote, "mont_mul lowering reports standalone OP_BMONT");
            gjisa::VM vm; std::string ve;
            bool loaded = vm.loadVerified(ml.mod, ve);
            chk(loaded, ("mont VM load: " + ve).c_str());
            if (loaded) { vm.run(); chk(vm.b[0].toDec() == "30", "mont VM result"); }
            gjisa::Module asm2 = gjisa::assemble(ml.asmText);
            chk(gjisa::verifyModule(asm2).empty(), "mont asm verify");
            bool hasBmont = false;
            for (const auto &ci : asm2.code) if (ci.op == gjisa::OP_BMONT) hasBmont = true;
            chk(hasBmont, "assembled module contains OP_BMONT");
        }
        // Parameterized entry goes through general CFG lowering; mont_mul still emits standalone bmont.
        {
            std::string psrc =
                "module @montp {\n"
                "  func @main(%a: bigint, %b: bigint, %m: bigint) -> bigint {\n"
                "  ^entry:\n"
                "    %r: bigint = bigint.mont_mul %a, %b, %m\n"
                "    ret %r\n"
                "  }\n"
                "}\n";
            Module mp = parseModule(psrc);
            chk(verifyModule(mp).empty(), "montp verify");
            Value va; va.type = Type::BigInt; va.bi = BigInt("12");
            Value vb; vb.type = Type::BigInt; vb.bi = BigInt("7");
            Value vm; vm.type = Type::BigInt; vm.bi = BigInt("97");
            LowerResult pl = lowerModule(mp, "main", {va, vb, vm});
            chk(pl.ok, ("montp lower ok: " + pl.error).c_str());
            if (pl.ok) {
                chk(pl.asmText.find("bmont") != std::string::npos, "montp lowering emits bmont");
                chk(pl.asmText.find("bpowmod") == std::string::npos, "montp does not emit bpowmod");
                std::string ve; gjisa::VM vmr;
                bool loaded = vmr.loadVerified(pl.mod, ve);
                chk(loaded, ("montp VM load: " + ve).c_str());
                if (loaded) { vmr.run(); chk(vmr.b[0].toDec() == "30", "montp VM result == 30"); }
                gjisa::Module asm2 = gjisa::assemble(pl.asmText);
                chk(gjisa::verifyModule(asm2).empty(), "montp asm roundtrip verify");
            }
        }
        // multi-limb odd modulus property: mont(a,b)*R == a*b (mod m), R = 2^(64*n)
        std::string mstr = "340282366920938463463374607431768211507";
        std::string msrc2 =
            "module @mont2 {\n"
            "  func @main() -> bigint {\n"
            "  ^entry:\n"
            "    %a: bigint = bigint.const 123456789012345678901234567890\n"
            "    %b: bigint = bigint.const 987654321098765432109876543210\n"
            "    %m: bigint = bigint.const " + mstr + "\n"
            "    %r: bigint = bigint.mont_mul %a, %b, %m\n"
            "    ret %r\n"
            "  }\n"
            "}\n";
        Module mm2 = parseModule(msrc2);
        std::string me2 = evalToDec(mm2, "main", e);
        chk(e.empty(), ("mont2 eval: " + e).c_str());
        BigInt A("123456789012345678901234567890"), B("987654321098765432109876543210"), M(mstr);
        BigInt res(me2), R(1ULL);
        size_t limbs = gjisa::detail::bigToVec(M).size();
        R.shlBitsInPlace((size_t)(64 * limbs));
        BigInt lhs = gjbin::mod(gjbin::mul(res, R), M);
        BigInt rhs = gjbin::mod(gjbin::mul(A, B), M);
        chk(gjbin::cmp(lhs, rhs) == 0, "mont_mul multi-limb property");
    }    std::cout << "IR_EXT_TEST checks=" << checks << " fails=" << fails << "\n";
    return fails ? 1 : 0;
}