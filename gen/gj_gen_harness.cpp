#include "gj_gen.h"
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
using namespace gjgen;

static int checks = 0, fails = 0;
static void chk(bool ok, const std::string &what) {
    checks++;
    if (!ok) { fails++; std::printf("FAIL: %s\n", what.c_str()); }
}

__attribute__((noinline)) static uint64_t dftCoefficient(const NttParams &p, const std::vector<uint64_t> &in, int k) {
    uint64_t sum = 0;
    for (int j = 0; j < p.n; ++j) {
        uint64_t w = powMod(p.omega, (uint64_t)((long long)j * k), p.mod);
        sum = (sum + mulMod(in[(size_t)j], w, p.mod)) % p.mod;
    }
    return sum;
}
int main() {
    std::printf("== 1) fixed-input vs runtime-input vs loop/memory NTT ==\n");
    for (int n : {8, 16, 32, 64}) {
        for (int inv = 0; inv < 2; ++inv) {
            NttParams p;
            p.n = n; p.mod = 998244353ULL; p.inverse = (inv != 0);
            p.omega = powMod(3ULL, 998244352ULL / (uint64_t)n, p.mod);
            std::vector<uint64_t> in((size_t)n);
            for (int i = 0; i < n; ++i) in[(size_t)i] = (uint64_t)(i * 7654321 + 17) % p.mod;
            std::vector<uint64_t> ref = nttReference(p, in);
            int retIndex = n / 3;
            Error err;
            NttResult fixed = generateNtt(p, in, retIndex, err);
            chk(err.ok(), "fixed generate n=" + std::to_string(n) + " inv=" + std::to_string(inv));
            std::string e;
            std::string got = gjir::evalToDec(fixed.module, "main", e);
            chk(e.empty() && got == std::to_string(ref[(size_t)retIndex]), "fixed eval n=" + std::to_string(n) + " inv=" + std::to_string(inv));

            NttRuntimeResult rt = generateNttRuntime(p, retIndex, err);
            chk(err.ok(), "runtime generate n=" + std::to_string(n) + " inv=" + std::to_string(inv));
            std::vector<gjbin::BigInt> args;
            for (uint64_t v : in) args.emplace_back(v);
            gjir::Value rv = gjir::evalModuleArgs(rt.module, "main", args, e);
            chk(e.empty() && rv.type == gjir::Type::BigInt && rv.bi.toDec() == std::to_string(ref[(size_t)retIndex]),
                "runtime eval n=" + std::to_string(n) + " inv=" + std::to_string(inv));

            NttLoopResult lp = generateNttLoop(p, retIndex, err);
            chk(err.ok(), "loop generate n=" + std::to_string(n) + " inv=" + std::to_string(inv));
            std::string verr = gjir::verifyModule(lp.module);
            chk(verr.empty(), "loop verify n=" + std::to_string(n) + " inv=" + std::to_string(inv) + ": " + verr);
            gjir::Value lv = gjir::evalModuleArgs(lp.module, "main", args, e);
            chk(e.empty() && lv.type == gjir::Type::BigInt && lv.bi.toDec() == std::to_string(ref[(size_t)retIndex]),
                "loop eval n=" + std::to_string(n) + " inv=" + std::to_string(inv) + " got=" + lv.str() + " want=" + std::to_string(ref[(size_t)retIndex]));

            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 20; ++it) { std::string ee; (void)gjir::evalToDec(fixed.module, "main", ee); }
            auto t1 = std::chrono::steady_clock::now();
            for (int it = 0; it < 20; ++it) { std::string ee; (void)gjir::evalModuleArgs(rt.module, "main", args, ee); }
            auto t2 = std::chrono::steady_clock::now();
            for (int it = 0; it < 20; ++it) { std::string ee; (void)gjir::evalModuleArgs(lp.module, "main", args, ee); }
            auto t3 = std::chrono::steady_clock::now();
            double usF = std::chrono::duration<double, std::micro>(t1 - t0).count() / 20;
            double usR = std::chrono::duration<double, std::micro>(t2 - t1).count() / 20;
            double usL = std::chrono::duration<double, std::micro>(t3 - t2).count() / 20;
            std::printf("NTT n=%2d inv=%d fixed_ir=%.0fus rt_ir=%.0fus loop_ir=%.0fus instr(fixed/rt/loop)=%d/%d/%d\n",
                        n, inv, usF, usR, usL, fixed.irInstrCount, rt.irInstrCount, lp.irInstrCount);
        }
    }

    std::printf("== 2) generic formula template ==\n");
    {
        Error err;
        FormulaNode root = fmod(fadd(fmul(fvar("a"), fvar("b")), fvar("c")), fvar("m"));
        FormulaResult fr = generateFormula({"a", "b", "c", "m"}, root, err);
        chk(err.ok(), "formula generate: " + err.message);
        std::vector<gjbin::BigInt> args{gjbin::BigInt(123456789ULL), gjbin::BigInt(987654321ULL), gjbin::BigInt(555555ULL), gjbin::BigInt(1000000007ULL)};
        std::string e;
        gjir::Value v = gjir::evalModuleArgs(fr.module, "main", args, e);
        std::string want = gjbin::mod(gjbin::add(gjbin::mul(args[0], args[1]), args[2]), args[3]).toDec();
        chk(e.empty() && v.bi.toDec() == want, "formula (a*b+c)%m: " + e + " got=" + v.str() + " want=" + want);
        Error e2; FormulaResult fg = generateFormula({"a", "b"}, fgcd(fvar("a"), fvar("b")), e2);
        chk(e2.ok(), "formula gcd generate");
        gjir::Value gv = gjir::evalModuleArgs(fg.module, "main", {gjbin::BigInt(1071ULL), gjbin::BigInt(462ULL)}, e);
        chk(e.empty() && gv.bi.toDec() == "21", "formula gcd(1071,462)=21 got=" + gv.str());
        Error e3; FormulaResult fp = generateFormula({"a", "e", "m"}, fpowmod(fvar("a"), fvar("e"), fvar("m")), e3);
        chk(e3.ok(), "formula powmod generate");
        gjir::Value pv = gjir::evalModuleArgs(fp.module, "main", {gjbin::BigInt(7ULL), gjbin::BigInt(560ULL), gjbin::BigInt(561ULL)}, e);
        std::string pw = gjbin::powMod(gjbin::BigInt(7ULL), gjbin::BigInt(560ULL), gjbin::BigInt(561ULL)).toDec();
        chk(e.empty() && pv.bi.toDec() == pw, "formula powmod got=" + pv.str() + " want=" + pw);
        Error eb; FormulaResult bad = generateFormula({"a"}, fadd(fvar("a"), fvar("nope")), eb);
        chk(!eb.ok() && bad.module.funcs.empty(), "formula unknown variable rejected");
        std::printf("formula instr=%d/%d/%d\n", fr.irInstrCount, fg.irInstrCount, fp.irInstrCount);
    }

    std::printf("== 3) generated code perf: host IR vs GJ-ISA VM vs C++ reference ==\n");
    for (int n : {8, 16, 32, 64}) {
        NttParams p;
        p.n = n; p.mod = 998244353ULL; p.inverse = false;
        p.omega = powMod(3ULL, 998244352ULL / (uint64_t)n, p.mod);
        std::vector<uint64_t> in((size_t)n);
        for (int i = 0; i < n; ++i) in[(size_t)i] = (uint64_t)(i * 31337 + 7) % p.mod;
        int retIndex = n / 3;
        Error err;
        NttResult fixed = generateNtt(p, in, retIndex, err);
        std::string e;
        volatile uint64_t sink = 0;
        uint64_t refVal = 0;
        auto refStart = std::chrono::steady_clock::now();
        for (int it = 0; it < 100; ++it) {
            uint64_t sum = dftCoefficient(p, in, retIndex);
            sink = sum;
            refVal = sum;
        }
        auto refEnd = std::chrono::steady_clock::now();
        double refUs = std::chrono::duration<double, std::micro>(refEnd - refStart).count() / 100;
        auto h0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it) { std::string ee; (void)gjir::evalToDec(fixed.module, "main", ee); }
        auto h1 = std::chrono::steady_clock::now();
        double hostUs = std::chrono::duration<double, std::micro>(h1 - h0).count() / 50;
        gjir::LowerResult lr = gjir::lowerModule(fixed.module);
        double vmUs = -1;
        bool vmOk = false;
        if (lr.ok) {
            std::string ve;
            gjisa::VM vm;
            if (vm.loadVerified(lr.mod, ve)) {
                vm.run();
                vmOk = (vm.b[0].toDec() == std::to_string(refVal));
                auto v0 = std::chrono::steady_clock::now();
                for (int it = 0; it < 50; ++it) { gjisa::VM vt; std::string e2; vt.loadVerified(lr.mod, e2); vt.run(); }
                auto v1 = std::chrono::steady_clock::now();
                vmUs = std::chrono::duration<double, std::micro>(v1 - v0).count() / 50;
            }
        }
        chk(refVal == fixed.selected, "ref coefficient");
        if (lr.ok) chk(vmOk, "VM result n=" + std::to_string(n));
        std::printf("PERF n=%2d lower=%s vm_result=%s host_ir=%.0fus vm=%.0fus cpp_ref=%.0fus\n",
                    n, lr.ok ? "yes" : "no", lr.ok ? (vmOk ? "ok" : "BAD") : "n/a", hostUs, vmUs, refUs);
    }

    std::printf("GJ_GEN_HARNESS checks=%d fails=%d\n", checks, fails);
    return fails ? 1 : 0;
}