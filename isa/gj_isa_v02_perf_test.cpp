// GJ-ISA v0.2 performance ISA test:
//   P0 m-domain dispatch table (bound gjbin vs reference oracle)
//   P1 MFMA / MFMA2 limb fused multiply-add (incl. 2x2 schoolbook micro-program)
//   P2 LEHMER_EST / LEHMER_STEP / LEHMER_BACK primitives
//   P3 NTT_BUTTERFLY (caller-supplied twiddle, modulus in s15)
#include "gj_isa.h"
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace gjisa;
using gjbin::BigInt;

static int fails = 0;
static void check(bool ok, const std::string &msg) { if (!ok) { std::cout << "FAIL: " << msg << "\n"; fails++; } }

static std::string u64s(u64 v) { return std::to_string((unsigned long long)v); }
static std::string vecToAsm(const std::string &mreg, const std::vector<u64> &v, const char *sreg = "s14", const char *treg = "m15") {
    std::string a;
    if (v.empty()) { a += "ldi s14, 0\nmzero " + mreg + "\n"; return a; }
    a += "ldi " + std::string(sreg) + ", " + u64s(v.back()) + "\n";
    a += "mset " + mreg + ", " + std::string(sreg) + "\n";
    if (v.size() > 1) {
        a += "ldi s13, 64\n";
        for (size_t i = v.size() - 1; i-- > 0;) {
            a += "ldi " + std::string(sreg) + ", " + u64s(v[i]) + "\n";
            a += "mshl " + std::string(treg) + ", " + mreg + ", s13\n";
            a += "mset m14, " + std::string(sreg) + "\n";
            a += "madd " + mreg + ", " + treg + ", m14\n";
        }
    }
    return a;
}
static BigInt toBig(const std::vector<u64> &v) {
    BigInt x(0);
    for (size_t i = v.size(); i-- > 0;) { x.shlBitsInPlace(64); x.addSmallInPlace(v[i]); }
    return x;
}
static std::string vstr(const std::vector<u64> &v) {
    std::string s = "["; for (size_t i = 0; i < v.size(); i++) { if (i) s += ","; s += u64s(v[i]); } return s + "]";
}
static VM runSrc(const std::string &src, bool bind = true) {
    Module m = assemble(src);
    VM vm; vm.bindProd = bind; vm.mod = &m; vm.run();
    return vm;
}
static VM runMod(const Module &m, bool bind) {
    VM vm; vm.bindProd = bind; vm.mod = &m; vm.run();
    return vm;
}

int main() {
    std::mt19937_64 rng(0x5A17C0DE12345678ULL);
    int cases = 0;

    // 1) encoding roundtrip for new opcodes
    {
        struct E { Op op; u8 x0, x1, x2, x3, x4; u16 imm; const char *src; };
        std::vector<E> es = {
            { OP_MFMA, 1, 2, 3, 4, 0, 0, "mfma s1, s2, s3, s4" },
            { OP_MFMA2, 1, 2, 3, 4, 5, 0, "mfma2 s1, s2, s3, s4, s5" },
            { OP_LEHMER_EST, 1, 2, 3, 0, 0, 0, "lehmer_est s1, m2, m3" },
            { OP_LEHMER_STEP, 1, 2, 3, 4, 0, 0, "lehmer_step m1, m2, m3, m4" },
            { OP_LEHMER_BACK, 1, 2, 3, 4, 0, 0, "lehmer_back m1, m2, m3, m4" },
            { OP_NTT_BUTTERFLY, 1, 2, 3, 0, 0, 0, "ntt_butterfly m1, m2, m3" },
            { OP_MFMA, 1, 2, 3, 4, 0, 0, "madd s1, s2, s3, s4" } // 4-op alias
        };
        for (size_t i = 0; i < es.size(); i++) {
            Instr in; in.op = es[i].op; in.x0 = es[i].x0; in.x1 = es[i].x1; in.x2 = es[i].x2; in.x3 = es[i].x3; in.x4 = es[i].x4; in.imm = es[i].imm;
            Instr out = decode(encode(in));
            bool ok = out.op == in.op && out.x0 == in.x0 && out.x1 == in.x1 && out.x2 == in.x2 && out.x3 == in.x3 && out.x4 == in.x4 && out.imm == in.imm;
            Module mod = assemble(es[i].src);
            ok = ok && mod.code.size() == 1 && mod.code[0].op == es[i].op;
            if (!ok) std::cout << "ENC DIFF: " << es[i].src << "\n";
            check(ok, std::string("encoding/assemble roundtrip: ") + es[i].src);
            cases++;
        }
        // 3-op madd still means v0.1 vector add 0x23
        Module mod = assemble("madd m0, m1, m2");
        check(mod.code.size() == 1 && mod.code[0].op == OP_MADD, "3-op madd remains OP_MADD");
        cases++;
    }

    // 2) P1 MFMA (4-operand scalar limb FMA), alias madd4, and MFMA2 (5-operand full 128-bit)
    for (int t = 0; t < 80; t++) {
        u64 A = rng(), B = rng(), C = rng();
        if (t == 0) { A = ~0ULL; B = ~0ULL; C = ~0ULL; }
        if (t == 1) { A = 0; B = ~0ULL; C = ~0ULL; }
        if (t == 2) { A = 1; B = 1; C = 0; }
        for (int cin = 0; cin < 2; cin++) {
            u128 z = (u128)A * B + C + (u128)cin;
            u64 elo = (u64)z, ehi = (u64)(z >> 64);
            std::string head = "ldi s0, " + u64s(A) + "\nldi s1, " + u64s(B) + "\nldi s2, " + u64s(C) + "\n";
            std::string setcf = cin ? "ldi s15, 0\nldi s14, 1\ncmp s15, s14\n" : "cmp s15, s15\n";
            for (int alias = 0; alias < 2; alias++) {
                std::string src = head + setcf + (alias ? "madd s3, s0, s1, s2\n" : "mfma s3, s0, s1, s2\n") + "halt\n";
                VM vm = runSrc(src);
                check(vm.s[3] == elo, "mfma low t=" + std::to_string(t) + " cin=" + std::to_string(cin) + " alias=" + std::to_string(alias));
                check(vm.cf == (ehi != 0), "mfma cf t=" + std::to_string(t) + " cin=" + std::to_string(cin));
                check(vm.zf == (elo == 0), "mfma zf t=" + std::to_string(t));
                check(vm.stat.bindFma == 1, "mfma stat t=" + std::to_string(t));
                cases++;
            }
            std::string src2 = head + setcf + "mfma2 s3, s4, s0, s1, s2\nhalt\n";
            VM vm2 = runSrc(src2);
            check(vm2.s[3] == elo && vm2.s[4] == ehi, "mfma2 lo/hi t=" + std::to_string(t) + " cin=" + std::to_string(cin)
                  + " got=" + u64s(vm2.s[3]) + "," + u64s(vm2.s[4]) + " exp=" + u64s(elo) + "," + u64s(ehi));
            check(vm2.cf == (ehi != 0), "mfma2 cf t=" + std::to_string(t));
            check(vm2.zf == (elo == 0 && ehi == 0), "mfma2 zf t=" + std::to_string(t));
            cases++;
        }
    }
    // P1 demonstration: 2x2 schoolbook multiplication built from mfma2 instructions
    for (int t = 0; t < 30; t++) {
        u64 a[2] = { rng() & 0xFFFFFFFFULL, rng() & 0xFFFFFFFFULL };
        u64 b[2] = { rng() & 0xFFFFFFFFULL, rng() & 0xFFFFFFFFULL };
        std::string src;
        src += "ldi s0, " + u64s(a[0]) + "\nldi s1, " + u64s(a[1]) + "\nldi s2, " + u64s(b[0]) + "\nldi s3, " + u64s(b[1]) + "\nldi s14, 0\n";
        src += "cmp s15, s15\nmfma2 s4, s5, s0, s2, s14\n";       // p0, c0 = a0*b0
        src += "cmp s15, s15\nmfma2 s6, s7, s1, s2, s5\n";        // a1*b0 + c0 -> lo1, c1
        src += "cmp s15, s15\nmfma2 s8, s9, s0, s3, s6\n";        // a0*b1 + lo1 -> p1, c2
        src += "add s12, s7, s9\n";                               // c1 + c2
        src += "cmp s15, s15\nmfma2 s10, s11, s1, s3, s12\n";     // a1*b1 + csum -> p2,p3
        src += "halt\n";
        VM vm = runSrc(src);
        std::vector<u64> got = { vm.s[4], vm.s[8], vm.s[10], vm.s[11] };
        std::vector<u64> av = { a[0], a[1] }, bv = { b[0], b[1] };
        BigInt exp = gjbin::mul(toBig(av), toBig(bv));
        check(toBig(got) == exp, "mfma2 2x2 schoolbook t=" + std::to_string(t) + " got=" + vstr(got) + " exp=" + exp.toDec());
        cases++;
    }

    // 3) P2 LEHMER_EST: top-limb quotient estimate with saturation / zero divisor
    {
        struct EC { std::vector<u64> A, B; u64 eq; bool eok, ecf; const char *name; };
        std::vector<EC> ecs = {
            {{100}, {7}, 14, true, false, "one-limb exact"},
            {{1}, {2}, 0, true, false, "one-limb less"},
            {{0, 5}, {10}, (u64)(((u128)5 << 64) / 10), true, false, "two-limb by one-limb"},
            {{3}, {1, 2}, 0, true, false, "shorter numerator -> 0"},
            {{9}, {}, 0, false, true, "zero divisor"},
            {{1, 2}, {0}, 0, false, true, "zero top limb divisor"},
            {{0, 0, ~0ULL}, {1}, ~0ULL, false, true, "quotient saturates"}
        };
        for (size_t i = 0; i < ecs.size(); i++) {
            std::string src = vecToAsm("m0", ecs[i].A) + vecToAsm("m1", ecs[i].B) + "lehmer_est s0, m0, m1\nhalt\n";
            VM vm = runSrc(src);
            bool ok = vm.s[0] == ecs[i].eq && vm.ok == ecs[i].eok && vm.cf == ecs[i].ecf && vm.stat.bindLehmerPrim == 1;
            if (!ok) std::cout << "ESTDBG " << ecs[i].name << " q=" << vm.s[0] << " exp=" << ecs[i].eq << " ok=" << vm.ok << " cf=" << vm.cf << "\n";
            check(ok, std::string("lehmer_est ") + ecs[i].name);
            cases++;
        }
    }
    // P2 LEHMER_STEP / LEHMER_BACK: bound gjbin vs reference oracle
    {
        struct Mat { u64 a00, a01, a10, a11; };
        std::vector<Mat> mats = { {3,1,1,2}, {1,2,1,1}, {2,1,1,3}, {1,1,1,1} };
        for (int t = 0; t < 60; t++) {
            size_t n = 1 + (size_t)(rng() % 8);
            std::vector<u64> X(n), Y(n), X2(n), Y2(n);
            for (size_t i = 0; i < n; i++) { X[i] = rng() >> (rng() % 40); Y[i] = rng() >> (rng() % 40); }
            for (size_t i = 0; i < n; i++) { X2[i] = rng() >> (rng() % 40); Y2[i] = rng() >> (rng() % 40); }
            X[n-1] |= 1; Y[n-1] |= 1; X2[n-1] |= 1; Y2[n-1] |= 1;
            Mat mt = mats[t % mats.size()];
            std::string coef = "ldi s8, " + u64s(mt.a00) + "\nldi s9, " + u64s(mt.a01) + "\nldi s10, " + u64s(mt.a10) + "\nldi s11, " + u64s(mt.a11) + "\n";
            std::string srcStep = vecToAsm("m0", X) + vecToAsm("m1", Y) + coef + "lehmer_step m2, m3, m0, m1\nhalt\n";
            std::string srcBack = vecToAsm("m4", X2) + vecToAsm("m5", Y2) + coef + "lehmer_back m6, m7, m4, m5\nhalt\n";
            Module modStep = assemble(srcStep), modBack = assemble(srcBack);
            VM b = runMod(modStep, true), r = runMod(modStep, false);
            bool same = b.m[2] == r.m[2] && b.m[3] == r.m[3] && b.ok == r.ok && b.cf == r.cf && b.zf == r.zf;
            check(same, "lehmer_step bound/ref t=" + std::to_string(t));
            check(b.stat.bindLehmerPrim == 1 && r.stat.refOps >= 1, "lehmer_step prim stats t=" + std::to_string(t));
            // BigInt oracle: step = subtract mode
            BigInt BX = toBig(X), BY = toBig(Y);
            BigInt c00(mt.a00), c01(mt.a01), c10(mt.a10), c11(mt.a11);
            BigInt ox = gjbin::sub(gjbin::mul(c00, BX), gjbin::mul(c01, BY));
            BigInt oy = gjbin::sub(gjbin::mul(c11, BY), gjbin::mul(c10, BX));
            bool nonneg = !ox.isNeg() && !oy.isNeg();
            check(b.ok == nonneg && b.cf == !nonneg, "lehmer_step flags t=" + std::to_string(t));
            if (nonneg) check(toBig(b.m[2]) == ox && toBig(b.m[3]) == oy, "lehmer_step oracle t=" + std::to_string(t));
            VM bb = runMod(modBack, true), rb = runMod(modBack, false);
            bool sameB = bb.m[6] == rb.m[6] && bb.m[7] == rb.m[7] && bb.ok == rb.ok && bb.cf == rb.cf && bb.zf == rb.zf;
            check(sameB, "lehmer_back bound/ref t=" + std::to_string(t));
            check(bb.stat.bindLehmerPrim == 1 && rb.stat.refOps >= 1, "lehmer_back prim stats t=" + std::to_string(t));
            BigInt BX2 = toBig(X2), BY2 = toBig(Y2);
            BigInt ax = gjbin::add(gjbin::mul(c00, BX2), gjbin::mul(c01, BY2));
            BigInt ay = gjbin::add(gjbin::mul(c11, BY2), gjbin::mul(c10, BX2));
            check(toBig(bb.m[6]) == ax && toBig(bb.m[7]) == ay, "lehmer_back oracle t=" + std::to_string(t));
            cases++;
        }
    }

    // 4) P3 NTT_BUTTERFLY: output = (u+t, u-t) mod p, t = v*w mod p; modulus in s15
    {
        std::vector<u64> primes = { 3, 17, 97, 65537 };
        for (int t = 0; t < 90; t++) {
            u64 p = primes[t % primes.size()];
            std::vector<u64> U(1 + (size_t)(rng() % 3)), V(1 + (size_t)(rng() % 3)), W(1 + (size_t)(rng() % 2));
            for (size_t i = 0; i < U.size(); i++) U[i] = rng() % (p * 3 + 1);
            for (size_t i = 0; i < V.size(); i++) V[i] = rng() % (p * 3 + 1);
            for (size_t i = 0; i < W.size(); i++) W[i] = rng() % (p * 2 + 1);
            if (t == 0) { U = {0}; V = {0}; W = {5}; }
            std::string src = vecToAsm("m0", U) + vecToAsm("m1", V) + vecToAsm("m2", W);
            src += "ldi s15, " + u64s(p) + "\nntt_butterfly m0, m1, m2\nhalt\n";
            VM vm = runSrc(src);
            BigInt P((long long)p);
            // use host u128 for small p and vectors (single/two limbs might exceed 128; reduce via BigInt)
            BigInt BU = toBig(U), BV = toBig(V), BW = toBig(W);
            BigInt T = gjbin::mod(gjbin::mul(BV, BW), P);
            BigInt EU = gjbin::mod(gjbin::add(gjbin::mod(BU, P), T), P);
            BigInt EV = gjbin::mod(gjbin::sub(gjbin::add(gjbin::mod(BU, P), P), T), P);
            check(vm.ok && !vm.cf, "ntt flags t=" + std::to_string(t));
            check(toBig(vm.m[0]) == EU && toBig(vm.m[1]) == EV,
                  "ntt butterfly t=" + std::to_string(t) + " p=" + std::to_string(p)
                  + " got=" + toBig(vm.m[0]).toDec() + "," + toBig(vm.m[1]).toDec()
                  + " exp=" + EU.toDec() + "," + EV.toDec());
            check(vm.zf == (EU.isZero() && EV.isZero()), "ntt zf t=" + std::to_string(t));
            check(vm.stat.bindNtt == 1, "ntt stat t=" + std::to_string(t));
            cases++;
        }
        // bad modulus p=0 / p=1
        for (u64 p : {0ULL, 1ULL}) {
            std::string src = "ldi s15, " + u64s(p) + "\nntt_butterfly m0, m1, m2\nhalt\n";
            VM vm = runSrc(src);
            check(!vm.ok && vm.cf, "ntt bad modulus p=" + std::to_string(p));
            cases++;
        }
        // large 64-bit odd prime modulus: exercise multi-limb reduction path
        {
            u64 p = 18446744073709551557ULL; // 2^64 - 59
            std::vector<u64> U = { 100, 1 }, V = { 18446744073709551556ULL }, W = { 3 };
            std::string src = vecToAsm("m0", U) + vecToAsm("m1", V) + vecToAsm("m2", W);
            src += "ldi s15, " + u64s(p) + "\nntt_butterfly m0, m1, m2\nhalt\n";
            VM vm = runSrc(src);
            BigInt P((long long)1); // construct via string for >2^63
            P = BigInt(std::to_string(p));
            BigInt BU = toBig(U), BV = toBig(V), BW = toBig(W);
            BigInt T = gjbin::mod(gjbin::mul(BV, BW), P);
            BigInt EU = gjbin::mod(gjbin::add(gjbin::mod(BU, P), T), P);
            BigInt EV = gjbin::mod(gjbin::sub(gjbin::add(gjbin::mod(BU, P), P), T), P);
            check(vm.ok && toBig(vm.m[0]) == EU && toBig(vm.m[1]) == EV, "ntt large 64-bit modulus");
            cases++;
        }
    }

    std::cout << (fails == 0 ? "GJ_ISA_V02_PERF OK" : "GJ_ISA_V02_PERF FAIL") << " fails=" << fails << " cases=" << cases << "\n";
    return fails ? 1 : 0;
}