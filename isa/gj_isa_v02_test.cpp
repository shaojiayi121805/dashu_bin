// GJ-ISA v0.2 binding test: production gjbin low-level vs reference oracle
#include "gj_isa.h"
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace gjisa;
using gjbin::BigInt;

static int fails = 0;
static void check(bool ok, const std::string &msg) { if (!ok) { std::cout << "FAIL: " << msg << "\n"; fails++; } }

static std::string vecToAsm(const std::string &mreg, const std::vector<u64> &v, const char *sreg = "s14", const char *treg = "m15") {
    std::string a;
    if (v.empty()) { a += "ldi s14, 0\nmzero " + mreg + "\n"; return a; }
    // build from the most significant limb down so the vector is little-endian limbs
    u64 hi = v.back();
    a += "ldi " + std::string(sreg) + ", " + std::to_string(hi) + "\n";
    a += "mset " + mreg + ", " + sreg + "\n";
    if (v.size() > 1) {
        a += "ldi s13, 64\n";
        for (size_t i = v.size() - 1; i-- > 0;) {
            a += "ldi " + std::string(sreg) + ", " + std::to_string(v[i]) + "\n";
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
static bool eqVec(const std::vector<u64> &a, const std::vector<u64> &b) { return a == b; }
static std::string vstr(const std::vector<u64> &v) {
    std::string s = "["; for (size_t i = 0; i < v.size(); i++) { if (i) s += ","; s += std::to_string(v[i]); } return s + "]";
}
struct RunOut { VM vm; };
static void runBoth(const Module &mod, VM &b, VM &r) {
    b = VM(); b.bindProd = true; b.mod = &mod; b.run();
    r = VM(); r.bindProd = false; r.mod = &mod; r.run();
}

int main() {
    std::mt19937_64 rng(0xC0FFEE123456789ULL);
    int cases = 0;
    // 1) m arithmetic: random vectors 1..12 limbs
    for (int t = 0; t < 80; t++) {
        size_t na = 1 + (size_t)(rng() % 12), nb = 1 + (size_t)(rng() % 12);
        std::vector<u64> A(na), B(nb);
        for (size_t i = 0; i < na; i++) A[i] = rng();
        for (size_t i = 0; i < nb; i++) B[i] = rng();
        if (t % 4 == 0) { A.assign(na, ~0ULL); B.assign(nb, ~0ULL); } // carry propagation stress
        if (t % 7 == 0) { for (size_t i = 0; i < na; i++) A[i] = (i & 1) ? 0 : ~0ULL; }
        u64 k = (t % 5 == 0) ? ~0ULL : (rng() & 0xFFFFFFFFULL);
        if (k == 0) k = 1;
        std::string asmS;
        asmS += vecToAsm("m0", A) + vecToAsm("m1", B);
        asmS += "ldi s12, " + std::to_string(k) + "\n";
        asmS += "madd m2, m0, m1\n";
        asmS += "msub m3, m0, m1\n";
        asmS += "mmul1 m4, m0, s12\n";
        asmS += "maddmul1 m5, m0, m1, s12\n";
        asmS += "msubmul1 m6, m0, m1, s12\n";
        asmS += "blowaddmul m7, m0, m1, s12\n";
        asmS += "halt\n";
        Module mod = assemble(asmS);
        VM b, r; runBoth(mod, b, r);
        bool same = (b.m[2] == r.m[2]) && (b.m[3] == r.m[3]) && (b.m[4] == r.m[4]) &&
                    (b.m[5] == r.m[5]) && (b.m[6] == r.m[6]) && (b.m[7] == r.m[7]) &&
                    (b.ok == r.ok) && (b.cf == r.cf);
        if (!same && fails < 5) {
            std::cout << "DIFF m case " << t << " add=" << vstr(b.m[2]) << "/" << vstr(r.m[2])
                      << " sub=" << vstr(b.m[3]) << "/" << vstr(r.m[3])
                      << " mul1=" << vstr(b.m[4]) << "/" << vstr(r.m[4])
                      << " addmul=" << vstr(b.m[5]) << "/" << vstr(r.m[5])
                      << " submul=" << vstr(b.m[6]) << "/" << vstr(r.m[6])
                      << " ok=" << b.ok << "/" << r.ok << " cf=" << b.cf << "/" << r.cf << "\n";
        }
        check(same, "m arithmetic bound/ref mismatch t=" + std::to_string(t));
        check(b.m[5] == b.m[7], "blowaddmul != maddmul1 t=" + std::to_string(t));
        // independent BigInt oracle for add/sub/mul1/addmul(mul1+add)
        BigInt BA = toBig(A), BB = toBig(B), BK((long long)k);
        if (k > 0x7FFFFFFFFFFFFFFFULL) BK = BigInt(std::to_string(k));
        check(toBig(b.m[2]) == gjbin::add(BA, BB), "madd oracle t=" + std::to_string(t) + " got=" + toBig(b.m[2]).toDec() + " exp=" + gjbin::add(BA, BB).toDec() + " A=" + BA.toDec() + " B=" + BB.toDec() + " m0=" + vstr(b.m[0]) + " m1=" + vstr(b.m[1]) + " m2=" + vstr(b.m[2]));
        // sub is modulo 2^(64*n), n=max(na,nb); oracle by unsigned compare
        std::vector<u64> expSub = [&]() {
            size_t n = na > nb ? na : nb; std::vector<u64> rr(n, 0); u64 br = 0;
            for (size_t i = 0; i < n; i++) {
                u64 av = i < na ? A[i] : 0, bv = i < nb ? B[i] : 0;
                unsigned __int128 sub = (unsigned __int128)bv + br;
                rr[i] = (u64)((unsigned __int128)av - sub); br = ((unsigned __int128)av < sub);
            }
            while (!rr.empty() && rr.back() == 0) rr.pop_back(); return rr;
        }();
        check(eqVec(b.m[3], expSub), "msub oracle t=" + std::to_string(t));
        check(toBig(b.m[4]) == gjbin::mul(BA, BK), "mmul1 oracle t=" + std::to_string(t));
        check(toBig(b.m[5]) == gjbin::add(BA, gjbin::mul(BB, BK)), "maddmul1 oracle t=" + std::to_string(t));
        if (b.stat.bindMadd && b.stat.bindMsub && b.stat.bindMmul1 && b.stat.bindMaddmul1 && b.stat.bindMsubmul1 && b.stat.refOps == 0) {}
        else check(false, "bound stats not populated t=" + std::to_string(t));
        check(r.stat.refOps > 0 && r.stat.bindMadd == 0, "ref stats not populated t=" + std::to_string(t));
        cases++;
    }
    // 2) Lehmer2 binding: random limbs + coefficients, compare bound/ref and BigInt oracle
    // production gjbin_lehmer2_eq/add_eq ABI takes nonnegative matrix coefficients
    struct Mat { unsigned long long a00, a01, a10, a11; bool add; };
    std::vector<Mat> mats = {
        {3, 1, 1, 2, false}, {1, 2, 1, 1, false}, {2, 1, 1, 3, false},
        {7, 5, 3, 4, true}, {1, 1, 1, 1, true}, {0, 1, 1, 0, true}
    };
    for (int t = 0; t < 80; t++) {
        size_t n = 1 + (size_t)(rng() % 8);
        std::vector<u64> X(n), Y(n);
        for (size_t i = 0; i < n; i++) { X[i] = rng(); Y[i] = rng(); }
        if (t % 3 == 0) { for (size_t i = 0; i < n; i++) { X[i] = ~0ULL; Y[i] = 1; } }
        Mat mt = mats[t % mats.size()];
        // small values make overflow-boundary tests less frequent; keep some big
        if (n >= 3) { for (size_t i = 2; i < n; i++) { X[i] = rng() >> (rng() % 63); Y[i] = rng() >> (rng() % 63); } }
        X[n-1] |= 1ULL; Y[n-1] |= 1ULL; // keep both vectors exactly n limbs (no trailing zero)
        std::string asmS;
        asmS += vecToAsm("m0", X) + vecToAsm("m1", Y);
        asmS += "ldi s8, " + std::to_string((u64)mt.a00) + "\n";
        asmS += "ldi s9, " + std::to_string((u64)mt.a01) + "\n";
        asmS += "ldi s10, " + std::to_string((u64)mt.a10) + "\n";
        asmS += "ldi s11, " + std::to_string((u64)mt.a11) + "\n";
        asmS += std::string(mt.add ? "mleh2add" : "mleh2") + " m2, m3, m0, m1\n";
        asmS += "halt\n";
        Module mod = assemble(asmS);
        VM b, r; runBoth(mod, b, r);
        check(b.m[2] == r.m[2] && b.m[3] == r.m[3] && b.ok == r.ok,
              "lehmer bound/ref mismatch t=" + std::to_string(t) + " add=" + std::to_string(mt.add));
        if (!(b.stat.bindLehmer == 1 && r.stat.refOps >= 1) && t < 6) {
            std::cout << "STATDBG t=" << t << " bindLehmer=" << b.stat.bindLehmer << " refOps=" << r.stat.refOps
                      << " b.ops=" << b.steps << " r.ops=" << r.steps << " bindProdB=" << b.bindProd << " bindProdR=" << r.bindProd << "\n";
            std::cout << "VECDBG X=" << vstr(X) << " Y=" << vstr(Y) << " m0=" << vstr(b.m[0]) << " m1=" << vstr(b.m[1]) << "\n";
        }
        check(b.stat.bindLehmer == 1 && r.stat.refOps >= 1, "lehmer stats t=" + std::to_string(t));
        BigInt BX = toBig(X), BY = toBig(Y);
        BigInt c00(std::to_string(mt.a00)), c01(std::to_string(mt.a01)), c10(std::to_string(mt.a10)), c11(std::to_string(mt.a11));
        BigInt ox = mt.add ? gjbin::add(gjbin::mul(c00, BX), gjbin::mul(c01, BY))
                           : gjbin::sub(gjbin::mul(c00, BX), gjbin::mul(c01, BY));
        BigInt oy = mt.add ? gjbin::add(gjbin::mul(c11, BY), gjbin::mul(c10, BX))
                           : gjbin::sub(gjbin::mul(c11, BY), gjbin::mul(c10, BX));
        bool nonneg = !ox.isNeg() && !oy.isNeg();
        check(b.ok == nonneg, "lehmer ok flag t=" + std::to_string(t) + " got=" + std::to_string(b.ok) + " exp=" + std::to_string(nonneg));
        if (nonneg) {
            if (!(toBig(b.m[2]) == ox && toBig(b.m[3]) == oy) && t < 4)
                std::cout << "LEHDBG t=" << t << " add=" << mt.add << " ok=" << b.ok
                          << " m2=" << vstr(b.m[2]) << " m3=" << vstr(b.m[3])
                          << " ox=" << ox.toDec() << " oy=" << oy.toDec() << "\n";
            check(toBig(b.m[2]) == ox && toBig(b.m[3]) == oy, "lehmer oracle mismatch t=" + std::to_string(t));
        }
        cases++;
    }
    std::cout << (fails == 0 ? "GJ_ISA_V02 OK" : "GJ_ISA_V02 FAIL") << " fails=" << fails << " cases=" << cases << "\n";
    return fails ? 1 : 0;
}