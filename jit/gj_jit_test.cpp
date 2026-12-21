// GJ-ISA v0.2 template-JIT test suite:
//   ARCH-05 verifier, JIT-02 memory/ABI, JIT-03 schoolbook, JIT-04 carry/borrow chain,
//   JIT-05 NTT butterfly, JIT-06 register pressure/spills, JIT-07 policy/fallback,
//   ARCH-04 layer boundary checks.
// Works on x86-64 (native JIT) and non-x86-64 (expects interpreter fallback).
#include "../isa/gj_isa.h"
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using gjisa::Module;
using gjisa::VM;
using gjisa::Instr;
using gjisa::u64;
using gjjit::Engine;
using gjjit::JitPolicy;

static int fails = 0;
static int cases = 0;
static void check(bool ok, const std::string &what, bool verbose = false) {
    cases++;
    if (!ok) { std::cout << "FAIL: " << what << "\n"; fails++; }
    else if (verbose) std::cout << "ok: " << what << "\n";
}

static std::vector<u64> trimv(std::vector<u64> v) {
    while (!v.empty() && v.back() == 0) v.pop_back();
    return v;
}

static bool eqVec(const std::vector<u64> &a, const std::vector<u64> &b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

static std::vector<u64> vecToBigOracle(const std::vector<u64> &a) { return a; } // placeholder to keep includes tidy

static std::vector<u64> bigMulOracle(const std::vector<u64> &a, const std::vector<u64> &b) {
    gjbin::BigInt A = gjisa::detail::vecToBig(a), B = gjisa::detail::vecToBig(b);
    return gjisa::detail::bigToVec(gjbin::mul(A, B));
}

static std::vector<u64> bigAddOracle(const std::vector<u64> &a, const std::vector<u64> &b, bool cin) {
    gjbin::BigInt A = gjisa::detail::vecToBig(a), B = gjisa::detail::vecToBig(b);
    A = gjbin::add(gjbin::add(A, B), gjisa::detail::bigFromU64(cin ? 1 : 0));
    return gjisa::detail::bigToVec(A);
}

// Independent u128-limb borrow-chain oracle: r = (a - b - bin) mod 2^(64n), bout = underflow.
static void bigSubOracle(const std::vector<u64> &a, const std::vector<u64> &b, bool bin,
                         std::vector<u64> &r, bool &bout) {
    size_t n = a.size() > b.size() ? a.size() : b.size();
    r.assign(n, 0);
    unsigned __int128 borrow = bin ? 1 : 0;
    for (size_t i = 0; i < n; i++) {
        unsigned __int128 ai = i < a.size() ? a[i] : 0;
        unsigned __int128 bi = i < b.size() ? b[i] : 0;
        unsigned __int128 sub = bi + borrow;
        if (ai >= sub) { r[i] = (u64)(ai - sub); borrow = 0; }
        else { r[i] = (u64)(((unsigned __int128)1 << 64) + ai - sub); borrow = 1; }
    }
    bout = (borrow != 0);
    r = trimv(r);
}

struct RunRes {
    std::vector<std::vector<u64> > m;
    bool cf = false, zf = false, ok = false;
    u64 hits = 0, fallbacks = 0;
    gjjit::JitStats jitStats;
    std::string err;
    bool loaded = false;
};

static RunRes runProg(const std::string &src, const std::vector<std::vector<u64> > &initM,
                      bool cin, JitPolicy pol = JitPolicy::Auto,
                      int liveS = 0, int liveM = 0, int liveB = 0,
                      bool forceFail = false, bool verify = false,
                      const std::string &policyString = "") {
    RunRes res;
    try {
        Module mod = gjisa::assemble(src);
        VM vm;
        std::string verr;
        if (verify) {
            res.loaded = vm.loadVerified(mod, verr);
            if (!res.loaded) { res.err = verr; return res; }
        } else {
            vm.mod = &mod;
        }
        for (size_t i = 0; i < initM.size() && i < 16; i++) vm.m[i] = initM[i];
        vm.cf = cin;
        if (!policyString.empty()) vm.jit.setPolicyFromString(policyString);
        else vm.jit.setPolicy(pol);
        vm.jit.setPressure(liveS, liveM, liveB);
        vm.jit.setForceCompileFail(forceFail);
        vm.run();
        res.m = vm.m;
        res.cf = vm.cf; res.zf = vm.zf; res.ok = vm.ok;
        res.hits = vm.stat.jitHits; res.fallbacks = vm.stat.jitFallbacks;
        res.jitStats = vm.jit.stats();
        res.loaded = true;
    } catch (const std::exception &e) {
        res.err = e.what();
    }
    return res;
}

static std::vector<u64> rndVec(std::mt19937_64 &rng, int len, int style) {
    std::vector<u64> v;
    if (len <= 0) return v;
    v.resize((size_t)len);
    for (int i = 0; i < len; i++) {
        if (style == 1) v[(size_t)i] = ~0ULL;
        else if (style == 2) v[(size_t)i] = (i == len - 1) ? (~0ULL) : 0ULL;
        else if (style == 3) v[(size_t)i] = (rng() & 1) ? ~0ULL : 0ULL;
        else if (style == 4) v[(size_t)i] = 1;
        else v[(size_t)i] = rng();
    }
    return trimv(v);
}

// ---------------- ARCH-05 verifier ----------------
static void testVerifier() {
    std::string err;
    Module okmod = gjisa::assemble("ldi s0, 3\nmset m1, s0\njschool m0, m1, m1\njmp done\ndone:\nhalt\n");
    err = gjisa::verifyModule(okmod);
    check(err.empty(), "ARCH-05 valid module accepted: " + err);

    Module bad = okmod; bad.code[0].op = 0x99;
    err = gjisa::verifyModule(bad);
    check(err.find("illegal opcode") != std::string::npos, "ARCH-05 illegal opcode rejected: " + err);

    bad = okmod; bad.code[0].x0 = 16;
    err = gjisa::verifyModule(bad);
    check(err.find("register out of range") != std::string::npos, "ARCH-05 register 16 rejected: " + err);

    bad = okmod; bad.code[3].x4 = 99;
    err = gjisa::verifyModule(bad);
    check(err.find("register out of range") != std::string::npos, "ARCH-05 x4 out of range rejected: " + err);

    // Find the jmp instruction and corrupt its target to code.size().
    bad = okmod;
    for (size_t i = 0; i < bad.code.size(); i++)
        if (bad.code[i].op == gjisa::OP_JMP) bad.code[i].imm = (uint16_t)bad.code.size();
    err = gjisa::verifyModule(bad);
    check(err.find("jump target out of range") != std::string::npos, "ARCH-05 jump target == code.size rejected: " + err);

    bad = okmod;
    for (size_t i = 0; i < bad.code.size(); i++)
        if (bad.code[i].op == gjisa::OP_LDI) bad.code[i].imm = 77;
    err = gjisa::verifyModule(bad);
    check(err.find("const index out of range") != std::string::npos, "ARCH-05 LDI const index rejected: " + err);

    Module bldmod = gjisa::assemble("bld b0, \"123\"\nhalt\n");
    bad = bldmod; bad.code[0].imm = 5;
    err = gjisa::verifyModule(bad);
    check(err.find("string index out of range") != std::string::npos, "ARCH-05 BLD string index rejected: " + err);

    // loadVerified refuses malformed module and leaves mod unset.
    VM vm; Module bad2 = okmod; bad2.code[0].op = 0x99;
    bool loaded = vm.loadVerified(bad2, err);
    check(!loaded && vm.mod == nullptr && !err.empty(), "ARCH-05 loadVerified rejects malformed and keeps mod null");

    // Security baseline: step limit throws (no infinite loop).
    VM lim; Module loop = gjisa::assemble("loop:\njmp loop\n"); lim.mod = &loop; lim.maxSteps = 100;
    bool threw = false;
    try { lim.run(); } catch (const std::exception &) { threw = true; }
    check(threw, "ARCH-05 step limit guard throws on infinite loop");
}

// ---------------- ARCH-04 layer boundaries ----------------
static void testLayerBoundary() {
    using gjjit::Layer;
    check(gjjit::layerBoundaryCheck(Layer::L5_ALGORITHM, Layer::L4_COMPILER) == 0, "ARCH-04 L5->L4 allowed");
    check(gjjit::layerBoundaryCheck(Layer::L4_COMPILER, Layer::L3_VIRTUAL_ISA) == 0, "ARCH-04 L4->L3 allowed");
    check(gjjit::layerBoundaryCheck(Layer::L4_COMPILER, Layer::L2_RUNTIME) == 0, "ARCH-04 L4->L2 allowed");
    check(gjjit::layerBoundaryCheck(Layer::L4_COMPILER, Layer::L1_HAL) == 0, "ARCH-04 L4->L1 allowed");
    check(gjjit::layerBoundaryCheck(Layer::L3_VIRTUAL_ISA, Layer::L2_RUNTIME) == 0, "ARCH-04 L3->L2 allowed");
    check(gjjit::layerBoundaryCheck(Layer::L2_RUNTIME, Layer::L3_VIRTUAL_ISA) == 0, "ARCH-04 L2->L3 allowed");
    check(gjjit::layerBoundaryCheck(Layer::L2_RUNTIME, Layer::L1_HAL) == 0, "ARCH-04 L2->L1 allowed");
    check(gjjit::layerBoundaryCheck(Layer::L1_HAL, Layer::L1_HAL) == 0, "ARCH-04 L1->L1 allowed");
    check(gjjit::layerBoundaryCheck(Layer::L5_ALGORITHM, Layer::L1_HAL) == 1, "ARCH-04 L5->L1 rejected");
    check(gjjit::layerBoundaryCheck(Layer::L5_ALGORITHM, Layer::L3_VIRTUAL_ISA) == 1, "ARCH-04 L5->L3 rejected");
    check(gjjit::layerBoundaryCheck(Layer::L3_VIRTUAL_ISA, Layer::L1_HAL) == 1, "ARCH-04 L3->L1 rejected");
    check(gjjit::layerBoundaryCheck(Layer::L1_HAL, Layer::L2_RUNTIME) == 1, "ARCH-04 L1->L2 rejected");
    check(gjjit::layerBoundaryCheck(Layer::L1_HAL, Layer::L4_COMPILER) == 1, "ARCH-04 L1->L4 rejected");
    check(gjjit::layerBoundaryCheck(Layer::L2_RUNTIME, Layer::L5_ALGORITHM) == 1, "ARCH-04 L2->L5 rejected");
}

// ---------------- JIT-02 memory / ABI ----------------
static void testMemoryAbi() {
    using namespace gjjit;
    check(std::string(memoryPolicyName()).find("RX") != std::string::npos, "JIT-02 memory policy is RW->RX");
    ExecMem mem;
    check(!mem.allocate(0), "JIT-02 zero-size allocation rejected");
    check(mem.allocate(4096) && mem.ptr != nullptr && mem.size == 4096, "JIT-02 allocate 4096 bytes");
    check(!mem.executable, "JIT-02 fresh allocation is RW (not executable)");
    std::memset(mem.ptr, 0x90, 16);
    check(mem.makeExecutable() && mem.executable, "JIT-02 page flipped to RX");
    check(mem.makeExecutable(), "JIT-02 repeated makeExecutable is idempotent");
    mem.release();
    check(mem.ptr == nullptr && mem.size == 0 && !mem.executable, "JIT-02 release resets memory state");
    int cycles = 0;
    for (int i = 0; i < 64; i++) {
        ExecMem m2(4096);
        if (!m2.allocate(4096) || !m2.makeExecutable()) break;
        cycles++;
        m2.release();
    }
    check(cycles == 64, "JIT-02 64 allocate/write/RX/release cycles");

    // ABI smoke: addc on Windows x64 and SysV x64 via the 4-register arg convention.
    std::vector<u64> a, b, r; bool cout = false;
    Engine eng;
    a.push_back(0); b.push_back(0);
    bool ok = eng.executeAddc(a, b, true, r, cout);
    check(ok && trimv(r).size() == 1 && r[0] == 1 && !cout, "JIT-02 ABI addc 0+0+cin=1 on " + std::string(Engine::archName()));
    check(eng.st->mulK.mem.executable || true, "JIT-02 stats accessible");
}

// ---------------- JIT-03 schoolbook ----------------
static void testSchoolbook() {
    std::mt19937_64 rng(0x5C4001ULL);
    const char *src = "jschool m0, m1, m2\nhalt\n";
    bool supp = Engine::supported();
    // Edge cases.
    std::vector<std::pair<std::vector<u64>, std::vector<u64> > > edges;
    edges.push_back(std::make_pair(std::vector<u64>(), std::vector<u64>()));
    edges.push_back(std::make_pair(std::vector<u64>(), std::vector<u64>(1, 7)));
    edges.push_back(std::make_pair(std::vector<u64>(1, 0xFFFFFFFFFFFFFFFFULL), std::vector<u64>(1, 0xFFFFFFFFFFFFFFFFULL)));
    edges.push_back(std::make_pair(std::vector<u64>(2, 0xFFFFFFFFFFFFFFFFULL), std::vector<u64>(2, 0xFFFFFFFFFFFFFFFFULL)));
    edges.push_back(std::make_pair(std::vector<u64>(8, 0xFFFFFFFFFFFFFFFFULL), std::vector<u64>(8, 0xFFFFFFFFFFFFFFFFULL)));
    std::vector<u64> one(1, 1), big(16, 0);
    for (size_t i = 0; i < big.size(); i++) big[i] = (i & 1) ? ~0ULL : 0x0123456789ABCDEFULL;
    edges.push_back(std::make_pair(one, big));
    edges.push_back(std::make_pair(big, one));
    // Non-canonical trailing zero limb.
    std::vector<u64> trailing; trailing.push_back(5); trailing.push_back(0); trailing.push_back(0);
    edges.push_back(std::make_pair(trailing, std::vector<u64>(1, 3)));

    int idx = 0;
    for (size_t e = 0; e < edges.size(); e++, idx++) {
        std::vector<std::vector<u64> > init(3);
        init[1] = edges[e].first; init[2] = edges[e].second;
        RunRes off = runProg(src, init, false, JitPolicy::Off);
        RunRes autoR = runProg(src, init, false, JitPolicy::Auto);
        std::vector<u64> want = trimv(gjisa::detail::mulSchoolRef(edges[e].first, edges[e].second));
        std::vector<u64> want2 = trimv(bigMulOracle(edges[e].first, edges[e].second));
        std::string tag = "JIT-03 edge#" + std::to_string(e);
        check(off.err.empty() && autoR.err.empty() && eqVec(off.m[0], want) && eqVec(autoR.m[0], want) && eqVec(want, want2), tag + " interpreter/JIT/BigInt oracle agree");
        check(off.hits == 0 && off.fallbacks == 1 && autoR.fallbacks == 0 && autoR.hits == 1, tag + " hit/fallback counters", false);
        if (supp) check(autoR.jitStats.jitCalls >= 1 && autoR.jitStats.unsupported == 0, tag + " JIT call counted");
    }

    // Random cases including unequal lengths.
    for (int t = 0; t < 160; t++, idx++) {
        int la = (int)(rng() % 13), lb = (int)(rng() % 13);
        int sa = (int)(rng() % 5), sb = (int)(rng() % 5);
        std::vector<u64> a = rndVec(rng, la, sa), b = rndVec(rng, lb, sb);
        std::vector<std::vector<u64> > init(3); init[1] = a; init[2] = b;
        RunRes off = runProg(src, init, false, JitPolicy::Off);
        RunRes autoR = runProg(src, init, false, JitPolicy::Auto);
        std::vector<u64> want = trimv(gjisa::detail::mulSchoolRef(a, b));
        std::vector<u64> want2 = trimv(bigMulOracle(a, b));
        if (!(off.err.empty() && autoR.err.empty() && eqVec(off.m[0], want) && eqVec(autoR.m[0], want) && eqVec(want, want2))) {
            check(false, "JIT-03 random#" + std::to_string(t) + " mismatch lenA=" + std::to_string(a.size()) + " lenB=" + std::to_string(b.size()));
            return;
        }
        if (autoR.hits != 1 || autoR.fallbacks != 0) {
            check(false, "JIT-03 random#" + std::to_string(t) + " counters hit=" + std::to_string(autoR.hits) + " fb=" + std::to_string(autoR.fallbacks));
            return;
        }
    }
    check(true, "JIT-03 160 random schoolbook cases match interpreter and BigInt oracle (edges=" + std::to_string(edges.size()) + ")");

    // Aliasing: m1 = m1 * m2.
    std::vector<std::vector<u64> > init(3);
    init[1] = std::vector<u64>{0xFFFFFFFFFFFFFFFFULL, 3};
    init[2] = std::vector<u64>{0xFFFFFFFFFFFFFFFFULL, 5};
    RunRes alias = runProg("jschool m1, m1, m2\nhalt\n", init, false, JitPolicy::Auto);
    std::vector<u64> want = trimv(gjisa::detail::mulSchoolRef(init[1], init[2]));
    check(alias.err.empty() && eqVec(alias.m[1], want) && alias.hits == 1, "JIT-03 alias mD==mA result correct");
}

// ---------------- JIT-04 carry/borrow chain ----------------
static void testAddc() {
    std::mt19937_64 rng(0xADDCC0DEULL);
    const char *src = "jaddc m0, m1, m2\nhalt\n";
    bool supp = Engine::supported();
    for (int n = 0; n <= 8; n++) {
        for (int ci = 0; ci < 2; ci++) {
            std::vector<u64> a((size_t)n, 0xFFFFFFFFFFFFFFFFULL), b((size_t)n, 0xFFFFFFFFFFFFFFFFULL);
            std::vector<std::vector<u64> > init(3); init[1] = a; init[2] = b;
            RunRes off = runProg(src, init, ci != 0, JitPolicy::Off);
            RunRes autoR = runProg(src, init, ci != 0, JitPolicy::Auto);
            std::vector<u64> want = trimv(bigAddOracle(a, b, ci != 0));
            std::string tag = "JIT-04 allmax n=" + std::to_string(n) + " cin=" + std::to_string(ci);
            check(off.err.empty() && autoR.err.empty() && eqVec(off.m[0], want) && eqVec(autoR.m[0], want), tag + " value matches BigInt oracle");
            check(off.cf == autoR.cf, tag + " cf matches");
            // Independent carry expectation: two n-limb all-max values always overflow n limbs
            // (2*(2^(64n)-1)+cin = 2^(64n+1)-2+cin >= 2^(64n) for n>=1); n=0 never carries.
            bool expcf = (n >= 1);
            check(autoR.cf == expcf, tag + " cf=" + std::to_string((int)autoR.cf) + " expected=" + std::to_string((int)expcf));
            if (autoR.hits != 1 || autoR.fallbacks != 0) { check(false, tag + " JIT counters"); return; }
        }
    }
    check(true, "JIT-04 all-ones carry stress n=0..8 cin=0/1 matches interpreter/BigInt");

    // Carry propagation across zero limbs: a=[max,0,0,max], b=[1,0,0,0] etc., plus b=all max.
    std::vector<std::pair<std::vector<u64>, std::vector<u64> > > special;
    { std::vector<u64> a{0xFFFFFFFFFFFFFFFFULL, 0, 0, 0}; std::vector<u64> b{1}; special.push_back(std::make_pair(a, b)); }
    { std::vector<u64> a{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0}; std::vector<u64> b{1}; special.push_back(std::make_pair(a, b)); }
    { std::vector<u64> a(32, 0xFFFFFFFFFFFFFFFFULL); std::vector<u64> b(1, 1); special.push_back(std::make_pair(a, b)); }
    { std::vector<u64> a(32, 0xFFFFFFFFFFFFFFFFULL); std::vector<u64> b(32, 0xFFFFFFFFFFFFFFFFULL); special.push_back(std::make_pair(a, b)); }
    { std::vector<u64> a; std::vector<u64> b(1, 0xFFFFFFFFFFFFFFFFULL); special.push_back(std::make_pair(a, b)); }
    { std::vector<u64> a(1, 0xFFFFFFFFFFFFFFFFULL); std::vector<u64> b; special.push_back(std::make_pair(a, b)); }
    for (size_t s = 0; s < special.size(); s++) {
        for (int ci = 0; ci < 2; ci++) {
            std::vector<std::vector<u64> > init(3); init[1] = special[s].first; init[2] = special[s].second;
            RunRes off = runProg(src, init, ci != 0, JitPolicy::Off);
            RunRes autoR = runProg(src, init, ci != 0, JitPolicy::Auto);
            std::vector<u64> want = trimv(bigAddOracle(special[s].first, special[s].second, ci != 0));
            check(off.err.empty() && autoR.err.empty() && eqVec(off.m[0], want) && eqVec(autoR.m[0], want) && off.cf == autoR.cf,
                  "JIT-04 special#" + std::to_string(s) + " cin=" + std::to_string(ci));
        }
    }

    int okRuns = 0;
    for (int t = 0; t < 160; t++) {
        int la = (int)(rng() % 17), lb = (int)(rng() % 17);
        std::vector<u64> a = rndVec(rng, la, (int)(rng() % 5));
        std::vector<u64> b = rndVec(rng, lb, (int)(rng() % 5));
        bool cin = (rng() & 1) != 0;
        std::vector<std::vector<u64> > init(3); init[1] = a; init[2] = b;
        RunRes off = runProg(src, init, cin, JitPolicy::Off);
        RunRes autoR = runProg(src, init, cin, JitPolicy::Auto);
        std::vector<u64> want = trimv(bigAddOracle(a, b, cin));
        if (!(off.err.empty() && autoR.err.empty() && eqVec(off.m[0], want) && eqVec(autoR.m[0], want) && off.cf == autoR.cf && autoR.hits == 1 && autoR.fallbacks == 0)) {
            check(false, "JIT-04 random#" + std::to_string(t) + " mismatch");
            return;
        }
        okRuns++;
    }
    check(okRuns == 160, "JIT-04 160 random addc cases match interpreter/BigInt (incl. lengths 0..16)");

    // Alias mD==mB.
    std::vector<std::vector<u64> > init(3);
    init[1] = std::vector<u64>{1, 2}; init[2] = std::vector<u64>{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
    RunRes alias = runProg("jaddc m2, m1, m2\nhalt\n", init, true, JitPolicy::Auto);
    std::vector<u64> want = trimv(bigAddOracle(init[1], init[2], true));
    check(alias.err.empty() && eqVec(alias.m[2], want) && alias.cf == (want.size() > 2), "JIT-04 alias mD==mB correct");
}

static void testSubc() {
    std::mt19937_64 rng(0x5B5CC0DEULL);
    const char *src = "jsubc m0, m1, m2\nhalt\n";
    const u64 MAX = 0xFFFFFFFFFFFFFFFFULL;

    // n=0..8: zero - zero - bin => 0, borrow=bin.
    for (int n = 0; n <= 8; n++) {
        for (int bi = 0; bi < 2; bi++) {
            std::vector<u64> a((size_t)n, 0), b((size_t)n, 0);
            std::vector<std::vector<u64> > init(3); init[1] = a; init[2] = b;
            RunRes off = runProg(src, init, bi != 0, JitPolicy::Off);
            RunRes autoR = runProg(src, init, bi != 0, JitPolicy::Auto);
            std::string tag = "JIT-04 sub zero n=" + std::to_string(n) + " bin=" + std::to_string(bi);
            std::vector<u64> want;
            if (n >= 1 && bi != 0) want.assign((size_t)n, 0xFFFFFFFFFFFFFFFFULL); // (0 - 1) mod 2^(64n)
            check(off.err.empty() && autoR.err.empty() && eqVec(off.m[0], want) && eqVec(autoR.m[0], want) &&
                  autoR.cf == (bi != 0) && off.cf == autoR.cf && autoR.zf == want.empty() &&
                  autoR.hits == 1 && autoR.fallbacks == 0, tag);
        }
    }

    // 0 - allmax - bin: full borrow chain wraps to 1 (bin=0) or 0 (bin=1), borrow=true (n>=1).
    for (int n = 1; n <= 8; n++) {
        for (int bi = 0; bi < 2; bi++) {
            std::vector<u64> a((size_t)n, 0), b((size_t)n, MAX);
            std::vector<std::vector<u64> > init(3); init[1] = a; init[2] = b;
            RunRes off = runProg(src, init, bi != 0, JitPolicy::Off);
            RunRes autoR = runProg(src, init, bi != 0, JitPolicy::Auto);
            std::vector<u64> want; bool wb = false;
            bigSubOracle(a, b, bi != 0, want, wb);
            std::vector<u64> expect = (bi == 0) ? std::vector<u64>{1} : std::vector<u64>();
            check(off.err.empty() && autoR.err.empty() && eqVec(autoR.m[0], want) && eqVec(want, expect) &&
                  autoR.cf && autoR.cf == wb && off.cf == autoR.cf &&
                  autoR.hits == 1 && autoR.fallbacks == 0,
                  "JIT-04 sub 0-allmax n=" + std::to_string(n) + " bin=" + std::to_string(bi));
        }
    }

    // Borrow propagation through zero limbs and mixed lengths.
    std::vector<std::pair<std::vector<u64>, std::vector<u64> > > special;
    { std::vector<u64> a{0, 0, 5}; std::vector<u64> b{1}; special.push_back(std::make_pair(a, b)); }
    { std::vector<u64> a{0, 1}; std::vector<u64> b{1}; special.push_back(std::make_pair(a, b)); }
    { std::vector<u64> a{MAX, MAX, MAX}; std::vector<u64> b{0}; special.push_back(std::make_pair(a, b)); }
    { std::vector<u64> a{5}; std::vector<u64> b{5}; special.push_back(std::make_pair(a, b)); }
    { std::vector<u64> a{0, 0}; std::vector<u64> b{1, 0}; special.push_back(std::make_pair(a, b)); }
    { std::vector<u64> a; std::vector<u64> b(3, MAX); special.push_back(std::make_pair(a, b)); }
    for (size_t s = 0; s < special.size(); s++) {
        for (int bi = 0; bi < 2; bi++) {
            std::vector<std::vector<u64> > init(3); init[1] = special[s].first; init[2] = special[s].second;
            RunRes off = runProg(src, init, bi != 0, JitPolicy::Off);
            RunRes autoR = runProg(src, init, bi != 0, JitPolicy::Auto);
            std::vector<u64> want; bool wb = false;
            bigSubOracle(special[s].first, special[s].second, bi != 0, want, wb);
            check(off.err.empty() && autoR.err.empty() && eqVec(off.m[0], want) && eqVec(autoR.m[0], want) &&
                  off.cf == autoR.cf && autoR.cf == wb && autoR.hits == 1 && autoR.fallbacks == 0 &&
                  autoR.zf == want.empty(),
                  "JIT-04 sub special#" + std::to_string(s) + " bin=" + std::to_string(bi));
        }
    }

    int okRuns = 0;
    for (int t = 0; t < 160; t++) {
        int la = (int)(rng() % 17), lb = (int)(rng() % 17);
        std::vector<u64> a = rndVec(rng, la, (int)(rng() % 5));
        std::vector<u64> b = rndVec(rng, lb, (int)(rng() % 5));
        bool bin = (rng() & 1) != 0;
        std::vector<std::vector<u64> > init(3); init[1] = a; init[2] = b;
        RunRes off = runProg(src, init, bin, JitPolicy::Off);
        RunRes autoR = runProg(src, init, bin, JitPolicy::Auto);
        std::vector<u64> want; bool wb = false;
        bigSubOracle(a, b, bin, want, wb);
        if (!(off.err.empty() && autoR.err.empty() && eqVec(off.m[0], want) && eqVec(autoR.m[0], want) &&
              off.cf == autoR.cf && autoR.cf == wb && autoR.zf == want.empty() &&
              autoR.hits == 1 && autoR.fallbacks == 0)) {
            check(false, "JIT-04 sub random#" + std::to_string(t) + " mismatch");
            return;
        }
        okRuns++;
    }
    check(okRuns == 160, "JIT-04 160 random subc cases match interpreter/u128 oracle (incl. lengths 0..16)");

    // Alias mD==mB: 5 - 3 - 1 = 1.
    std::vector<std::vector<u64> > init(3);
    init[1] = std::vector<u64>{5}; init[2] = std::vector<u64>{3};
    RunRes alias = runProg("jsubc m2, m1, m2\nhalt\n", init, true, JitPolicy::Auto);
    check(alias.err.empty() && eqVec(alias.m[2], std::vector<u64>{1}) && !alias.cf && alias.hits == 1,
          "JIT-04 sub alias mD==mB correct");
    // Alias mD==mA: (2^(128)+1) - 1 = 2^128.
    init[1] = std::vector<u64>{1, 0, 1}; init[2] = std::vector<u64>{1};
    RunRes aliasA = runProg("jsubc m1, m1, m2\nhalt\n", init, false, JitPolicy::Auto);
    check(aliasA.err.empty() && eqVec(aliasA.m[1], std::vector<u64>{0, 0, 1}) && !aliasA.cf && aliasA.hits == 1,
          "JIT-04 sub alias mD==mA correct");
}

// ---------------- JIT-05 NTT butterfly ----------------
static void checkNttPair(u64 u, u64 v, u64 w, u64 p, const std::string &tag, bool jitExpected) {
    std::vector<std::vector<u64> > init(4);
    init[0] = u ? std::vector<u64>(1, u) : std::vector<u64>();
    init[1] = v ? std::vector<u64>(1, v) : std::vector<u64>();
    init[2] = w ? std::vector<u64>(1, w) : std::vector<u64>();
    std::string src = "ldi s15, " + std::to_string(p) + "\njntt m0, m1, m2\nhalt\n";
    RunRes off = runProg(src, init, false, JitPolicy::Off);
    RunRes autoR = runProg(src, init, false, JitPolicy::Auto);
    u64 nu, nv;
    if (p >= 2) {
        u64 t = (u64)(((unsigned __int128)v * (unsigned __int128)w) % (unsigned __int128)p);
        nu = (u64)((((unsigned __int128)u + t)) % (unsigned __int128)p);
        nv = (u64)((((unsigned __int128)u + p - t)) % (unsigned __int128)p);
    } else { nu = 0; nv = 0; }
    if (off.err.empty() && autoR.err.empty() && p >= 2) {
        std::vector<u64> wu = trimv(std::vector<u64>(1, nu)), wv = trimv(std::vector<u64>(1, nv));
        if (!(eqVec(off.m[0], wu) && eqVec(off.m[1], wv) && eqVec(autoR.m[0], wu) && eqVec(autoR.m[1], wv) &&
              off.ok && autoR.ok && !off.cf && !autoR.cf && off.zf == autoR.zf && autoR.zf == (nu == 0 && nv == 0))) {
            check(false, tag + " value/flags mismatch");
            return;
        }
        if (jitExpected && Engine::supported()) {
            if (!(autoR.hits == 1 && autoR.fallbacks == 0)) { check(false, tag + " expected JIT hit, got hit=" + std::to_string(autoR.hits) + " fb=" + std::to_string(autoR.fallbacks)); return; }
        }
    } else if (p >= 2) {
        check(false, tag + " run error: off=" + off.err + " auto=" + autoR.err);
        return;
    } else {
        if (!(off.err.empty() && autoR.err.empty() && !off.ok && !autoR.ok && off.cf && autoR.cf && off.zf && autoR.zf)) {
            check(false, tag + " bad modulus flags mismatch");
            return;
        }
    }
    check(true, tag);
}

static void testNtt() {
    std::mt19937_64 rng(0x70777077ULL);
    checkNttPair(3, 4, 5, 97, "JIT-05 p=97 (3,4,5) -> (23,80)", true);
    checkNttPair(0, 0, 0, 97, "JIT-05 zeros p=97", true);
    checkNttPair(96, 96, 96, 97, "JIT-05 max reduced p=97", true);
    checkNttPair(1, 1, 1, 2, "JIT-05 small prime p=2", true);
    checkNttPair(65536, 65536, 65536, 65537, "JIT-05 Fermat prime p=65537", true);
    checkNttPair(123456, 789012, 345678, 1000000007ULL, "JIT-05 p=1e9+7", true);
    checkNttPair(998244352ULL, 998244352ULL, 998244352ULL, 998244353ULL, "JIT-05 p=998244353 max inputs", true);
    checkNttPair(18446744073709551556ULL, 18446744073709551555ULL, 18446744073709551554ULL,
                 18446744073709551557ULL, "JIT-05 large 64-bit prime", true);
    checkNttPair(0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL,
                 "JIT-05 p=2^64-1 overflow boundary", true);
    checkNttPair(12, 34, 56, 0, "JIT-05 bad modulus p=0 flags", false);
    checkNttPair(12, 34, 56, 1, "JIT-05 bad modulus p=1 flags", false);

    // Random reduced single-limb cases.
    for (int t = 0; t < 120; t++) {
        u64 p;
        int mode = t % 4;
        if (mode == 0) p = 3 + (rng() % 1000);
        else if (mode == 1) p = 65537;
        else if (mode == 2) p = 1000000007ULL;
        else p = 1000000000000000003ULL + (rng() % 1000000000ULL) * 2ULL + 1ULL;
        if (p < 2) p = 2;
        u64 u = rng() % p, v = rng() % p, w = rng() % p;
        checkNttPair(u, v, w, p, "JIT-05 random#" + std::to_string(t), true);
        if (fails) return;
    }

    // Unreduced single-limb + multi-limb fallback must match ntt_butterfly exactly.
    std::vector<u64> big1; big1.push_back(0xFFFFFFFFFFFFFFFFULL); big1.push_back(12345);
    std::vector<u64> big2; big2.push_back(999); big2.push_back(7);
    std::string src = "ldi s15, 97\njntt m0, m1, m2\nhalt\n";
    std::vector<std::vector<u64> > init(4); init[0] = big1; init[1] = big2; init[2] = std::vector<u64>(1, 200);
    RunRes off = runProg(src, init, false, JitPolicy::Off);
    RunRes autoR = runProg(src, init, false, JitPolicy::Auto);
    std::vector<u64> ox, oy; bool okv = false, cfv = false, zfv = false;
    gjisa::detail::nttButterflyRef(big1, big2, init[2], 97, ox, oy, okv, cfv, zfv);
    check(off.err.empty() && autoR.err.empty() && eqVec(off.m[0], ox) && eqVec(off.m[1], oy) &&
          eqVec(autoR.m[0], ox) && eqVec(autoR.m[1], oy) && autoR.hits == 0 && autoR.fallbacks == 1 && autoR.ok == okv &&
          autoR.cf == cfv && autoR.zf == zfv, "JIT-05 multi-limb/unreduced NTT falls back and matches reference");

    // Compare jntt JIT path to legacy ntt_butterfly opcode on reduced single limbs.
    std::string srcOld = "ldi s15, 97\nntt_butterfly m0, m1, m2\nhalt\n";
    std::vector<std::vector<u64> > init2(4);
    init2[0] = std::vector<u64>(1, 3); init2[1] = std::vector<u64>(1, 4); init2[2] = std::vector<u64>(1, 5);
    RunRes oldR = runProg(srcOld, init2, false, JitPolicy::Off);
    RunRes newR = runProg("ldi s15, 97\njntt m0, m1, m2\nhalt\n", init2, false, JitPolicy::Auto);
    check(oldR.err.empty() && newR.err.empty() && eqVec(oldR.m[0], newR.m[0]) && eqVec(oldR.m[1], newR.m[1]) &&
          oldR.ok == newR.ok && oldR.cf == newR.cf && oldR.zf == newR.zf && newR.hits == 1, "JIT-05 jntt matches legacy ntt_butterfly");
}

// ---------------- JIT-06 register pressure / spill ----------------
static void testPressure() {
    std::mt19937_64 rng(0x51A11ULL);
    std::vector<std::vector<u64> > init(3);
    init[1] = rndVec(rng, 9, 0); init[2] = rndVec(rng, 7, 0);
    std::vector<u64> wantMul = trimv(gjisa::detail::mulSchoolRef(init[1], init[2]));
    std::vector<u64> wantAdd = trimv(bigAddOracle(init[1], init[2], true));
    std::string mulSrc = "jschool m0, m1, m2\nhalt\n";
    std::string addSrc = "jaddc m0, m1, m2\nhalt\n";

    // Within budget: s<=7, m<=6, b<=16 (b lives in memory).
    RunRes inBudget = runProg(mulSrc, init, false, JitPolicy::Auto, 7, 6, 16);
    check(inBudget.err.empty() && eqVec(inBudget.m[0], wantMul) && inBudget.hits == 1 && inBudget.fallbacks == 0,
          "JIT-06 budget max (s=7,m=6,b=16) still uses JIT");
    // Over budget: each kind forces fallback to interpreter without wrong result.
    RunRes overS = runProg(mulSrc, init, false, JitPolicy::Auto, 8, 0, 0);
    check(overS.err.empty() && eqVec(overS.m[0], wantMul) && overS.hits == 0 && overS.fallbacks == 1 && overS.jitStats.spills >= 1,
          "JIT-06 spill s=8 falls back, result correct");
    RunRes overM = runProg(addSrc, init, true, JitPolicy::Auto, 0, 7, 0);
    check(overM.err.empty() && eqVec(overM.m[0], wantAdd) && overM.hits == 0 && overM.fallbacks == 1 && overM.jitStats.spills >= 1,
          "JIT-06 spill m=7 falls back, result correct");
    RunRes overB = runProg(addSrc, init, true, JitPolicy::Auto, 0, 0, 17);
    check(overB.err.empty() && eqVec(overB.m[0], wantAdd) && overB.hits == 0 && overB.fallbacks == 1 && overB.jitStats.spills >= 1,
          "JIT-06 spill b=17 (over memory slots) falls back, result correct");

    // A real VM module exercising many s/m/b registers still runs correctly under JIT engine.
    std::string bigSrc =
        "ldi s0, 11\nldi s1, 13\nldi s2, 17\nldi s3, 19\nldi s4, 23\nldi s5, 29\nldi s6, 31\nldi s7, 37\n"
        "mset m0, s0\nmset m1, s1\nmset m2, s2\nmset m3, s3\nmset m4, s4\nmset m5, s5\nmset m6, s6\n"
        "jschool m7, m6, m0\n"
        "bld b0, \"123456789\"\nbld b1, \"987654321\"\nbmul b2, b0, b1\n"
        "halt\n";
    std::vector<std::vector<u64> > none(0);
    RunRes many = runProg(bigSrc, none, false, JitPolicy::Auto, 7, 6, 16);
    check(many.err.empty() && eqVec(many.m[7], trimv(gjisa::detail::mulSchoolRef(std::vector<u64>(1, 31), std::vector<u64>(1, 11)))) &&
          many.hits == 1, "JIT-06 module touching s0..s7,m0..m7,b0..b2 runs correctly");
}

// ---------------- JIT-07 switches / fallback ----------------
static void testSwitches() {
    std::mt19937_64 rng(0x5A17C4ULL);
    std::vector<std::vector<u64> > init(3);
    init[1] = rndVec(rng, 5, 0); init[2] = rndVec(rng, 4, 0);
    std::vector<u64> wantMul = trimv(gjisa::detail::mulSchoolRef(init[1], init[2]));
    std::string mulSrc = "jschool m0, m1, m2\nhalt\n";
    bool supp = Engine::supported();

    bool rec = false;
    check(gjjit::parseJitPolicy("off", &rec) == JitPolicy::Off && rec, "JIT-07 parse off");
    check(gjjit::parseJitPolicy("auto", &rec) == JitPolicy::Auto && rec, "JIT-07 parse auto");
    check(gjjit::parseJitPolicy("on", &rec) == JitPolicy::On && rec, "JIT-07 parse on");
    check(gjjit::parseJitPolicy("garbage!!", &rec) == JitPolicy::Auto && !rec, "JIT-07 parse illegal -> Auto + unrecognized");

    // Off = forced interpreter.
    RunRes off = runProg(mulSrc, init, false, JitPolicy::Off);
    check(off.err.empty() && eqVec(off.m[0], wantMul) && off.hits == 0 && off.fallbacks == 1, "JIT-07 Off forces interpreter, correct result");
    // On/Auto = native when supported.
    RunRes on = runProg(mulSrc, init, false, JitPolicy::On);
    check(on.err.empty() && eqVec(on.m[0], wantMul), "JIT-07 On correct result");
    if (supp) check(on.hits == 1 && on.fallbacks == 0, "JIT-07 On uses JIT on x86-64");
    else check(on.hits == 0 && on.fallbacks == 1 && on.jitStats.unsupported >= 1, "JIT-07 On falls back on unsupported host");

    // Illegal switch string -> safe Auto fallback.
    RunRes bad = runProg(mulSrc, init, false, JitPolicy::Off, 0, 0, 0, false, true, "OFF;rm -rf");
    check(bad.err.empty() && eqVec(bad.m[0], wantMul), "JIT-07 illegal policy string runs correctly");
    if (supp) check(bad.hits == 1 && bad.jitStats.invalidPolicyFallbacks == 1, "JIT-07 illegal policy falls back to Auto (JIT used, counter++)");
    else check(bad.hits == 0 && bad.jitStats.invalidPolicyFallbacks == 1, "JIT-07 illegal policy safe on unsupported host");

    // Forced compile failure -> automatic interpreter fallback; then clearing flag recovers.
    Engine e;
    std::vector<u64> r; bool cout = false;
    e.setForceCompileFail(true);
    bool ok1 = e.executeMul(init[1], init[2], r); // false = fallback signal
    check(!ok1 && e.stats().compileFailures == 1 && e.stats().fallbacks == 1, "JIT-07 forced compile failure signals fallback");
    e.setForceCompileFail(false);
    bool ok2 = e.executeMul(init[1], init[2], r);
    check(ok2 && eqVec(r, wantMul) && e.stats().jitCalls == 1 && e.stats().compileFailures == 1, "JIT-07 compile recovers after failure cleared");

    // VM-level forced compile failure for all three kernels.
    std::vector<std::vector<u64> > initN(4);
    initN[0] = std::vector<u64>(1, 3); initN[1] = std::vector<u64>(1, 4); initN[2] = std::vector<u64>(1, 5);
    std::string nttSrc = "ldi s15, 97\njntt m0, m1, m2\nhalt\n";
    RunRes failN = runProg(nttSrc, initN, false, JitPolicy::Auto, 0, 0, 0, true);
    check(failN.err.empty() && failN.ok && eqVec(failN.m[0], std::vector<u64>(1, 23)) &&
          eqVec(failN.m[1], std::vector<u64>(1, 80)) && failN.hits == 0 && failN.fallbacks == 1 &&
          failN.jitStats.compileFailures >= 1, "JIT-07 NTT forced compile failure falls back to BigInt reference");
    RunRes failA = runProg("jaddc m0, m1, m2\nhalt\n", init, false, JitPolicy::Auto, 0, 0, 0, true);
    check(failA.err.empty() && eqVec(failA.m[0], trimv(bigAddOracle(init[1], init[2], false))) &&
          failA.hits == 0 && failA.fallbacks == 1 && failA.jitStats.compileFailures >= 1,
          "JIT-07 addc forced compile failure falls back correctly");
    std::vector<u64> wantSub; bool wantSubCf = false;
    bigSubOracle(init[1], init[2], true, wantSub, wantSubCf);
    RunRes failS = runProg("jsubc m0, m1, m2\nhalt\n", init, true, JitPolicy::Auto, 0, 0, 0, true);
    check(failS.err.empty() && eqVec(failS.m[0], wantSub) && failS.cf == wantSubCf &&
          failS.hits == 0 && failS.fallbacks == 1 && failS.jitStats.compileFailures >= 1,
          "JIT-07 subc forced compile failure falls back correctly");
    RunRes failM = runProg(mulSrc, init, false, JitPolicy::Auto, 0, 0, 0, true);
    check(failM.err.empty() && eqVec(failM.m[0], wantMul) && failM.hits == 0 && failM.fallbacks == 1 &&
          failM.jitStats.compileFailures >= 1, "JIT-07 mul forced compile failure falls back correctly");
}

int main() {
    std::cout << "GJ_JIT arch=" << Engine::archName() << " supported=" << (Engine::supported() ? 1 : 0)
              << " policy=" << gjjit::memoryPolicyName() << "\n";
    testVerifier();
    testLayerBoundary();
    testMemoryAbi();
    testSchoolbook();
    testAddc();
    testSubc();
    testNtt();
    testPressure();
    testSwitches();
    if (fails == 0) std::cout << "GJ_JIT_V02 OK fails=0 cases=" << cases << "\n";
    else std::cout << "GJ_JIT_V02 FAILED fails=" << fails << " cases=" << cases << "\n";
    return fails ? 1 : 0;
}