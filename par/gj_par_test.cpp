// v0.5 GJ-PAR tests: PAR-01..PAR-05 correctness + counters.
// Build: g++ -O2 -std=c++17 -pthread gj_par_test.cpp -o gj_par_test
// ARM64 portable core: add -DGJ_PAR_NO_IR (skips IR adapter/IR checks).
#include "gj_par.h"
#ifndef GJ_PAR_NO_IR
#include "gj_par_ir.h"
#endif
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace gjpar;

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

static std::uint64_t gRng = 0x0123456789abcdefULL;
static u64 nextRand() {
    gRng += 0x9e3779b97f4a7c15ULL;
    u64 z = gRng;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static Limbs randomLimbs(std::size_t n) {
    Limbs v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = nextRand();
    if (!v.empty() && v.back() == 0) v.back() = 1;
    trimLimbs(v);
    return v;
}
static std::vector<u32> randomVec(std::size_t n, u32 mod) {
    std::vector<u32> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = (u32)(nextRand() % mod);
    return v;
}
static bool eqLimbs(const Limbs &a, const Limbs &b) { return cmpLimbs(a, b) == 0; }

static void testScheduler() {
    // PAR-01: dependencies, result propagation, maxThreads cap
    {
        ParallelPolicy p;
        p.hardwareThreads = 8;
        p.maxThreadsCap = 4;
        Executor ex(4);
        TaskGraph g;
        std::vector<int> val(4, -1);
        auto a = g.addTask([&]() { val[0] = 1; });
        auto b = g.addTask([&]() { val[1] = val[0] + 10; }, {a});
        auto c = g.addTask([&]() { val[2] = val[0] + 20; }, {a});
        g.addTask([&]() { val[3] = val[1] + val[2]; }, {b, c});
        ExecStats st = ex.run(g, 2);
        CHECK(st.tasks == 4 && st.executed == 4 && st.workerLimit == 2);
        CHECK(st.maxConcurrency <= 2);
        CHECK(val[0] == 1 && val[1] == 11 && val[2] == 21 && val[3] == 32);
    }
    // cap = 2 on many independent tasks; cap=1 forces single-thread
    {
        Executor ex(4);
        TaskGraph g;
        std::atomic<int> ran{0};
        const int N = 8;
        for (int i = 0; i < N; ++i) {
            g.addTask([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                ran.fetch_add(1);
            });
        }
        ExecStats st2 = ex.run(g, 2);
        CHECK(st2.executed == N && st2.maxConcurrency <= 2 && st2.maxConcurrency >= 1 && ran.load() == N);
        ran.store(0);
        ExecStats st1 = ex.run(g, 1);
        CHECK(st1.executed == N && st1.maxConcurrency == 1 && ran.load() == N);
    }
    // exception propagation: thrower's dependent is NOT run; executor remains reusable
    {
        Executor ex(2);
        std::atomic<int> depRan{0};
        TaskGraph g;
        auto a = g.addTask([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            throw std::runtime_error("planned boom");
        });
        g.addTask([&]() { depRan.fetch_add(1); }, {a});
        bool threw = false;
        std::string msg;
        try {
            ex.run(g, 2);
        } catch (const std::exception &e) {
            threw = true;
            msg = e.what();
        }
        CHECK(threw);
        CHECK_MSG(msg.find("planned boom") != std::string::npos, msg);
        CHECK(depRan.load() == 0);
        std::atomic<int> ok{0};
        TaskGraph g2;
        g2.addTask([&]() { ok.fetch_add(1); });
        ExecStats st = ex.run(g2, 2);
        CHECK(st.executed == 1 && ok.load() == 1);
    }
    // invalid dependency rejected
    {
        TaskGraph g;
        bool threw = false;
        try {
            g.addTask([]() {}, {0});
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw);
    }
}

static void testPolicy() {
    ParallelPolicy p;
    p.hardwareThreads = 8;
    p.maxThreadsCap = 4;
    CHECK(p.allowedThreads(0) == 4);
    CHECK(p.allowedThreads(2) == 2);
    CHECK(p.allowedThreads(1) == 1);
    CHECK(p.chooseKaraThreads(16) == 1); // small stays serial
    CHECK(p.chooseKaraThreads(512) == 1);
    CHECK(p.chooseKaraThreads(1023) == 1);
    unsigned k1024 = p.chooseKaraThreads(1024);
    CHECK(k1024 == 3);
    unsigned kbig = p.chooseKaraThreads(4096);
    CHECK(kbig >= 2 && kbig <= 4);
    ParallelPolicy p2 = p;
    p2.hardwareThreads = 2;
    CHECK(p2.allowedThreads() == 2 && p2.chooseKaraThreads(4096) <= 2);
    ParallelPolicy p1 = p;
    p1.hardwareThreads = 1;
    CHECK(p1.allowedThreads() == 1 && p1.chooseKaraThreads(4096) == 1);
    CHECK(p.chooseNttThreads(16384) == 1);
    CHECK(p.chooseNttThreads(65536) == 1);
    CHECK(p.chooseNttThreads(131071) == 1);
    CHECK(p.chooseNttThreads(131072) == 2);
    CHECK(p.chooseNttThreads(262144) == 4);
    CHECK(p.chooseNttThreads(1048576) == 4);
    CHECK(p2.chooseNttThreads(1048576) == 2);
    ParallelContext ctx(p, 4);
    CHECK(ctx.maxThreads() == 4);
    ParallelContext ctx1(p, 1);
    CHECK(ctx1.maxThreads() == 1);
}

static void testKaratsuba() {
    // Known product carries: (2^64-1)^2 = 2^128 - 2^65 + 1
    {
        Limbs a{Limb(~0ULL)};
        Limbs ref{1ULL, Limb(~0ULL) - 1ULL};
        Limbs r = schoolbookMul(a, a);
        CHECK(eqLimbs(r, ref));
        ParallelPolicy p;
        p.hardwareThreads = 4;
        ParallelContext ctx(p);
        CHECK(eqLimbs(karatsubaParallel(a, a, ctx), ref));
    }
    ParallelPolicy p;
    p.hardwareThreads = 4;
    p.maxThreadsCap = 4;
    // Default policy keeps Karatsuba serial below 1024 limbs (64 Kbit); lower the
    // test threshold so parallel correctness is exercised at smaller sizes too.
    ParallelPolicy pt = p;
    pt.karaMinLimbs = 256;
    pt.karaUnitLimbs = 128;
    ParallelContext ctx(pt, 4);
    ParallelContext ctx1(pt, 1);
    const std::size_t sizes[] = {1, 2, 7, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 65, 100, 127, 129, 255, 256, 257, 512};
    for (std::size_t n : sizes) {
        Limbs a = randomLimbs(n);
        Limbs b = randomLimbs(n + (n % 3));
        Limbs ref = schoolbookMul(a, b);
        Limbs ks = karatsubaSerial(a, b, p);
        CHECK_MSG(eqLimbs(ks, ref), "size=" + std::to_string(n));
        Limbs kp = karatsubaParallel(a, b, ctx);
        CHECK_MSG(eqLimbs(kp, ref), "par size=" + std::to_string(n));
        Limbs k1 = karatsubaParallel(a, b, ctx1);
        CHECK_MSG(eqLimbs(k1, ref), "t1 size=" + std::to_string(n));
        // asymmetric sizes
        Limbs c = randomLimbs(n);
        Limbs d = randomLimbs(std::max<std::size_t>(1, n / 2 + 1));
        Limbs ref2 = schoolbookMul(c, d);
        CHECK_MSG(eqLimbs(karatsubaParallel(c, d, ctx), ref2), "asym size=" + std::to_string(n));
    }
    // edge inputs
    Limbs big = randomLimbs(257);
    Limbs zeros;
    Limbs ones{1};
    Limbs allOnes(65, ~0ULL);
    CHECK(karatsubaParallel(big, zeros, ctx).empty());
    CHECK(eqLimbs(karatsubaParallel(big, ones, ctx), big));
    CHECK(eqLimbs(karatsubaParallel(allOnes, allOnes, ctx), schoolbookMul(allOnes, allOnes)));
    CHECK(eqLimbs(karatsubaParallel(big, big, ctx), schoolbookMul(big, big)));
    // counters: parallel path used for large, not for small; single-thread fallback serial
    ParallelContext cs(pt, 4);
    Limbs x = randomLimbs(512), y = randomLimbs(512);
    karatsubaParallel(x, y, cs);
    CHECK(cs.counters.parallelKaraCalls.load() == 1);
    CHECK(cs.counters.parallelTasks.load() == 3);
    CHECK(cs.counters.serialKaraCalls.load() == 0);
    Limbs smA = randomLimbs(128), smB = randomLimbs(128);
    karatsubaParallel(smA, smB, cs);
    CHECK(cs.counters.parallelKaraCalls.load() == 1);
    CHECK(cs.counters.serialKaraCalls.load() == 1);
    ParallelContext c1(pt, 1);
    CHECK(eqLimbs(karatsubaParallel(x, y, c1), schoolbookMul(x, y)));
    CHECK(c1.counters.parallelKaraCalls.load() == 0);
    CHECK(c1.counters.serialKaraCalls.load() == 1);
    ParallelContext cdef(p, 4);
    CHECK(eqLimbs(karatsubaParallel(x, y, cdef), schoolbookMul(x, y)));
    CHECK(cdef.counters.parallelKaraCalls.load() == 0);
    CHECK(cdef.counters.serialKaraCalls.load() == 1);
}

static void testNtt() {
    ParallelPolicy p;
    p.hardwareThreads = 4;
    p.maxThreadsCap = 4;
    // Default policy keeps NTT serial below 131072 points; lower threshold here to
    // exercise the parallel butterfly scheduler with 16384-point vectors.
    ParallelPolicy pt = p;
    pt.nttMinLen = 8192;
    pt.nttUnitLen = 4096;
    ParallelContext ctx(pt, 4);
    ParallelContext ctx1(pt, 1);
    // round-trip + serial vs parallel equality across sizes
    for (std::size_t n : {std::size_t(2), std::size_t(4), std::size_t(8), std::size_t(16), std::size_t(64),
                          std::size_t(128), std::size_t(256), std::size_t(1024), std::size_t(2048),
                          std::size_t(8192), std::size_t(16384)}) {
        std::vector<u32> orig = randomVec(n, kDefaultNttMod);
        std::vector<u32> a = orig;
        nttSerial(a, false);
        CHECK_MSG(!eqLimbs(Limbs(a.begin(), a.end()), Limbs(orig.begin(), orig.end())) || n == 1,
                  "ntt forward changed n=" + std::to_string(n));
        nttSerial(a, true);
        bool okInv = true;
        for (std::size_t i = 0; i < n; ++i) if (a[i] != orig[i]) { okInv = false; break; }
        CHECK_MSG(okInv, "serial inverse n=" + std::to_string(n));
        std::vector<u32> sp = orig;
        nttSerial(sp, false);
        std::vector<u32> pp = orig;
        nttParallel(pp, false, ctx);
        bool eq = true;
        for (std::size_t i = 0; i < n; ++i) if (sp[i] != pp[i]) { eq = false; break; }
        CHECK_MSG(eq, "serial==parallel forward n=" + std::to_string(n));
        nttParallel(pp, true, ctx);
        bool okPInv = true;
        for (std::size_t i = 0; i < n; ++i) if (pp[i] != orig[i]) { okPInv = false; break; }
        CHECK_MSG(okPInv, "parallel inverse n=" + std::to_string(n));
    }
    // boundary inputs
    for (std::size_t n : {std::size_t(16), std::size_t(64), std::size_t(512), std::size_t(8192)}) {
        std::vector<std::vector<u32>> cases;
        cases.push_back(std::vector<u32>(n, 0));
        cases.push_back(std::vector<u32>(n, 1));
        std::vector<u32> alt(n), maxv(n);
        for (std::size_t i = 0; i < n; ++i) {
            alt[i] = (i & 1) ? (kDefaultNttMod - 1) : 1;
            maxv[i] = kDefaultNttMod - 1;
        }
        cases.push_back(alt);
        cases.push_back(maxv);
        for (auto &c : cases) {
            std::vector<u32> s = c, q = c;
            nttSerial(s, false);
            nttParallel(q, false, ctx);
            CHECK_MSG(s == q, "boundary n=" + std::to_string(n));
            nttSerial(s, true);
            nttParallel(q, true, ctx);
            CHECK_MSG(s == q && s == c, "boundary roundtrip n=" + std::to_string(n));
        }
    }
    // deterministic repeated runs
    {
        std::vector<u32> base = randomVec(1024, kDefaultNttMod);
        std::vector<u32> r1 = base, r2 = base, r3 = base;
        nttParallel(r1, false, ctx);
        nttParallel(r2, false, ctx);
        nttParallel(r3, false, ctx);
        CHECK(r1 == r2 && r2 == r3);
    }
    // convolution vs naive + serial vs parallel
    {
        struct Pair { std::size_t na, nb; };
        Pair pairs[] = {{1, 1}, {2, 3}, {5, 17}, {16, 16}, {33, 65}, {200, 300}};
        for (const auto &pr : pairs) {
            std::vector<u32> a = randomVec(pr.na, 1000), b = randomVec(pr.nb, 1000);
            std::vector<u32> naive(pr.na + pr.nb - 1, 0);
            for (std::size_t i = 0; i < pr.na; ++i)
                for (std::size_t j = 0; j < pr.nb; ++j)
                    naive[i + j] = (u32)((naive[i + j] + (u64)a[i] * b[j]) % kDefaultNttMod);
            std::vector<u32> cs = convolutionSerial(a, b);
            CHECK_MSG(cs == naive, "conv serial " + std::to_string(pr.na) + "x" + std::to_string(pr.nb));
            std::vector<u32> cp = convolutionParallel(a, b, ctx);
            CHECK_MSG(cp == naive, "conv par " + std::to_string(pr.na) + "x" + std::to_string(pr.nb));
        }
        // larger convolution crosses NTT parallel threshold (padded length 8192)
        std::vector<u32> la = randomVec(3000, 1000), lb = randomVec(3000, 1000);
        CHECK(convolutionParallel(la, lb, ctx) == convolutionSerial(la, lb));
    }
    // counters: n=128 below threshold => serial stages; n=2048 => parallel stages
    {
        ParallelContext small(p, 4);
        std::vector<u32> a = randomVec(128, kDefaultNttMod);
        nttParallel(a, false, small);
        CHECK(small.counters.parallelNttStages.load() == 0);
        CHECK(small.counters.serialNttStages.load() == 7); // log2(128)
        ParallelContext large(pt, 4);
        std::vector<u32> origB = randomVec(16384, kDefaultNttMod);
        std::vector<u32> b = origB;
        nttParallel(b, false, large);
        CHECK(large.counters.parallelNttStages.load() == 14); // log2(16384)
        CHECK(large.counters.serialNttStages.load() == 0);
        CHECK(large.counters.parallelNttTasks.load() > 0);
        CHECK(large.counters.parallelNttButterflies.load() == 14 * (16384 / 2));
        ParallelContext one(pt, 1);
        std::vector<u32> c = origB;
        nttParallel(c, false, one);
        CHECK(one.counters.parallelNttStages.load() == 0 && one.counters.serialNttStages.load() == 14);
        CHECK(c == b);
        ParallelContext defCtx(p, 4);
        std::vector<u32> d = origB;
        nttParallel(d, false, defCtx);
        CHECK(defCtx.counters.parallelNttStages.load() == 0 && defCtx.counters.serialNttStages.load() == 14);
        CHECK(d == b);
    }
}

#ifndef GJ_PAR_NO_IR
static void testIrAdapter() {
    std::string sBig = "0x8" + std::string(4095, '0'); // 16384 bits = 256 limbs
    std::string s512 = "0x8" + std::string(127, '0');
    std::string src = "module @par {\n  func @main() -> bigint {\n  ^entry:\n"
                      "    %a: bigint = bigint.const " + sBig + "\n"
                      "    %b: bigint = bigint.const " + sBig + "\n"
                      "    %big: bigint = bigint.mul %a, %b\n"
                      "    %c: bigint = bigint.const " + s512 + "\n"
                      "    %d: bigint = bigint.const " + s512 + "\n"
                      "    %small: bigint = bigint.mul %c, %d\n"
                      "    %r: bigint = bigint.add %big, %small\n"
                      "    ret %r\n  }\n}\n";
    // no passes: no parallel attr -> serial path only
    {
        gjir::Module m0 = gjir::parseModule(src);
        ParallelPolicy p;
        p.hardwareThreads = 8;
        p.maxThreadsCap = 4;
        CHECK(p.chooseKaraThreads(256, 4) == 1); // 16384-bit marked mul stays serial by default policy
        ParallelContext ctx(p, 4);
        IrParallelReport rep;
        std::string err;
        gjbin::BigInt v = evalModuleParallel(m0, "main", ctx, rep, err);
        std::string host = gjir::evalToDec(m0, "main", err);
        CHECK(err.empty());
        CHECK(v.toDec() == host);
        CHECK(rep.parallelMul == 0 && rep.serialMul == 2 && rep.multiplications == 2);
        CHECK(ctx.counters.parallelKaraCalls.load() == 0);
    }
    // after runPasses: big marked parallel -> parallel Karatsuba; small stays serial
    {
        gjir::Module m = gjir::parseModule(src);
        gjir::PassOptions opt;
        gjir::PassReport prep;
        gjir::runPasses(m, opt, prep);
        CHECK(prep.parallelMarked == 1);
        bool bigAttr = false, smallAttr = false;
        for (const auto &in : m.funcs[0].blocks[0].insts) {
            if (in.result == "%big") bigAttr = gjir::hasAttr(in, "parallel");
            if (in.result == "%small") smallAttr = gjir::hasAttr(in, "parallel");
        }
        CHECK(bigAttr && !smallAttr);
        std::string herr;
        std::string host = gjir::evalToDec(m, "main", herr);
        CHECK(herr.empty());
        ParallelPolicy p;
        p.hardwareThreads = 8;
        p.maxThreadsCap = 4;
        ParallelPolicy pIR = p; // lower threshold to exercise 16384-bit IR lowering path
        pIR.karaMinLimbs = 256;
        pIR.karaUnitLimbs = 128;
        ParallelContext ctx(pIR, 4);
        IrParallelReport rep;
        std::string err;
        gjbin::BigInt v = evalModuleParallel(m, "main", ctx, rep, err);
        CHECK_MSG(err.empty(), err);
        CHECK(v.toDec() == host);
        CHECK(rep.parallelMul == 1 && rep.serialMul == 1 && rep.multiplications == 2);
        CHECK(ctx.counters.parallelKaraCalls.load() == 1);
        CHECK(ctx.counters.parallelTasks.load() == 3);
        // force single thread: parallel attr falls back to serial, result identical
        ParallelContext ctx1(pIR, 1);
        IrParallelReport rep1;
        std::string err1;
        gjbin::BigInt v1 = evalModuleParallel(m, "main", ctx1, rep1, err1);
        CHECK(err1.empty());
        CHECK(v1.toDec() == host);
        CHECK(rep1.parallelMul == 0 && rep1.serialMul == 2);
        CHECK(ctx1.counters.parallelKaraCalls.load() == 0);
        CHECK(ctx1.counters.serialKaraCalls.load() == 1);
        // default policy: 16384-bit constant is below 64 Kbit parallel threshold -> serial fallback
        ParallelContext ctxDef(p, 4);
        IrParallelReport repDef;
        std::string errDef;
        gjbin::BigInt vDef = evalModuleParallel(m, "main", ctxDef, repDef, errDef);
        CHECK(errDef.empty());
        CHECK(vDef.toDec() == host);
        CHECK(repDef.parallelMul == 0 && repDef.serialMul == 2);
        CHECK(ctxDef.counters.parallelKaraCalls.load() == 0);
        CHECK(ctxDef.counters.serialKaraCalls.load() == 1);
        // limb <-> decimal roundtrip (direct helper checks)
        Limbs l = limbsFromDec("12345678901234567890123456789012345678901234567890");
        CHECK(decFromLimbs(l) == "12345678901234567890123456789012345678901234567890");
        CHECK(decFromLimbs(Limbs{}) == "0");
        CHECK(limbsFromDec("0").empty());
    }
}
#endif

int main() {
    testScheduler();
    testPolicy();
    testKaratsuba();
    testNtt();
#ifndef GJ_PAR_NO_IR
    testIrAdapter();
#endif
    std::cout << "GJ_PAR_V05 " << (gFails == 0 ? "OK" : "FAIL")
              << " fails=" << gFails << " checks=" << gChecks;
#ifndef GJ_PAR_NO_IR
    std::cout << " ir=tested";
#else
    std::cout << " ir=skipped";
#endif
    std::cout << " hw_threads=" << ParallelPolicy::runtimeHardware() << "\n";
    return gFails == 0 ? 0 : 1;
}