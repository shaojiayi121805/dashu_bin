// GJ-GEN v0.1 test: parameterized NTT formula -> IR -> passes -> ISA/VM -> GJB.
#include "gj_gen.h"
#include "../v10/gj_gjb.h"
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static int gFails = 0;
static long long gChecks = 0;

static void check(bool cond, const std::string &what) {
    gChecks++;
    if (!cond) {
        gFails++;
        if (gFails <= 30) std::cerr << "FAIL: " << what << "\n";
    }
}

static void checkEq(const std::string &got, const std::string &want, const std::string &what) {
    gChecks++;
    if (got != want) {
        gFails++;
        if (gFails <= 30) std::cerr << "FAIL: " << what << " got=" << got << " want=" << want << "\n";
    }
}

struct Case {
    int n;
    uint64_t mod;
    uint64_t omega;
    std::vector<uint64_t> input;
};

static void runCase(const Case &c) {
    std::string tag = "n" + std::to_string(c.n) + "_m" + std::to_string(c.mod) + "_w" +
                      std::to_string(c.omega) + "_in" + std::to_string(c.input[0]);
    gjgen::NttParams p{c.n, c.mod, c.omega};
    for (int k = 0; k < c.n; k++) {
        gjgen::Error err;
        gjgen::NttResult gen = gjgen::generateNtt(p, c.input, k, err);
        check(err.ok(), tag + " generate k=" + std::to_string(k) + ": " + err.message);
        if (!err.ok()) return;
        std::string want = std::to_string(gen.selected);
        check(gen.expected.size() == (size_t)c.n, tag + " expected vector size");
        check(gen.butterflies == (c.n / 2) * (c.n == 2 ? 1 : (c.n == 4 ? 2 : (c.n == 8 ? 3 : 4))),
              tag + " butterfly count");
        check(gen.irInstrCount > 0, tag + " ir instruction count");
        auto verrs = gjir::verifyModuleDetailed(gen.module);
        check(verrs.empty(), tag + " generated verify: " + (verrs.empty() ? "" : verrs[0]));

        // Print -> parse roundtrip, then host evaluator before passes.
        gjir::Module parsed;
        bool parsedOk = true;
        try {
            parsed = gjir::parseModule(gen.ir);
        } catch (const std::exception &e) {
            parsedOk = false;
            check(false, tag + " parse printed IR: " + e.what());
        }
        if (!parsedOk) return;
        auto verrs2 = gjir::verifyModuleDetailed(parsed);
        check(verrs2.empty(), tag + " parsed verify: " + (verrs2.empty() ? "" : verrs2[0]));
        std::string e0;
        gjir::Value v0 = gjir::evalModule(parsed, "main", e0);
        check(e0.empty(), tag + " eval pre-pass error: " + e0);
        checkEq(v0.str(), want, tag + " eval pre-pass k=" + std::to_string(k));

        // Passes -> verify -> evaluator.
        gjir::Module m = parsed;
        gjir::PassOptions po;
        gjir::PassReport pr;
        gjir::runPasses(m, po, pr);
        auto verrs3 = gjir::verifyModuleDetailed(m);
        check(verrs3.empty(), tag + " post-pass verify: " + (verrs3.empty() ? "" : verrs3[0]));
        std::string e1;
        gjir::Value v1 = gjir::evalModule(m, "main", e1);
        check(e1.empty(), tag + " eval post-pass error: " + e1);
        checkEq(v1.str(), want, tag + " eval post-pass k=" + std::to_string(k));

        // Lowering -> GJ-ISA verify -> VM.
        gjir::LowerResult lr = gjir::lowerModule(m, "main");
        check(lr.ok, tag + " lower: " + lr.error);
        if (!lr.ok) return;
        std::string isaErr = gjisa::verifyModule(lr.mod);
        check(isaErr.empty(), tag + " emitted isa verify: " + isaErr);
        gjisa::VM vm;
        std::string vmErr;
        bool loaded = vm.loadVerified(lr.mod, vmErr);
        check(loaded, tag + " vm load: " + vmErr);
        if (loaded) {
            try {
                vm.run();
                checkEq(vm.b[0].toDec(), want, tag + " vm result k=" + std::to_string(k));
            } catch (const std::exception &e) {
                check(false, tag + " vm run exception: " + std::string(e.what()));
            }
        }

        // GJB1 encode -> decode -> execute through the v1.0 ABI entry.
        std::vector<unsigned char> bytes;
        std::string debug = "gj-gen-test; template=ntt; n=" + std::to_string(c.n) +
                            "; mod=" + std::to_string(c.mod) + "; ret_index=" + std::to_string(k);
        gjgjb::Status es = gjgjb::gjbEncode(lr.mod, debug, bytes);
        check(es.ok(), tag + " gjb encode: " + es.message);
        if (es.ok()) {
            gjgjb::GjbImage img;
            gjgjb::Status ds = gjgjb::gjbDecode(bytes, img);
            check(ds.ok(), tag + " gjb decode: " + ds.message);
            if (ds.ok()) {
                std::string dec, exErr;
                gjgjb::Status rs = gjgjb::execImage(img, dec, exErr);
                check(rs.ok(), tag + " gjb exec: " + exErr);
                checkEq(dec, want, tag + " gjb exec result k=" + std::to_string(k));
            }
        }
    }
}

int main() {
    // Validation / negative cases.
    {
        gjgen::Error err;
        gjgen::NttParams p;
        p.n = 3; p.mod = 17; p.omega = 16;
        (void)gjgen::generateNtt(p, {1, 2, 3}, 0, err);
        check(err.code == gjgen::ErrorCode::BadN, "negative n=3 code");
        p.n = 128; p.mod = 17; p.omega = 2;
        (void)gjgen::generateNtt(p, std::vector<uint64_t>(128, 1), 0, err);
        check(err.code == gjgen::ErrorCode::BadN, "negative n=128 code");

        p.n = 2; p.mod = 2; p.omega = 1;
        (void)gjgen::generateNtt(p, {1, 0}, 0, err);
        check(err.code == gjgen::ErrorCode::BadMod, "negative mod=2 code");
        p.mod = 2000000001ULL;
        (void)gjgen::generateNtt(p, {1, 0}, 0, err);
        check(err.code == gjgen::ErrorCode::BadMod, "negative mod too large code");

        p.n = 4; p.mod = 17; p.omega = 1;
        (void)gjgen::generateNtt(p, {1, 2, 3, 4}, 0, err);
        check(err.code == gjgen::ErrorCode::BadRoot, "negative omega=1 code");
        p.omega = 0;
        (void)gjgen::generateNtt(p, {1, 2, 3, 4}, 0, err);
        check(err.code == gjgen::ErrorCode::BadRoot, "negative omega=0 code");
        p.omega = 17;
        (void)gjgen::generateNtt(p, {1, 2, 3, 4}, 0, err);
        check(err.code == gjgen::ErrorCode::BadRoot, "negative omega=mod code");
        p.omega = 2; // order 8 mod 17, not order 4
        (void)gjgen::generateNtt(p, {1, 2, 3, 4}, 0, err);
        check(err.code == gjgen::ErrorCode::BadRoot, "negative wrong root order code");

        p.n = 4; p.mod = 17; p.omega = 4;
        (void)gjgen::generateNtt(p, {1, 2, 3}, 0, err);
        check(err.code == gjgen::ErrorCode::BadInput, "negative input length code");
        (void)gjgen::generateNtt(p, {1, 2, 3, 17}, 0, err);
        check(err.code == gjgen::ErrorCode::BadInput, "negative input range code");
        (void)gjgen::generateNtt(p, {1, 2, 3, 4}, 4, err);
        check(err.code == gjgen::ErrorCode::BadRetIndex, "negative retIndex code");
        (void)gjgen::generateNtt(p, {1, 2, 3, 4}, -1, err);
        check(err.code == gjgen::ErrorCode::BadRetIndex, "negative retIndex -1 code");
    }

    // Known hand-checkable n=2 case over F_17: {3,5} -> {8,15}.
    {
        gjgen::NttParams p{2, 17, 16};
        gjgen::Error err;
        gjgen::NttResult r = gjgen::generateNtt(p, {3, 5}, 0, err);
        check(err.ok(), "known n=2 generate");
        std::vector<uint64_t> want = {8, 15};
        check(r.expected == want, "known n=2 vector {8,15}");
        check(r.selected == 8, "known n=2 selected 8");
    }

    // Determinism.
    {
        gjgen::NttParams p{8, 998244353ULL, 372528824ULL};
        std::vector<uint64_t> in = {1, 2, 3, 4, 5, 6, 7, 8};
        gjgen::Error e1, e2;
        gjgen::NttResult a = gjgen::generateNtt(p, in, 0, e1);
        gjgen::NttResult b = gjgen::generateNtt(p, in, 0, e2);
        check(e1.ok() && e2.ok(), "determinism generate ok");
        check(a.ir == b.ir, "determinism IR equal");
        check(a.irInstrCount == b.irInstrCount, "determinism instr count equal");
    }

    // Formula cases (every output coefficient is exercised through the whole pipeline).
    runCase({2, 17, 16, {3, 5}});
    runCase({4, 17, 4, {1, 2, 3, 4}});
    runCase({8, 17, 2, {0, 1, 2, 3, 4, 5, 6, 7}});
    runCase({8, 257, 4, {1, 2, 3, 4, 5, 6, 7, 8}});
    runCase({8, 998244353ULL, 372528824ULL, {1, 2, 3, 4, 5, 6, 7, 8}});
    runCase({8, 998244353ULL, 372528824ULL, {123456, 0, 998244352ULL, 1, 42, 999, 5, 7}});
    runCase({16, 17, 3, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}});
    runCase({16, 257, 249, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}});
    runCase({16, 998244353ULL, 929031873ULL,
             {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}});

    std::cout << "GJ_GEN_TEST " << (gFails == 0 ? "OK" : "FAIL")
              << " checks=" << gChecks << " fails=" << gFails << "\n";
    return gFails == 0 ? 0 : 1;
}