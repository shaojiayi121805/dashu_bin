// GJ-DSL v1.0 + GJB v1.0 correctness tests (DSL-01..03, ABI-01..02).
#include "gj_dsl.h"
#include "gj_gjb.h"
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using gjgjb::u32;

static int gChecks = 0;
static int gFails = 0;

#define CHECK(cond, msg) do { \
    gChecks++; \
    if (!(cond)) { \
        gFails++; \
        std::cout << "FAIL check " << gChecks << ": " << msg << "\n"; \
    } \
} while (0)

static std::string readText(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::string();
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static gjgjb::Status decodeGjb(const std::vector<unsigned char> &b, gjgjb::GjbImage &img) {
    return gjgjb::gjbDecode(b, img);
}

static void resignGjb(std::vector<unsigned char> &b) {
    gjgjb::putU32(b, 28, gjgjb::crc32WithZeroField(b, 28));
}
static void resignLegacy(std::vector<unsigned char> &b) {
    gjgjb::putU32(b, 24, gjgjb::crc32WithZeroField(b, 24));
}

int main() {
    // ------------------------------------------------------------------
    // 1. DSL happy path: five examples -> IR -> passes -> v0.2 ISA -> GJB
    // ------------------------------------------------------------------
    const std::map<std::string, std::string> expected = {
        {"mul_add", "1097393689176954732318930041160754458164008230452999588477363"},
        {"sub_chain", "123456787"},
        {"powmod_builtin", "688423210"},
        {"function_calls", "152415787532388367501905199875019051902"},
        {"rsa_like", "78167350794855861796154949602490019989672064825500128180802666878635096222757"},
    };
    std::vector<unsigned char> sampleGjb;
    gjisa::Module sampleMod;
    int exampleOk = 0;
    for (const auto &kv : expected) {
        const std::string &name = kv.first;
        std::string src = readText("examples/" + name + ".gj");
        CHECK(!src.empty(), "example file exists: " + name);
        if (src.empty()) continue;
        gjdsl::FrontendResult fr;
        bool compiled = false;
        try {
            fr = gjdsl::compileToIR(src);
            compiled = true;
        } catch (const gjdsl::DslError &e) {
            CHECK(false, name + " compile exception: " + e.str());
        }
        CHECK(compiled, name + " compiled to IR");
        if (!compiled) continue;
        CHECK(gjir::verifyModule(fr.module).empty(), name + " IR verified");

        // IR print/parse roundtrip
        try {
            gjir::Module rt = gjir::parseModule(gjir::printModule(fr.module));
            CHECK(gjir::verifyModule(rt).empty(), name + " IR roundtrip verified");
        } catch (const std::exception &e) {
            CHECK(false, name + " IR roundtrip exception: " + e.what());
        }

        std::string eerr;
        std::string host = gjir::evalToDec(fr.module, "main", eerr);
        CHECK(eerr.empty() && host == kv.second, name + " host eval golden: " + host + " / " + eerr);

        gjir::PassOptions opt;
        gjir::PassReport rep;
        gjir::runPasses(fr.module, opt, rep);
        gjir::LowerResult lr = gjir::lowerModule(fr.module, "main");
        CHECK(lr.ok, name + " lowered to GJ-ISA: " + lr.error);
        if (lr.ok) {
            std::string repText;
            for (const auto &l : rep.lines) repText += l + "\n";
            for (const auto &n : lr.notes) repText += "[lower] " + n + "\n";
            if (name == "mul_add") {
                CHECK(rep.carryChains >= 1, "mul_add carry fusion hit: " + std::to_string(rep.carryChains));
                CHECK(repText.find("bigint.add_chain") != std::string::npos, "mul_add add_chain visible");
                CHECK(lr.asmText.find("badd3") != std::string::npos, "mul_add lowered via badd3");
            }
            if (name == "powmod_builtin") {
                CHECK(rep.montRecognized >= 1, "powmod recognized by mont pass");
                CHECK(repText.find("combo lowering=bpowmod") != std::string::npos, "powmod mont combo note");
            }
            if (name == "function_calls") {
                CHECK(fr.functionCount == 3, "function_calls source function count");
                CHECK(fr.inlinedCalls >= 2, "function_calls inlined calls");
                CHECK(fr.maxCallDepth >= 1, "function_calls call depth");
            }
            std::vector<unsigned char> bytes;
            std::string dbg = "module=@" + name + "; source=" + name + ".gj; compiler=test; dsl=1.0; gjb=1.0";
            gjgjb::Status es = gjgjb::gjbEncode(lr.mod, dbg, bytes);
            CHECK(es.ok(), name + " GJB encode: " + es.message);
            if (es.ok()) {
                gjgjb::GjbImage img;
                gjgjb::Status ds = gjgjb::loadAny(bytes, img);
                CHECK(ds.ok() && !img.legacyV02, name + " GJB load: " + ds.message);
                if (ds.ok()) {
                    std::string dec, rerr;
                    gjgjb::Status rs = gjgjb::execImage(img, dec, rerr);
                    CHECK(rs.ok() && dec == kv.second, name + " GJB VM result: " + dec + " / " + rerr);
                    CHECK(img.debug == dbg, name + " debug section preserved");
                }
                if (name == "mul_add") { sampleGjb = bytes; sampleMod = lr.mod; }
            }
            exampleOk++;
        }
    }
    CHECK(exampleOk == 5, "five examples complete end-to-end");

    // --no-passes path still verifies/lowers/executes identically.
    {
        std::string src = readText("examples/mul_add.gj");
        gjdsl::FrontendResult fr = gjdsl::compileToIR(src);
        CHECK(gjir::verifyModule(fr.module).empty(), "no-passes IR verified");
        gjir::LowerResult lr = gjir::lowerModule(fr.module, "main");
        CHECK(lr.ok, "no-passes lowering ok");
        gjisa::VM vm;
        std::string lerr;
        CHECK(vm.loadVerified(lr.mod, lerr), "no-passes VM load: " + lerr);
        vm.run();
        CHECK(vm.b[0].toDec() == expected.at("mul_add"), "no-passes VM result");
    }

    // Builtins explicit + nested parens + comments.
    {
        std::string src =
            "module builtins; // line comment\n"
            "/* not supported block comment is intentionally absent */\n";
        src = "module builtins;\n"
              "fn main() -> bigint {\n"
              "  let a: bigint = 7;\n"
              "  let b: bigint = 5;\n"
              "  let c: bigint = add(a, b) * sub(a, b);\n"
              "  return mul(c, powmod(2, 10, 997));\n"
              "}\n";
        gjdsl::FrontendResult fr = gjdsl::compileToIR(src);
        std::string e;
        std::string dec = gjir::evalToDec(fr.module, "main", e);
        // (12 * 2) * (1024 % 997 = 27) = 648
        CHECK(e.empty() && dec == "648", "builtins explicit result: " + dec);
        CHECK(fr.irInstructionCount > 0, "builtins IR instructions");
    }

    // ------------------------------------------------------------------
    // 2. DSL negative tests: every class reports stage + line/col
    // ------------------------------------------------------------------
    auto expectDsl = [&](const std::string &name, const std::string &src,
                         gjdsl::Stage stage, int line, int col, const std::string &substr) {
        try {
            (void)gjdsl::compileToIR(src);
            CHECK(false, name + ": expected error but compiled");
        } catch (const gjdsl::DslError &e) {
            CHECK(e.stage == stage, name + ": stage");
            CHECK(line <= 0 || e.line == line, name + ": line=" + std::to_string(e.line));
            CHECK(col <= 0 || e.col == col, name + ": col=" + std::to_string(e.col));
            CHECK(e.message.find(substr) != std::string::npos,
                  name + ": message='" + e.message + "' missing '" + substr + "'");
        } catch (const std::exception &e) {
            CHECK(false, name + ": non-DslError exception: " + e.what());
        }
    };

    expectDsl("parse missing semicolon",
              "module t;\nfn main() -> bigint {\n  return 1\n}\n",
              gjdsl::Stage::Parse, 4, 1, "expected ';'");
    expectDsl("parse unknown char",
              "module t;\nfn main() -> bigint {\n  return 1 $ 2;\n}\n",
              gjdsl::Stage::Parse, 3, 12, "unexpected character '$'");
    expectDsl("parse division unsupported",
              "module t;\nfn main() -> bigint {\n  return 4 / 2;\n}\n",
              gjdsl::Stage::Parse, 3, 12, "division is not part");
    expectDsl("parse control if",
              "module t;\nfn main() -> bigint {\n  if (1) { return 1; }\n  return 0;\n}\n",
              gjdsl::Stage::Parse, 3, 3, "control flow 'if' is not supported");
    expectDsl("parse control while",
              "module t;\nfn main() -> bigint {\n  while (1) { return 1; }\n  return 0;\n}\n",
              gjdsl::Stage::Parse, 3, 3, "control flow 'while' is not supported");
    expectDsl("parse missing brace",
              "module t;\nfn main() -> bigint {\n  return 1;\n",
              gjdsl::Stage::Parse, 4, 1, "missing '}'");
    expectDsl("type unsupported type i64",
              "module t;\nfn main() -> i64 { return 1; }\n",
              gjdsl::Stage::Type, 2, 14, "supports only bigint");
    expectDsl("type undefined variable",
              "module t;\nfn main() -> bigint {\n  return x;\n}\n",
              gjdsl::Stage::Type, 3, 10, "undefined variable 'x'");
    expectDsl("type undefined function",
              "module t;\nfn main() -> bigint {\n  return nope(1);\n}\n",
              gjdsl::Stage::Type, 3, 10, "undefined function 'nope'");
    expectDsl("type builtin arity",
              "module t;\nfn main() -> bigint {\n  return powmod(2, 3);\n}\n",
              gjdsl::Stage::Type, 3, 10, "expects 3 arguments, got 2");
    expectDsl("type user arity",
              "module t;\nfn f(x: bigint) -> bigint { return x; }\n"
              "fn main() -> bigint {\n  return f();\n}\n",
              gjdsl::Stage::Type, 4, 10, "expects 1 arguments, got 0");
    expectDsl("type duplicate variable",
              "module t;\nfn main() -> bigint {\n  let x: bigint = 1;\n  let x: bigint = 2;\n  return x;\n}\n",
              gjdsl::Stage::Type, 4, 7, "duplicate variable 'x'");
    expectDsl("type duplicate parameter",
              "module t;\nfn f(x: bigint, x: bigint) -> bigint { return x; }\n"
              "fn main() -> bigint { return f(1, 2); }\n",
              gjdsl::Stage::Type, 2, 17, "duplicate parameter 'x'");
    expectDsl("type duplicate function",
              "module t;\nfn main() -> bigint { return 1; }\nfn main() -> bigint { return 2; }\n",
              gjdsl::Stage::Type, 3, 1, "duplicate function 'main'");
    expectDsl("type builtin name conflict",
              "module t;\nfn powmod(a: bigint, b: bigint, c: bigint) -> bigint { return a; }\n"
              "fn main() -> bigint { return 1; }\n",
              gjdsl::Stage::Type, 2, 1, "conflicts with builtin");
    expectDsl("type self recursion",
              "module t;\nfn f() -> bigint { return f(); }\nfn main() -> bigint { return f(); }\n",
              gjdsl::Stage::Type, 0, 0, "recursive call cycle");
    expectDsl("type mutual recursion",
              "module t;\nfn a() -> bigint { return b(); }\nfn b() -> bigint { return a(); }\n"
              "fn main() -> bigint { return a(); }\n",
              gjdsl::Stage::Type, 0, 0, "recursive call cycle");
    expectDsl("type missing return",
              "module t;\nfn main() -> bigint {\n  let x: bigint = 1;\n}\n",
              gjdsl::Stage::Type, 2, 1, "must end with return");
    expectDsl("type statement after return",
              "module t;\nfn main() -> bigint {\n  return 1;\n  return 2;\n}\n",
              gjdsl::Stage::Type, 4, 3, "statement after return");
    expectDsl("type missing main",
              "module t;\nfn helper() -> bigint { return 1; }\n",
              gjdsl::Stage::Type, 0, 0, "missing entry function 'main'");
    expectDsl("type main has params",
              "module t;\nfn main(x: bigint) -> bigint { return x; }\n",
              gjdsl::Stage::Type, 2, 1, "must take 0 parameters");

    // Expansion limit: f_k calls f_{k-1} twice, instructions ~ 2^k - 1.
    {
        std::string src = "module big;\nfn f0(x: bigint) -> bigint { return x; }\n";
        for (int i = 1; i <= 15; i++) {
            std::string prev = "f" + std::to_string(i - 1);
            src += "fn f" + std::to_string(i) + "(x: bigint) -> bigint { return " +
                   prev + "(x) + " + prev + "(x); }\n";
        }
        src += "fn main() -> bigint { return f15(1); }\n";
        expectDsl("lower expansion limit", src, gjdsl::Stage::Lower, 0, 0, "inlining expansion limit");
    }

    // ------------------------------------------------------------------
    // 3. GJB1 format: roundtrip, deterministic, header, corruption rejection
    // ------------------------------------------------------------------
    CHECK(!sampleGjb.empty(), "sample GJB exists");
    if (!sampleGjb.empty()) {
        CHECK(sampleGjb.size() >= 112, "GJB minimum size");
        CHECK(std::string(sampleGjb.begin(), sampleGjb.begin() + 4) == "GJB1", "GJB magic");
        CHECK(gjgjb::getU16(sampleGjb, 4) == 1 && gjgjb::getU16(sampleGjb, 6) == 0, "GJB version 1.0");
        CHECK(gjgjb::getU16(sampleGjb, 8) == 2, "GJB isaVersion 2");
        CHECK(sampleGjb[10] == 1 && sampleGjb[11] == 48, "GJB endian/headerSize");
        CHECK(gjgjb::getU32(sampleGjb, 16) == 4, "GJB sectionCount 4");
        CHECK(gjgjb::getU32(sampleGjb, 20) == sampleGjb.size(), "GJB totalSize self-consistent");
        CHECK(gjgjb::getU32(sampleGjb, 28) == gjgjb::crc32WithZeroField(sampleGjb, 28), "GJB checksum field");
        u32 pcur = 0;
        bool canon = true;
        for (int i = 0; i < 4; i++) {
            size_t e = 48 + i * 16;
            canon = canon && gjgjb::getU32(sampleGjb, e) == (u32)(i + 1);
            canon = canon && gjgjb::getU32(sampleGjb, e + 4) == 0;
            canon = canon && gjgjb::getU32(sampleGjb, e + 8) == pcur;
            pcur += gjgjb::getU32(sampleGjb, e + 12);
        }
        CHECK(canon && pcur == gjgjb::getU32(sampleGjb, 24), "GJB canonical section table");

        gjgjb::GjbImage img;
        gjgjb::Status st = decodeGjb(sampleGjb, img);
        CHECK(st.ok(), "GJB decode ok: " + st.message);
        CHECK(img.formatMajor == 1 && img.formatMinor == 0 && img.isaVersion == 2, "GJB decoded fields");
        CHECK(img.minReaderMajor == 1 && img.minReaderMinor == 0 && !img.legacyV02, "GJB reader fields");
        CHECK(img.mod.code.size() == sampleMod.code.size() &&
              img.mod.consts == sampleMod.consts && img.mod.strs == sampleMod.strs, "GJB decoded module matches");

        // deterministic encode
        std::vector<unsigned char> again;
        std::string dbg = img.debug;
        gjgjb::Status st2 = gjgjb::gjbEncode(sampleMod, dbg, again);
        CHECK(st2.ok() && again == sampleGjb, "GJB deterministic re-encode");

        auto expectGjb = [&](const std::string &name, const std::vector<unsigned char> &bytes,
                             int wantCode, const std::string &substr) {
            gjgjb::GjbImage im;
            gjgjb::Status s = decodeGjb(bytes, im);
            CHECK(s.code == wantCode, name + ": code=" + std::to_string(s.code) + " msg=" + s.message);
            CHECK(s.message.find(substr) != std::string::npos,
                  name + ": message='" + s.message + "' missing '" + substr + "'");
        };

        expectGjb("empty", {}, gjgjb::TRUNCATED, "shorter than magic");
        {
            auto v = sampleGjb; v[0] = 'X';
            expectGjb("bad magic", v, gjgjb::BAD_MAGIC, "bad GJB magic");
        }
        {
            auto v = sampleGjb; v.resize(20);
            expectGjb("short header", v, gjgjb::TRUNCATED, "truncated GJB header");
        }
        {
            auto v = sampleGjb; v.resize(v.size() - 1);
            expectGjb("truncated payload", v, gjgjb::TRUNCATED, "shorter than declared totalSize");
        }
        {
            auto v = sampleGjb; v.push_back(0);
            expectGjb("trailing byte", v, gjgjb::BAD_SIZE, "trailing bytes");
        }
        {
            auto v = sampleGjb; v[112 + 8] ^= 0x01;
            expectGjb("payload flip", v, gjgjb::BAD_CHECKSUM, "checksum mismatch");
        }
        {
            auto v = sampleGjb; v[28] ^= 0x01;
            expectGjb("checksum flip", v, gjgjb::BAD_CHECKSUM, "checksum mismatch");
        }
        {
            auto v = sampleGjb; v[10] = 2; resignGjb(v);
            expectGjb("bad endian", v, gjgjb::BAD_ENDIAN, "endian");
        }
        {
            auto v = sampleGjb; v[11] = 47; resignGjb(v);
            expectGjb("bad headerSize", v, gjgjb::BAD_HEADER, "headerSize");
        }
        {
            auto v = sampleGjb; gjgjb::putU32(v, 12, 1); resignGjb(v);
            expectGjb("bad header flags", v, gjgjb::BAD_FLAGS, "header flags");
        }
        {
            auto v = sampleGjb; gjgjb::putU32(v, 36, 1); resignGjb(v);
            expectGjb("reserved nonzero", v, gjgjb::BAD_HEADER, "reserved header");
        }
        {
            auto v = sampleGjb; gjgjb::putU16(v, 4, 2); resignGjb(v);
            expectGjb("format major newer", v, gjgjb::UNSUPPORTED_VERSION, "format version");
        }
        {
            auto v = sampleGjb; gjgjb::putU16(v, 6, 1); resignGjb(v);
            expectGjb("format minor newer", v, gjgjb::UNSUPPORTED_VERSION, "format version");
        }
        {
            auto v = sampleGjb; gjgjb::putU16(v, 8, 3); resignGjb(v);
            expectGjb("isa version newer", v, gjgjb::UNSUPPORTED_VERSION, "ISA version");
        }
        {
            auto v = sampleGjb; gjgjb::putU16(v, 32, 2); resignGjb(v);
            expectGjb("minReader major newer", v, gjgjb::UNSUPPORTED_VERSION, "requires reader");
        }
        {
            auto v = sampleGjb; gjgjb::putU16(v, 34, 1); resignGjb(v);
            expectGjb("minReader minor newer", v, gjgjb::UNSUPPORTED_VERSION, "requires reader");
        }
        {
            auto v = sampleGjb; gjgjb::putU32(v, 16, 3); resignGjb(v);
            expectGjb("missing section count", v, gjgjb::MISSING_SECTION, "missing required sections");
        }
        {
            auto v = sampleGjb; gjgjb::putU32(v, 16, 5); resignGjb(v);
            expectGjb("too many sections", v, gjgjb::BAD_SECTION_TABLE, "sectionCount must be 4");
        }
        {
            auto v = sampleGjb; gjgjb::putU32(v, 48, 9); resignGjb(v);
            expectGjb("unknown section", v, gjgjb::UNKNOWN_SECTION, "unknown section id 9");
        }
        {
            auto v = sampleGjb; gjgjb::putU32(v, 64, 1); resignGjb(v);
            expectGjb("duplicate section", v, gjgjb::DUPLICATE_SECTION, "duplicate section");
        }
        {
            auto v = sampleGjb; gjgjb::putU32(v, 52, 1); resignGjb(v);
            expectGjb("section flags", v, gjgjb::BAD_FLAGS, "section flags");
        }
        {
            auto v = sampleGjb; gjgjb::putU32(v, 72, gjgjb::getU32(v, 72) + 4); resignGjb(v);
            expectGjb("non-contiguous sections", v, gjgjb::BAD_SECTION_TABLE, "contiguous");
        }
        {
            auto v = sampleGjb; v[112] = 0xFF; resignGjb(v);
            expectGjb("invalid opcode", v, gjgjb::VERIFY_FAILED, "illegal opcode");
        }
        {
            auto v = sampleGjb;
            u32 off2 = gjgjb::getU32(v, 48 + 2 * 16 + 8), len2 = gjgjb::getU32(v, 48 + 2 * 16 + 12);
            CHECK(len2 > 0, "string section non-empty");
            v[112 + off2 + 4] = 'x'; resignGjb(v);
            expectGjb("invalid bigint string", v, gjgjb::BAD_STRING, "invalid bigint string");
        }
        {
            auto v = sampleGjb;
            u32 off3 = gjgjb::getU32(v, 48 + 3 * 16 + 8), len3 = gjgjb::getU32(v, 48 + 3 * 16 + 12);
            CHECK(len3 > 0, "debug section non-empty");
            v[112 + off3] = 0x01; resignGjb(v);
            expectGjb("invalid debug byte", v, gjgjb::BAD_DEBUG, "disallowed control");
        }
    }

    // ------------------------------------------------------------------
    // 4. Legacy v0.2 (GJ02) compatibility + old loader rejects newer
    // ------------------------------------------------------------------
    {
        gjir::PassOptions opt; gjir::PassReport rep;
        std::string src = readText("examples/mul_add.gj");
        gjdsl::FrontendResult fr = gjdsl::compileToIR(src);
        gjir::runPasses(fr.module, opt, rep);
        gjir::LowerResult lr = gjir::lowerModule(fr.module, "main");
        CHECK(lr.ok, "legacy test module lowered");

        gjisa::VM vm;
        std::string lerr;
        CHECK(vm.loadVerified(lr.mod, lerr), "direct VM load: " + lerr);
        vm.run();
        std::string direct = vm.b[0].toDec();
        CHECK(direct == expected.at("mul_add"), "direct v0.2 bytecode result");

        std::vector<unsigned char> legacy;
        gjgjb::Status ls = gjgjb::legacyV02Encode(lr.mod, legacy);
        CHECK(ls.ok(), "legacy GJ02 encode: " + ls.message);
        if (ls.ok()) {
            CHECK(legacy.size() > 32 && std::string(legacy.begin(), legacy.begin() + 4) == "GJ02", "GJ02 magic");
            std::vector<unsigned char> legacy2;
            CHECK(gjgjb::legacyV02Encode(lr.mod, legacy2).ok() && legacy2 == legacy, "GJ02 deterministic");

            gjisa::Module oldMod;
            gjgjb::Status os = gjgjb::legacyV02Decode(legacy, oldMod);
            CHECK(os.ok(), "v0.2 loader accepts GJ02 v2: " + os.message);
            if (os.ok()) {
                std::string verr = gjisa::verifyModule(oldMod);
                CHECK(verr.empty(), "v0.2 loaded module verifies");
                gjisa::VM ovm;
                std::string olerr;
                CHECK(ovm.loadVerified(oldMod, olerr), "v0.2 loaded VM load");
                ovm.run();
                CHECK(ovm.b[0].toDec() == expected.at("mul_add"), "v0.2 loader runs to golden result");
            }

            gjgjb::GjbImage any;
            gjgjb::Status as = gjgjb::loadAny(legacy, any);
            CHECK(as.ok() && any.legacyV02, "v1.0 loader accepts legacy GJ02: " + as.message);
            if (as.ok()) {
                CHECK(any.formatMajor == 0 && any.formatMinor == 2 && any.isaVersion == 2, "legacy image fields");
                std::string dec, rerr;
                gjgjb::Status ex = gjgjb::execImage(any, dec, rerr);
                CHECK(ex.ok() && dec == expected.at("mul_add"), "v1.0 runs v0.2 bytecode: " + dec + " / " + rerr);
            }

            // old v0.2 loader rejects the new GJB1 container with code 21
            gjisa::Module dummy;
            gjgjb::Status rej = gjgjb::legacyV02Decode(sampleGjb, dummy);
            CHECK(rej.code == gjgjb::LEGACY_REJECTS_NEWER, "old loader rejects GJB1 code=" + std::to_string(rej.code));
            CHECK(rej.message.find("newer") != std::string::npos, "old loader rejection message");
            // old v0.2 loader rejects a hypothetical GJ02 version 3 with code 21
            auto v3 = legacy; gjgjb::putU16(v3, 4, 3); resignLegacy(v3);
            gjgjb::Status rej3 = gjgjb::legacyV02Decode(v3, dummy);
            CHECK(rej3.code == gjgjb::LEGACY_REJECTS_NEWER, "old loader rejects GJ02 v3 code=" + std::to_string(rej3.code));

            // v1.0 GJB decoder rejects legacy magic (loadAny is the compatibility entry)
            gjgjb::GjbImage dummyImg;
            CHECK(decodeGjb(legacy, dummyImg).code == gjgjb::BAD_MAGIC, "GJB1 decoder rejects GJ02 magic");

            // legacy corruption cases
            {
                auto v = legacy; v[32 + 8] ^= 0x01;
                gjisa::Module m;
                CHECK(gjgjb::legacyV02Decode(v, m).code == gjgjb::BAD_CHECKSUM, "legacy checksum mismatch");
            }
            {
                auto v = legacy; v.push_back(0);
                gjisa::Module m;
                CHECK(gjgjb::legacyV02Decode(v, m).code == gjgjb::BAD_SIZE, "legacy trailing byte");
            }
            {
                auto v = legacy; v.resize(12);
                gjisa::Module m;
                CHECK(gjgjb::legacyV02Decode(v, m).code == gjgjb::TRUNCATED, "legacy truncated");
            }
            {
                auto v = legacy; v[0] = 'X';
                gjisa::Module m;
                CHECK(gjgjb::legacyV02Decode(v, m).code == gjgjb::BAD_MAGIC, "legacy bad magic");
            }
            {
                auto v = legacy; v[32] = 0xFF; resignLegacy(v);
                gjisa::Module m;
                CHECK(gjgjb::legacyV02Decode(v, m).code == gjgjb::VERIFY_FAILED, "legacy invalid opcode rejected");
            }
        }
    }

    // Unknown container magic through v1.0 loadAny.
    {
        std::vector<unsigned char> junk = {'A', 'B', 'C', 'D'};
        gjgjb::GjbImage img;
        CHECK(gjgjb::loadAny(junk, img).code == gjgjb::BAD_MAGIC, "loadAny unknown magic");
        std::vector<unsigned char> shortb = {'G', 'J'};
        CHECK(gjgjb::loadAny(shortb, img).code == gjgjb::TRUNCATED, "loadAny short input");
    }

    // ------------------------------------------------------------------
    // 5. Randomized DSL differential: host gjbin eval vs GJB + ISA VM
    // ------------------------------------------------------------------
    {
        std::mt19937_64 rng(0x20261221ULL);
        auto genExpr = [&](auto &&self, int depth) -> std::string {
            if (depth <= 0) {
                int pick = (int)(rng() % 8);
                if (pick < 3) return std::string(1, (char)('a' + pick));
                unsigned long long lit = 1 + rng() % 999999;
                return std::to_string(lit);
            }
            int pick = (int)(rng() % 6);
            if (pick == 0) return "(" + self(self, depth - 1) + " + " + self(self, depth - 1) + ")";
            if (pick == 1) return "(" + self(self, depth - 1) + " - " + self(self, depth - 1) + ")";
            if (pick == 2) return "(" + self(self, depth - 1) + " * " + self(self, depth - 1) + ")";
            if (pick == 3) return "(-" + self(self, depth - 1) + ")";
            return self(self, 0);
        };
        int rndOk = 0;
        for (int i = 0; i < 60; i++) {
            std::string a = std::to_string(1 + rng() % 1000000000ULL) + std::to_string(rng() % 1000000000ULL);
            std::string b = std::to_string(1 + rng() % 1000000000ULL);
            std::string c = std::to_string(1 + rng() % 1000000000ULL);
            std::string expr = genExpr(genExpr, 2 + (int)(rng() % 2));
            std::string src = "module rnd" + std::to_string(i) + ";\n"
                              "fn main() -> bigint {\n"
                              "  let a: bigint = " + a + ";\n"
                              "  let b: bigint = " + b + ";\n"
                              "  let c: bigint = " + c + ";\n"
                              "  return " + expr + ";\n"
                              "}\n";
            try {
                gjdsl::FrontendResult fr = gjdsl::compileToIR(src);
                CHECK(gjir::verifyModule(fr.module).empty(), "random " + std::to_string(i) + " IR verify");
                std::string eerr;
                std::string host = gjir::evalToDec(fr.module, "main", eerr);
                CHECK(eerr.empty(), "random " + std::to_string(i) + " host eval: " + eerr);
                gjir::PassOptions opt; gjir::PassReport rep;
                gjir::runPasses(fr.module, opt, rep);
                gjir::LowerResult lr = gjir::lowerModule(fr.module, "main");
                CHECK(lr.ok, "random " + std::to_string(i) + " lower: " + lr.error);
                if (!lr.ok) continue;
                std::vector<unsigned char> bytes;
                gjgjb::Status es = gjgjb::gjbEncode(lr.mod, "module=@rnd; compiler=random-test", bytes);
                CHECK(es.ok(), "random " + std::to_string(i) + " encode: " + es.message);
                if (!es.ok()) continue;
                gjgjb::GjbImage img;
                gjgjb::Status ds = gjgjb::loadAny(bytes, img);
                CHECK(ds.ok(), "random " + std::to_string(i) + " decode: " + ds.message);
                if (!ds.ok()) continue;
                std::string dec, rerr;
                gjgjb::Status rs = gjgjb::execImage(img, dec, rerr);
                CHECK(rs.ok() && dec == host, "random " + std::to_string(i) + " VM==host: " +
                                                  dec + " vs " + host + " / " + rerr);
                if (rs.ok() && dec == host) rndOk++;
            } catch (const std::exception &ex) {
                CHECK(false, "random " + std::to_string(i) + " exception: " + ex.what());
            }
        }
        CHECK(rndOk == 60, "randomized DSL differential count=" + std::to_string(rndOk));
    }

    std::cout << "GJ_V10 OK fails=" << gFails << " checks=" << gChecks
              << " dsl_examples=" << exampleOk << " gjb=gjb1+gj02 legacy=tested\n";
    return gFails == 0 ? 0 : 1;
}