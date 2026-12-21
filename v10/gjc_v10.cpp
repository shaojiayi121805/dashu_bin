// GJ-DSL v1.0 / GJB v1.0 command-line compiler and runner (DSL-03, ABI-01/02).
// Exit codes: 0 ok, 1 usage, 2 DSL parse, 3 DSL/type check, 4 IR verify,
// 5 lowering, 6 I/O, 7 GJB encode, 8 GJB/legacy load, 9 VM run.
#include "gj_dsl.h"
#include "gj_gjb.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

static const char *kVersionLine = "gjc v1.0 (GJ-DSL 1.0, GJB 1.0, GJ-ISA 0.2 compatible)";

// All CLI path arguments are treated as UTF-8. On Windows u8path converts
// them to wide paths so non-ASCII directories (e.g. CJK names) work.
static std::filesystem::path fsPath(const std::string &s) {
#ifdef _WIN32
    return std::filesystem::u8path(s);
#else
    return std::filesystem::path(s);
#endif
}

static void usage(std::ostream &os) {
    os << "GJ-DSL v1.0 compiler / GJB runner\n"
       << "usage:\n"
       << "  gjc <input.gj> --out-dir <dir> [--emit-ir] [--emit-asm] [--emit-gjb]\n"
       << "                 [--no-passes] [--strategy=school|kara|toom|fft] [--dump] [--run]\n"
       << "  gjc --run-gjb <file.gjb>\n"
       << "  gjc --version\n"
       << "notes:\n"
       << "  With no --emit-* flag, IR (.out.gjir), assembly/hex (.out.isas/.out.isab)\n"
       << "  and GJB (.gjb) are all written. --run executes the encoded GJB via the\n"
       << "  GJB loader and GJ-ISA reference VM.\n";
}

static bool readFile(const std::string &path, std::string &out) {
    std::ifstream f(fsPath(path), std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static bool readBytes(const std::string &path, std::vector<unsigned char> &out) {
    std::ifstream f(fsPath(path), std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    std::streamoff n = f.tellg();
    f.seekg(0, std::ios::beg);
    if (n < 0) return false;
    out.resize((size_t)n);
    if (n > 0) f.read((char *)out.data(), n);
    return static_cast<bool>(f) || f.eof();
}

static bool writeText(const std::filesystem::path &p, const std::string &s) {
    std::ofstream f(p, std::ios::binary);
    if (!f) return false;
    f.write(s.data(), (std::streamsize)s.size());
    return static_cast<bool>(f);
}

static bool writeBytes(const std::filesystem::path &p, const std::vector<unsigned char> &b) {
    std::ofstream f(p, std::ios::binary);
    if (!f) return false;
    if (!b.empty()) f.write((const char *)b.data(), (std::streamsize)b.size());
    return static_cast<bool>(f);
}

static std::string hexLines(const gjisa::Module &m) {
    std::ostringstream o;
    for (size_t i = 0; i < m.code.size(); i++) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)gjisa::encode(m.code[i]));
        o << buf << "\n";
    }
    return o.str();
}

static std::string stageLabel(gjdsl::Stage st) {
    switch (st) {
        case gjdsl::Stage::Parse: return "parse";
        case gjdsl::Stage::Type: return "type";
        case gjdsl::Stage::Verify: return "verify";
        case gjdsl::Stage::Lower: return "lower";
        case gjdsl::Stage::Io: return "io";
        case gjdsl::Stage::Abi: return "abi";
        case gjdsl::Stage::Run: return "run";
    }
    return "error";
}

static int runGjbFile(const std::string &path) {
    std::vector<unsigned char> bytes;
    if (!readBytes(path, bytes)) {
        std::cerr << "gjc: io error: cannot read " << path << "\n";
        return 6;
    }
    gjgjb::GjbImage img;
    gjgjb::Status st = gjgjb::loadAny(bytes, img);
    if (!st.ok()) {
        std::cerr << "gjc: gjb load error[" << st.code << "]: " << st.message << "\n";
        return 8;
    }
    std::cout << "container=" << (img.legacyV02 ? "GJ02/0.2" : "GJB1/1.0")
              << " isa=" << img.isaVersion
              << " code=" << img.mod.code.size()
              << " consts=" << img.mod.consts.size()
              << " strings=" << img.mod.strs.size() << "\n";
    std::string dec, err;
    gjgjb::Status rs = gjgjb::execImage(img, dec, err);
    if (!rs.ok()) {
        std::cerr << "gjc: run error[" << rs.code << "]: " << err << "\n";
        return 9;
    }
    std::cout << "result=" << dec << "\n";
    return 0;
}

static int runMain(int argc, char **argv) {
    std::string input, outDir, runGjb, strategyStr;
    bool emitIr = false, emitAsm = false, emitGjb = false;
    bool noPasses = false, doRun = false, doDump = false;
    bool wantVersion = false, wantHelp = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--version") wantVersion = true;
        else if (a == "--help" || a == "-h") wantHelp = true;
        else if (a == "--out-dir") {
            if (i + 1 >= argc) { usage(std::cerr); return 1; }
            outDir = argv[++i];
        } else if (a.rfind("--out-dir=", 0) == 0) outDir = a.substr(10);
        else if (a == "--run-gjb") {
            if (i + 1 >= argc) { usage(std::cerr); return 1; }
            runGjb = argv[++i];
        } else if (a == "--emit-ir") emitIr = true;
        else if (a == "--emit-asm") emitAsm = true;
        else if (a == "--emit-gjb") emitGjb = true;
        else if (a == "--no-passes") noPasses = true;
        else if (a == "--run") doRun = true;
        else if (a == "--dump") doDump = true;
        else if (a.rfind("--strategy=", 0) == 0) strategyStr = a.substr(11);
        else if (!a.empty() && a[0] != '-' && input.empty()) input = a;
        else {
            std::cerr << "gjc: error: unknown argument '" << a << "'\n";
            usage(std::cerr);
            return 1;
        }
    }
    if (wantHelp) { usage(std::cout); return 0; }
    if (wantVersion) { std::cout << kVersionLine << "\n"; return 0; }
    if (!runGjb.empty()) {
        if (!input.empty()) { std::cerr << "gjc: error: --run-gjb does not take a source input\n"; return 1; }
        return runGjbFile(runGjb);
    }
    if (input.empty()) { usage(std::cerr); return 1; }
    if (outDir.empty()) outDir = ".";
    if (!emitIr && !emitAsm && !emitGjb) { emitIr = emitAsm = emitGjb = true; }

    gjir::PassOptions opts;
    if (!strategyStr.empty()) {
        gjir::MulStrategy st;
        if (!gjir::parseMulStrategy(strategyStr, st)) {
            std::cerr << "gjc: error: bad --strategy value '" << strategyStr << "'\n";
            return 1;
        }
        opts.thr.overrideStrategy = (int)st;
    }

    std::string src;
    if (!readFile(input, src)) {
        std::cerr << "gjc: io error: cannot open input file\n";
        return 6;
    }

    gjdsl::FrontendResult fr;
    try {
        fr = gjdsl::compileToIR(src);
    } catch (const gjdsl::DslError &e) {
        std::cerr << "gjc: " << stageLabel(e.stage) << " error: " << e.str() << "\n";
        return (int)e.stage;
    } catch (const std::exception &e) {
        std::cerr << "gjc: parse exception: " << e.what() << "\n";
        return 2;
    }

    gjir::PassReport rep;
    if (noPasses) {
        rep.lines.push_back("[gjc] passes skipped (--no-passes)");
    } else {
        gjir::runPasses(fr.module, opts, rep);
    }
    gjir::LowerResult lr = gjir::lowerModule(fr.module, "main");
    std::string report;
    for (const auto &l : rep.lines) report += l + "\n";
    for (const auto &n : fr.notes) report += "[dsl] " + n + "\n";
    for (const auto &n : lr.notes) report += "[lower] " + n + "\n";
    if (!lr.ok) {
        report += std::string("[lower] error: ") + lr.error + "\n";
        std::error_code ec;
        std::filesystem::create_directories(fsPath(outDir), ec);
        std::filesystem::path baseIn = fsPath(input).stem();
        writeText(fsPath(outDir) / fsPath(baseIn.u8string() + ".report.txt"), report);
        std::cerr << "gjc: lowering error: " << lr.error << "\n";
        return 5;
    }
    report += "[verify] dsl_ir=ok emitted_gjisa=ok\n";
    report += "[emit] module=" + fr.module.name + " passes=" +
              std::string(noPasses ? "none" : "threshold,carry,mont,ntt,layout,parallel") + "\n";
    report += "[gjb] format=1.0 isa=2 sections=CODE,CONST,STRING,DEBUG checksum=crc32\n";

    std::filesystem::path baseIn = fsPath(input).stem();
    std::string base = baseIn.u8string();
    std::string debug = "module=" + fr.module.name + "; entry=main; source=" + base +
                        ".gj; compiler=gjc-v1.0; dsl=1.0; gjb=1.0; isa=0.2; functions=" +
                        std::to_string(fr.functionCount) + "; inlined_calls=" +
                        std::to_string(fr.inlinedCalls);
    std::vector<unsigned char> gjbBytes;
    gjgjb::Status es = gjgjb::gjbEncode(lr.mod, debug, gjbBytes);
    if (!es.ok()) {
        std::cerr << "gjc: gjb encode error[" << es.code << "]: " << es.message << "\n";
        return 7;
    }

    std::error_code ec;
    std::filesystem::create_directories(fsPath(outDir), ec);
    if (ec) {
        std::cerr << "gjc: io error: cannot create out dir\n";
        return 6;
    }
    std::filesystem::path p = fsPath(outDir);
    bool wrote = true;
    if (emitIr) wrote = wrote && writeText(p / fsPath(base + ".out.gjir"), gjir::printModule(fr.module));
    if (emitAsm) wrote = wrote && writeText(p / fsPath(base + ".out.isas"), lr.asmText);
    if (emitAsm) wrote = wrote && writeText(p / fsPath(base + ".out.isab"), hexLines(lr.mod));
    if (emitGjb) wrote = wrote && writeBytes(p / fsPath(base + ".gjb"), gjbBytes);
    wrote = wrote && writeText(p / fsPath(base + ".report.txt"), report);
    if (!wrote) {
        std::cerr << "gjc: io error: cannot write output files\n";
        return 6;
    }

    if (doDump) {
        std::cout << gjir::printModule(fr.module);
        std::cout << report;
    }

    std::string result;
    if (doRun) {
        gjgjb::GjbImage img;
        gjgjb::Status ds = gjgjb::gjbDecode(gjbBytes, img);
        if (!ds.ok()) {
            std::cerr << "gjc: run error: encoded GJB failed reload[" << ds.code << "]: " << ds.message << "\n";
            return 8;
        }
        std::string dec, err;
        gjgjb::Status rs = gjgjb::execImage(img, dec, err);
        if (!rs.ok()) {
            std::cerr << "gjc: run error[" << rs.code << "]: " << err << "\n";
            return 9;
        }
        result = dec;
        std::cout << "result=" << dec << "\n";
    }
    std::cout << "gjc-v1.0: ok module=" << fr.module.name
              << " code=" << lr.mod.code.size()
              << " gjb_bytes=" << gjbBytes.size()
              << " out=" << outDir << "\n";
    return 0;
}

#ifdef _WIN32
int main() {
    SetConsoleOutputCP(CP_UTF8);
    int argc = 0;
    LPWSTR *wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!wargv) return 1;
    std::vector<std::string> args;
    for (int i = 0; i < argc; i++) {
        int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
        if (n <= 0) { args.push_back(std::string()); continue; }
        std::string s((size_t)n, '\0');
        WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], n, nullptr, nullptr);
        s.resize((size_t)n - 1);
        args.push_back(s);
    }
    LocalFree(wargv);
    std::vector<char *> ptrs;
    ptrs.reserve(args.size());
    for (auto &s : args) ptrs.push_back(&s[0]);
    return runMain((int)ptrs.size(), ptrs.data());
}
#else
int main(int argc, char **argv) { return runMain(argc, argv); }
#endif