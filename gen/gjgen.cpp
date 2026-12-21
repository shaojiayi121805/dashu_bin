// gjgen: parameterized formula -> GJ-IR -> passes -> GJ-ISA -> GJB v1.0 CLI.
// Exit codes: 0 ok, 1 usage/argument, 2 generator validation, 3 IR verify,
// 4 lowering, 5 I/O, 6 GJB encode, 7 reload/VM run, 8 oracle mismatch.
#include "gj_gen.h"
#include "../v10/gj_gjb.h"
#include <cstdio>
#include <cstdlib>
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

static const char *kVersionLine = "gjgen v0.1 (GJ-GEN route C; GJ-IR 0.3; GJ-ISA 0.2; GJB 1.0)";

static std::filesystem::path fsPath(const std::string &s) {
#ifdef _WIN32
    return std::filesystem::u8path(s);
#else
    return std::filesystem::path(s);
#endif
}

static void usage(std::ostream &os) {
    os << "gjgen v0.1 - parameterized formula generator (route C)\n"
       << "usage:\n"
       << "  gjgen --template ntt --n <2|4|8> --mod <m> --omega <w>\n"
       << "        [--input x0,x1,...] [--ret-index k] [--name base]\n"
       << "        [--out-dir dir] [--no-passes] [--strategy school|kara|toom|fft]\n"
       << "        [--emit-ir] [--emit-asm] [--emit-gjb] [--dump] [--run]\n"
       << "  gjgen --version\n"
       << "notes:\n"
       << "  omega is a primitive n-th root of unity modulo mod: omega^n == 1 and\n"
       << "  omega^(n/2) != 1 (mod). --input defaults to 1,2,...,n.\n"
       << "  Default outputs: <base>.gjir (generated), <base>.out.gjir (post-pass),\n"
       << "  <base>.out.isas, <base>.out.isab, <base>.gjb, <base>.report.txt.\n"
       << "  If any --emit-* flag is given, only selected artifacts are written\n"
       << "  (the generated <base>.gjir and report are always written).\n";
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

static bool parseU64(const std::string &s, uint64_t &out) {
    if (s.empty() || s[0] == '-') return false;
    try {
        size_t pos = 0;
        unsigned long long v = std::stoull(s, &pos, 10);
        if (pos != s.size()) return false;
        out = (uint64_t)v;
        return true;
    } catch (...) {
        return false;
    }
}

static bool parseInt(const std::string &s, int &out) {
    if (s.empty()) return false;
    try {
        size_t pos = 0;
        long v = std::stol(s, &pos, 10);
        if (pos != s.size()) return false;
        out = (int)v;
        return true;
    } catch (...) {
        return false;
    }
}

static bool parseInputList(const std::string &s, std::vector<uint64_t> &out) {
    out.clear();
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        std::string tok = (comma == std::string::npos) ? s.substr(start) : s.substr(start, comma - start);
        uint64_t v = 0;
        if (!parseU64(tok, v)) return false;
        out.push_back(v);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

static int runMain(int argc, char **argv) {
    std::string tmpl, outDir = ".", strategyStr, name;
    bool haveN = false, haveMod = false, haveOmega = false;
    int n = 8;
    uint64_t mod = 998244353ULL, omega = 372528824ULL;
    int retIndex = 0;
    std::vector<uint64_t> input;
    bool inputGiven = false;
    bool emitIr = false, emitAsm = false, emitGjb = false;
    bool noPasses = false, doRun = false, doDump = false;
    bool wantVersion = false, wantHelp = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](const char *flag, std::string &dst) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "gjgen: error: " << flag << " requires a value\n";
                return false;
            }
            dst = argv[++i];
            return true;
        };
        if (a == "--version") wantVersion = true;
        else if (a == "--help" || a == "-h") wantHelp = true;
        else if (a == "--template") {
            if (!need("--template", tmpl)) return 1;
        } else if (a.rfind("--template=", 0) == 0) tmpl = a.substr(11);
        else if (a == "--n") {
            std::string s;
            if (!need("--n", s) || !parseInt(s, n)) {
                std::cerr << "gjgen: error: bad --n value\n";
                return 1;
            }
            haveN = true;
        } else if (a.rfind("--n=", 0) == 0) {
            if (!parseInt(a.substr(4), n)) {
                std::cerr << "gjgen: error: bad --n value\n";
                return 1;
            }
            haveN = true;
        } else if (a == "--mod") {
            std::string s;
            if (!need("--mod", s) || !parseU64(s, mod)) {
                std::cerr << "gjgen: error: bad --mod value\n";
                return 1;
            }
            haveMod = true;
        } else if (a.rfind("--mod=", 0) == 0) {
            if (!parseU64(a.substr(6), mod)) {
                std::cerr << "gjgen: error: bad --mod value\n";
                return 1;
            }
            haveMod = true;
        } else if (a == "--omega") {
            std::string s;
            if (!need("--omega", s) || !parseU64(s, omega)) {
                std::cerr << "gjgen: error: bad --omega value\n";
                return 1;
            }
            haveOmega = true;
        } else if (a.rfind("--omega=", 0) == 0) {
            if (!parseU64(a.substr(8), omega)) {
                std::cerr << "gjgen: error: bad --omega value\n";
                return 1;
            }
            haveOmega = true;
        } else if (a == "--input") {
            std::string s;
            if (!need("--input", s) || !parseInputList(s, input)) {
                std::cerr << "gjgen: error: bad --input list\n";
                return 1;
            }
            inputGiven = true;
        } else if (a.rfind("--input=", 0) == 0) {
            if (!parseInputList(a.substr(8), input)) {
                std::cerr << "gjgen: error: bad --input list\n";
                return 1;
            }
            inputGiven = true;
        } else if (a == "--ret-index") {
            std::string s;
            if (!need("--ret-index", s) || !parseInt(s, retIndex)) {
                std::cerr << "gjgen: error: bad --ret-index value\n";
                return 1;
            }
        } else if (a.rfind("--ret-index=", 0) == 0) {
            if (!parseInt(a.substr(12), retIndex)) {
                std::cerr << "gjgen: error: bad --ret-index value\n";
                return 1;
            }
        } else if (a == "--name") {
            if (!need("--name", name)) return 1;
        } else if (a.rfind("--name=", 0) == 0) name = a.substr(7);
        else if (a == "--out-dir") {
            if (!need("--out-dir", outDir)) return 1;
        } else if (a.rfind("--out-dir=", 0) == 0) outDir = a.substr(10);
        else if (a == "--no-passes") noPasses = true;
        else if (a == "--strategy") {
            if (!need("--strategy", strategyStr)) return 1;
        } else if (a.rfind("--strategy=", 0) == 0) strategyStr = a.substr(11);
        else if (a == "--emit-ir") emitIr = true;
        else if (a == "--emit-asm") emitAsm = true;
        else if (a == "--emit-gjb") emitGjb = true;
        else if (a == "--dump") doDump = true;
        else if (a == "--run") doRun = true;
        else {
            std::cerr << "gjgen: error: unknown argument '" << a << "'\n";
            usage(std::cerr);
            return 1;
        }
    }
    (void)haveN;
    (void)haveMod;
    (void)haveOmega;

    if (wantVersion) {
        std::cout << kVersionLine << "\n";
        return 0;
    }
    if (wantHelp) {
        usage(std::cout);
        return 0;
    }
    if (tmpl.empty()) {
        std::cerr << "gjgen: error: --template is required (supported: ntt)\n";
        usage(std::cerr);
        return 1;
    }
    if (tmpl != "ntt") {
        std::cerr << "gjgen: error: unknown template '" << tmpl << "' (supported: ntt)\n";
        return 1;
    }

    gjgen::NttParams params;
    params.n = n;
    params.mod = mod;
    params.omega = omega;
    if (!inputGiven) {
        input.resize((size_t)n);
        for (int i = 0; i < n; i++) input[(size_t)i] = (uint64_t)(i + 1);
    }

    gjgen::Error gerr;
    gjgen::NttResult gen = gjgen::generateNtt(params, input, retIndex, gerr);
    if (!gerr.ok()) {
        std::cerr << "gjgen: generation error[" << (int)gerr.code << "]: " << gerr.message << "\n";
        return 2;
    }

    std::string report;
    std::ostringstream meta;
    meta << "[gen] template=ntt n=" << n << " mod=" << mod << " omega=" << omega
         << " ret_index=" << retIndex << " input=";
    for (int i = 0; i < n; i++) { if (i) meta << ","; meta << input[(size_t)i]; }
    meta << "\n[gen] stages=" << gen.stages << " butterflies=" << gen.butterflies
         << " ir_instrs=" << gen.irInstrCount << "\n";
    meta << "[oracle] expected=";
    for (int i = 0; i < n; i++) { if (i) meta << ","; meta << gen.expected[(size_t)i]; }
    meta << "\n[oracle] selected=" << gen.selected << "\n";
    report += meta.str();

    auto verrs = gjir::verifyModuleDetailed(gen.module);
    if (!verrs.empty()) {
        std::istringstream vs(verrs[0]);
        report += "[verify] generated_ir=failed: " + verrs[0] + "\n";
        std::cerr << "gjgen: generated IR verify error: " << verrs[0] << "\n";
        return 3;
    }
    report += "[verify] generated_ir=ok\n";

    gjir::PassOptions opts;
    if (!strategyStr.empty()) {
        gjir::MulStrategy st;
        if (!gjir::parseMulStrategy(strategyStr, st)) {
            std::cerr << "gjgen: error: bad --strategy value '" << strategyStr << "'\n";
            return 1;
        }
        opts.thr.overrideStrategy = (int)st;
    }
    gjir::PassReport rep;
    if (noPasses) {
        rep.lines.push_back("[gjgen] passes skipped (--no-passes)");
    } else {
        gjir::runPasses(gen.module, opts, rep);
    }
    for (const auto &l : rep.lines) report += l + "\n";

    gjir::LowerResult lr = gjir::lowerModule(gen.module, "main");
    if (!lr.ok) {
        report += std::string("[lower] error: ") + lr.error + "\n";
        std::error_code ec;
        std::filesystem::create_directories(fsPath(outDir), ec);
        std::string base = name.empty() ? ("ntt_n" + std::to_string(n)) : name;
        writeText(fsPath(outDir) / fsPath(base + ".report.txt"), report);
        std::cerr << "gjgen: lowering error: " << lr.error << "\n";
        return 4;
    }
    for (const auto &ln : lr.notes) report += "[lower] " + ln + "\n";
    report += "[verify] emitted_gjisa=ok\n";
    report += "[emit] module=" + gen.module.name + " passes=" +
              std::string(noPasses ? "none" : "threshold,carry,mont,ntt,layout,parallel") + "\n";
    report += "[gjb] format=1.0 isa=2 sections=CODE,CONST,STRING,DEBUG checksum=crc32\n";

    std::string base = name.empty() ? ("ntt_n" + std::to_string(n)) : name;
    std::string debug = "module=" + gen.module.name + "; entry=main; source=gjgen; template=ntt; n=" +
                        std::to_string(n) + "; mod=" + std::to_string(mod) +
                        "; omega=" + std::to_string(omega) + "; ret_index=" +
                        std::to_string(retIndex) + "; compiler=gjgen-v0.1; gjb=1.0; isa=0.2";
    std::vector<unsigned char> gjbBytes;
    gjgjb::Status es = gjgjb::gjbEncode(lr.mod, debug, gjbBytes);
    if (!es.ok()) {
        std::cerr << "gjgen: gjb encode error[" << es.code << "]: " << es.message << "\n";
        return 6;
    }

    std::error_code ec;
    std::filesystem::create_directories(fsPath(outDir), ec);
    if (ec) {
        std::cerr << "gjgen: io error: cannot create out dir\n";
        return 5;
    }
    std::filesystem::path p = fsPath(outDir);
    if (!emitIr && !emitAsm && !emitGjb) {
        emitIr = emitAsm = emitGjb = true;
    }
    bool wrote = true;
    wrote = wrote && writeText(p / fsPath(base + ".gjir"), gen.ir);
    wrote = wrote && writeText(p / fsPath(base + ".report.txt"), report);
    if (emitIr) wrote = wrote && writeText(p / fsPath(base + ".out.gjir"), gjir::printModule(gen.module));
    if (emitAsm) {
        wrote = wrote && writeText(p / fsPath(base + ".out.isas"), lr.asmText);
        wrote = wrote && writeText(p / fsPath(base + ".out.isab"), hexLines(lr.mod));
    }
    if (emitGjb) wrote = wrote && writeBytes(p / fsPath(base + ".gjb"), gjbBytes);
    if (!wrote) {
        std::cerr << "gjgen: io error: cannot write output files\n";
        return 5;
    }

    if (doDump) {
        std::cout << gen.ir;
        std::cout << report;
    }

    if (doRun) {
        gjgjb::GjbImage img;
        gjgjb::Status ds = gjgjb::gjbDecode(gjbBytes, img);
        if (!ds.ok()) {
            std::cerr << "gjgen: run error: encoded GJB failed reload[" << ds.code << "]: "
                      << ds.message << "\n";
            return 7;
        }
        std::string dec, err;
        gjgjb::Status rs = gjgjb::execImage(img, dec, err);
        if (!rs.ok()) {
            std::cerr << "gjgen: run error[" << rs.code << "]: " << err << "\n";
            return 7;
        }
        std::cout << "result=" << dec << "\n";
        std::string want = std::to_string(gen.selected);
        if (dec != want) {
            std::cerr << "gjgen: oracle mismatch: vm=" << dec << " expected=" << want << "\n";
            return 8;
        }
        std::cout << "oracle=match expected=" << want << "\n";
    }

    std::cout << "gjgen: ok template=ntt n=" << n << " mod=" << mod << " omega=" << omega
              << " ret_index=" << retIndex << " expected=" << gen.selected
              << " butterflies=" << gen.butterflies << " ir_instrs=" << gen.irInstrCount
              << " code=" << lr.mod.code.size() << " gjb_bytes=" << gjbBytes.size()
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