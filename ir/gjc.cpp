// IR-12 compiler driver prototype: read GJ-IR -> verify -> passes -> emit IR/ISA/report.
#include "gj_ir.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

static void usage() {
    std::cerr << "usage: gjc <input.gjir> --out-dir <dir> [--no-passes] [--strategy=school|kara|toom|fft] [--run]\n";
}

int main(int argc, char **argv) {
    std::string input, outDir, strategyStr;
    bool noPasses = false, doRun = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--out-dir") {
            if (i + 1 >= argc) { usage(); return 1; }
            outDir = argv[++i];
        } else if (a.rfind("--out-dir=", 0) == 0) {
            outDir = a.substr(10);
        } else if (a == "--no-passes") {
            noPasses = true;
        } else if (a == "--run") {
            doRun = true;
        } else if (a.rfind("--strategy=", 0) == 0) {
            strategyStr = a.substr(std::string("--strategy=").size());
        } else if (!a.empty() && a[0] != '-' && input.empty()) {
            input = a;
        } else {
            std::cerr << "gjc: error: unknown argument '" << a << "'\n";
            usage();
            return 1;
        }
    }
    if (input.empty()) { usage(); return 1; }
    if (outDir.empty()) outDir = ".";
    std::ifstream in(input, std::ios::binary);
    if (!in) { std::cerr << "gjc: error: cannot open input file\n"; return 5; }
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string src = ss.str();

    gjir::Module mod;
    try {
        mod = gjir::parseModule(src);
    } catch (const gjir::ParseError &e) {
        std::cerr << "gjc: parse error: " << e.what() << "\n";
        return 2;
    } catch (const std::exception &e) {
        std::cerr << "gjc: parse exception: " << e.what() << "\n";
        return 2;
    }
    auto verrs = gjir::verifyModuleDetailed(mod);
    if (!verrs.empty()) {
        std::cerr << "gjc: verify error: " << verrs[0];
        if (verrs.size() > 1) std::cerr << " (+" << (verrs.size() - 1) << " more)";
        std::cerr << "\n";
        return 3;
    }

    gjir::PassOptions opts;
    if (!strategyStr.empty()) {
        gjir::MulStrategy st;
        if (!gjir::parseMulStrategy(strategyStr, st)) {
            std::cerr << "gjc: error: bad --strategy value '" << strategyStr << "'\n";
            return 1;
        }
        opts.thr.overrideStrategy = (int)st;
    }
    gjir::PassReport rep;
    std::string report;
    if (noPasses) {
        rep.lines.push_back("[gjc] passes skipped (--no-passes)");
    } else {
        gjir::runPasses(mod, opts, rep);
    }
    for (const auto &l : rep.lines) report += l + "\n";

    gjir::LowerResult lr = gjir::lowerModule(mod, "main");
    if (!lr.ok) {
        report += std::string("[lower] error: ") + lr.error + "\n";
        std::error_code ec;
        std::filesystem::create_directories(outDir, ec);
        std::filesystem::path baseIn = std::filesystem::path(input).stem();
        std::ofstream rf((std::filesystem::path(outDir) / (baseIn.string() + ".report.txt")).string());
        if (rf) rf << report;
        std::cerr << "gjc: lowering error: " << lr.error << "\n";
        return 4;
    }
    for (const auto &n : lr.notes) report += "[lower] " + n + "\n";
    report += "[verify] input_ir=ok emitted_gjisa=ok\n";
    report += "[emit] module=" + mod.name + " passes=" + std::string(noPasses ? "none" : "threshold,carry,mont,ntt,layout,parallel") + "\n";

    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);
    if (ec) { std::cerr << "gjc: error: cannot create out dir\n"; return 5; }
    std::filesystem::path baseIn = std::filesystem::path(input).stem();
    std::filesystem::path p = std::filesystem::path(outDir);
    std::string base = baseIn.string();
    std::ofstream fIr((p / (base + ".out.gjir")).string(), std::ios::binary);
    std::ofstream fAsm((p / (base + ".out.isas")).string(), std::ios::binary);
    std::ofstream fHex((p / (base + ".out.isab")).string(), std::ios::binary);
    std::ofstream fRep((p / (base + ".report.txt")).string(), std::ios::binary);
    if (!fIr || !fAsm || !fHex || !fRep) { std::cerr << "gjc: error: cannot write output files\n"; return 5; }
    fIr << gjir::printModule(mod);
    fAsm << lr.asmText;
    for (size_t i = 0; i < lr.mod.code.size(); i++) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)gjisa::encode(lr.mod.code[i]));
        fHex << buf << "\n";
    }
    fRep << report;

    if (doRun) {
        gjisa::VM vm;
        std::string e;
        if (!vm.loadVerified(lr.mod, e)) { std::cerr << "gjc: run error: " << e << "\n"; return 4; }
        try { vm.run(); } catch (const std::exception &ex) { std::cerr << "gjc: run exception: " << ex.what() << "\n"; return 4; }
        std::cout << "result=" << vm.b[0].toDec() << "\n";
    }
    std::cout << "gjc: ok module=" << mod.name << " code=" << lr.mod.code.size() << " out=" << outDir << "\n";
    return 0;
}