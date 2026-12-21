// gjr P4: GJ-DSL runtime CLI (interpreter / x86-64 JIT, runtime bigint args).
#include "gj_dsl_runtime.h"
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

static const char *kVersion = "gjr p4-0.2-fix (GJ-DSL 1.0 runtime + x86-64 straight-line JIT)";
static constexpr size_t kMaxBenchN = 10000;

static bool parseStrictSize(const char *s, size_t &out, std::string &why) {
    if (!s || *s == '\0') { why = "empty value"; return false; }
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p < '0' || *p > '9') { why = "expected a non-negative decimal integer"; return false; }
    }
    errno = 0;
    char *end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0') { why = "invalid decimal integer"; return false; }
    if (errno == ERANGE) { why = "value out of range"; return false; }
    if (v > (unsigned long long)std::numeric_limits<size_t>::max()) {
        why = "value out of range";
        return false;
    }
    out = (size_t)v;
    return true;
}

static std::filesystem::path fsPath(const std::string &s) {
#ifdef _WIN32
    return std::filesystem::u8path(s);
#else
    return std::filesystem::path(s);
#endif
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

static void usage(std::ostream &os) {
    os << "gjr P4 - GJ-DSL runtime / JIT\n"
       << "usage:\n"
       << "  gjr <input.gj> [--call <fn>] [--arg <decimal>]... [--mode=auto|jit|interp]\n"
       << "                 [--force-fail] [--max-ops <n>] [--bench <n>] [--version]\n"
       << "  gjr --run-gjb <file.gjb>\n"
       << "notes:\n"
       << "  Default call is main; --arg may be repeated. --bench compares JIT vs\n"
       << "  interpreter over n calls. JIT is x86-64 straight-line bigint native code.\n";
}

static int runMain(int argc, char **argv) {
    std::string input, runGjb, callName = "main", modeStr = "auto";
    std::vector<std::string> argStr;
    bool forceFail = false, wantHelp = false, wantVersion = false, benchSet = false;
    size_t maxOps = 1000000;
    size_t benchN = 0;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") wantHelp = true;
        else if (a == "--version") wantVersion = true;
        else if (a == "--call") { if (i + 1 >= argc) { usage(std::cerr); return 1; } callName = argv[++i]; }
        else if (a == "--arg") { if (i + 1 >= argc) { usage(std::cerr); return 1; } argStr.push_back(argv[++i]); }
        else if (a == "--mode") { if (i + 1 >= argc) { usage(std::cerr); return 1; } modeStr = argv[++i]; }
        else if (a.rfind("--mode=", 0) == 0) modeStr = a.substr(7);
        else if (a == "--force-fail") forceFail = true;
        else if (a == "--max-ops") {
            if (i + 1 >= argc) { usage(std::cerr); return 1; }
            std::string why;
            if (!parseStrictSize(argv[++i], maxOps, why)) {
                std::cerr << "gjr: bad --max-ops value '" << argv[i] << "': " << why << "\n";
                usage(std::cerr);
                return 1;
            }
        }
        else if (a == "--bench") {
            if (i + 1 >= argc) { usage(std::cerr); return 1; }
            std::string why;
            if (!parseStrictSize(argv[++i], benchN, why)) {
                std::cerr << "gjr: bad --bench value '" << argv[i] << "': " << why << "\n";
                usage(std::cerr);
                return 1;
            }
            if (benchN == 0 || benchN > kMaxBenchN) {
                std::cerr << "gjr: bad --bench value '" << argv[i] << "': must be 1.."
                          << kMaxBenchN << "\n";
                return 1;
            }
            benchSet = true;
        }
        else if (a == "--run-gjb") { if (i + 1 >= argc) { usage(std::cerr); return 1; } runGjb = argv[++i]; }
        else if (!a.empty() && a[0] != '-' && input.empty()) input = a;
        else { std::cerr << "gjr: unknown argument '" << a << "'\n"; usage(std::cerr); return 1; }
    }
    if (wantHelp) { usage(std::cout); return 0; }
    if (wantVersion) { std::cout << kVersion << "\n"; return 0; }

    if (!runGjb.empty()) {
        std::vector<unsigned char> bytes;
        if (!readBytes(runGjb, bytes)) { std::cerr << "gjr: io error: cannot read " << runGjb << "\n"; return 6; }
        gjrt::GjbRunResult r = gjrt::runGjbBytes(bytes);
        if (!r.ok) { std::cerr << "gjr: gjb error[" << r.code << "]: " << r.error << "\n"; return 8; }
        std::cout << "container=" << (r.legacyV02 ? "GJ02/0.2" : "GJB1/1.0")
                  << " engine=vm-interp result=" << r.decimal << "\n";
        return 0;
    }
    if (input.empty()) { usage(std::cerr); return 1; }

    std::vector<unsigned char> bytes;
    if (!readBytes(input, bytes)) { std::cerr << "gjr: io error: cannot read " << input << "\n"; return 6; }
    std::string src(bytes.begin(), bytes.end());

    gjrt::DslRuntime rt;
    std::string err;
    if (!rt.load(src, err)) { std::cerr << "gjr: dsl error: " << err << "\n"; return 2; }

    std::vector<gjrt::BigInt> args;
    try {
        for (const auto &s : argStr) args.emplace_back(s);
    } catch (...) { std::cerr << "gjr: bad --arg decimal\n"; return 1; }

    gjrt::ExecMode mode = gjrt::ExecMode::Auto;
    if (modeStr == "auto") mode = gjrt::ExecMode::Auto;
    else if (modeStr == "jit") mode = gjrt::ExecMode::Jit;
    else if (modeStr == "interp") mode = gjrt::ExecMode::Interp;
    else { std::cerr << "gjr: bad --mode '" << modeStr << "'\n"; return 1; }

    if (!benchSet) {
        gjrt::RunOptions opt;
        opt.mode = mode;
        opt.forceCompileFail = forceFail;
        opt.maxOps = maxOps;
        gjrt::RunResult r = rt.call(callName, args, opt);
        if (!r.ok) { std::cerr << "gjr: run error: " << r.error << "\n"; return 9; }
        std::cout << "engine=" << (r.usedJit ? "jit" : "interp")
                  << " ops=" << r.ops
                  << " code_bytes=" << r.codeBytes
                  << " result=" << r.value.toDec() << "\n";
        return 0;
    }

    // Bench: compare interpreter and JIT on the same callable.
    double compileNs = 0.0;
    {
        std::string perr;
        auto c0 = std::chrono::steady_clock::now();
        bool pok = rt.precompile(callName, perr);
        auto c1 = std::chrono::steady_clock::now();
        compileNs = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(c1 - c0).count();
        if (!pok) { std::cerr << "gjr: bench precompile error: " << perr << "\n"; return 9; }
    }
    gjrt::RunOptions io;
    io.mode = gjrt::ExecMode::Interp;
    io.maxOps = maxOps;
    gjrt::RunResult ri = rt.call(callName, args, io);
    if (!ri.ok) { std::cerr << "gjr: bench interp error: " << ri.error << "\n"; return 9; }
    gjrt::RunOptions jo;
    jo.mode = gjrt::ExecMode::Jit;
    jo.forceCompileFail = forceFail;
    jo.maxOps = maxOps;
    gjrt::RunResult rj = rt.call(callName, args, jo);
    if (!rj.ok) { std::cerr << "gjr: bench jit error: " << rj.error << "\n"; return 9; }
    if (ri.value.toDec() != rj.value.toDec()) {
        std::cerr << "gjr: bench mismatch interp vs jit\n"; return 9;
    }
    auto timeMode = [&](gjrt::ExecMode m) -> double {
        gjrt::RunOptions o;
        o.mode = m; o.maxOps = maxOps;
        double best = 1e300;
        for (int rep = 0; rep < 3; rep++) {
            auto t0 = std::chrono::steady_clock::now();
            for (size_t k = 0; k < benchN; k++) {
                gjrt::RunResult r = rt.call(callName, args, o);
                if (!r.ok) return -1.0;
            }
            auto t1 = std::chrono::steady_clock::now();
            double ns = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            if (ns < best) best = ns;
        }
        return best / (double)benchN;
    };
    double ti = timeMode(gjrt::ExecMode::Interp);
    double tj = timeMode(gjrt::ExecMode::Jit);
    if (ti < 0 || tj < 0) { std::cerr << "gjr: bench run failed\n"; return 9; }
    std::string argMeta;
    for (size_t i = 0; i < argStr.size(); i++) {
        if (i) argMeta += ",";
        argMeta += argStr[i];
    }
    std::printf("bench_n=%zu args=%s call=%s ops=%zu code_bytes=%zu compile_ns=%.1f interp_ns=%.1f jit_ns=%.1f speedup=%.3f result=%s\n",
                benchN, argMeta.c_str(), callName.c_str(), rj.ops, rj.codeBytes, compileNs, ti, tj,
                tj > 0 ? ti / tj : 0.0, rj.value.toDec().c_str());
    return 0;
}

#ifdef _WIN32
int wmain(int argc, wchar_t **wargv) {
    std::vector<std::string> args;
    for (int i = 0; i < argc; i++) {
        int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
        std::string s;
        s.resize(n > 0 ? (size_t)(n - 1) : 0);
        if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], n, nullptr, nullptr);
        args.push_back(s);
    }
    std::vector<char *> av;
    for (auto &s : args) av.push_back(&s[0]);
    return runMain((int)av.size(), av.data());
}
#else
int main(int argc, char **argv) { return runMain(argc, argv); }
#endif