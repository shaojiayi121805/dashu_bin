// GJ v1.0 pipeline latency ledger (QA-02). Reports raw per-op ns only;
// no speedup claim is made.
#include "gj_dsl.h"
#include "gj_gjb.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::string readText(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::string();
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string platformName() {
#ifdef _WIN32
    return "windows-x64";
#elif defined(__linux__) && defined(__aarch64__)
    return "linux-arm64";
#elif defined(__linux__)
    return "linux-x64";
#else
    return "unknown";
#endif
}

int main(int argc, char **argv) {
    std::string csvPath = "v10_bench.csv", jsonPath = "v10_bench.json";
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--csv" && i + 1 < argc) csvPath = argv[++i];
        else if (a == "--json" && i + 1 < argc) jsonPath = argv[++i];
    }
    std::string src = readText("examples/mul_add.gj");
    if (src.empty()) { std::cerr << "bench: cannot read examples/mul_add.gj\n"; return 2; }

    gjdsl::FrontendResult baseFr = gjdsl::compileToIR(src);
    gjir::Module basePassMod = baseFr.module;
    gjir::PassOptions opt;
    gjir::PassReport rep;
    gjir::runPasses(basePassMod, opt, rep);
    gjir::LowerResult baseLr = gjir::lowerModule(basePassMod, "main");
    if (!baseLr.ok) { std::cerr << "bench: lower failed: " << baseLr.error << "\n"; return 2; }
    std::vector<unsigned char> baseGjb;
    gjgjb::Status es = gjgjb::gjbEncode(baseLr.mod, "module=@mul_add; compiler=gj_v10_bench", baseGjb);
    if (!es.ok()) { std::cerr << "bench: encode failed: " << es.message << "\n"; return 2; }
    gjgjb::GjbImage baseImg;
    gjgjb::Status ds = gjgjb::gjbDecode(baseGjb, baseImg);
    if (!ds.ok()) { std::cerr << "bench: decode failed: " << ds.message << "\n"; return 2; }

    volatile size_t sink = 0;
    struct Row { std::string name; int iters; long long bestNs; long long medNs; };
    std::vector<Row> rows;

    auto measure = [&](const std::string &name, int iters, auto &&fn) {
        for (int i = 0; i < 3; i++) sink += fn();
        std::vector<long long> batches;
        for (int b = 0; b < 5; b++) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; i++) sink += fn();
            auto t1 = std::chrono::steady_clock::now();
            long long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            batches.push_back(ns / iters);
        }
        std::sort(batches.begin(), batches.end());
        rows.push_back({name, iters, batches.front(), batches[batches.size() / 2]});
    };

    // 1. Front end only: parse + typecheck + lower to IR, no optimization passes.
    measure("dsl_compile_ir", 100, [&]() -> size_t {
        gjdsl::FrontendResult fr = gjdsl::compileToIR(src);
        return fr.irInstructionCount;
    });
    // 2. Passes + lowering to GJ-ISA (starting from a fresh IR copy).
    measure("passes_lower_isa", 100, [&]() -> size_t {
        gjir::Module m = baseFr.module;
        gjir::PassOptions o;
        gjir::PassReport r;
        gjir::runPasses(m, o, r);
        gjir::LowerResult lr = gjir::lowerModule(m, "main");
        return lr.ok ? lr.mod.code.size() : 0;
    });
    // 3. GJB encode (includes module verification and CRC-32).
    measure("gjb_encode", 200, [&]() -> size_t {
        std::vector<unsigned char> bytes;
        gjgjb::gjbEncode(baseLr.mod, "module=@mul_add; compiler=gj_v10_bench", bytes);
        return bytes.size();
    });
    // 4. GJB decode (includes checksum, section parse, module verification).
    measure("gjb_decode", 200, [&]() -> size_t {
        gjgjb::GjbImage img;
        gjgjb::gjbDecode(baseGjb, img);
        return img.mod.code.size();
    });
    // 5. Load-verified + VM run from a decoded image.
    measure("gjb_vm_run", 200, [&]() -> size_t {
        std::string dec, err;
        gjgjb::execImage(baseImg, dec, err);
        return dec.size();
    });
    // 6. End-to-end GJB loadAny (sniffer/loader) + VM run.
    measure("loadany_vm_run", 200, [&]() -> size_t {
        gjgjb::GjbImage img;
        gjgjb::loadAny(baseGjb, img);
        std::string dec, err;
        gjgjb::execImage(img, dec, err);
        return dec.size();
    });

    std::ostringstream csv;
    csv << "case,iters,best_ns_per_op,median_ns_per_op\n";
    for (const auto &r : rows)
        csv << r.name << "," << r.iters << "," << r.bestNs << "," << r.medNs << "\n";
    std::ofstream cf(csvPath, std::ios::binary);
    if (!cf) { std::cerr << "bench: cannot write " << csvPath << "\n"; return 2; }
    cf << csv.str();
    cf.close();

    std::ostringstream js;
    js << "{\n"
       << "  \"bench\": \"gj_v10_pipeline\",\n"
       << "  \"platform\": \"" << platformName() << "\",\n"
       << "  \"compiler\": \"GCC " << __VERSION__ << "\",\n"
       << "  \"cxx\": " << (long long)__cplusplus << ",\n"
       << "  \"unit\": \"ns_per_op\",\n"
       << "  \"batches\": 5,\n"
       << "  \"source\": \"examples/mul_add.gj\",\n"
       << "  \"note\": \"raw latency ledger; no speedup claim\",\n"
       << "  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); i++) {
        const auto &r = rows[i];
        js << "    {\"case\": \"" << r.name << "\", \"iters\": " << r.iters
           << ", \"best_ns_per_op\": " << r.bestNs
           << ", \"median_ns_per_op\": " << r.medNs << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    std::ofstream jf(jsonPath, std::ios::binary);
    if (!jf) { std::cerr << "bench: cannot write " << jsonPath << "\n"; return 2; }
    jf << js.str();

    std::cout << "# gj_v10_bench platform=" << platformName()
              << " compiler=GCC " << __VERSION__ << " batches=5\n";
    std::cout << csv.str();
    std::cout << "GJ_V10_BENCH_DONE rows=" << rows.size() << " sink=" << (unsigned long long)sink << "\n";
    return 0;
}