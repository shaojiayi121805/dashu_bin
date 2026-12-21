// Packaged-header compile/run smoke sample: includes only installed headers.
#include "v10/gj_dsl.h"
#include "v10/gj_gjb.h"
#include <iostream>

int main() {
    const std::string src =
        "module header_smoke;\n"
        "fn main() -> bigint {\n"
        "  let a: bigint = 6;\n"
        "  let b: bigint = 7;\n"
        "  return a * b;\n"
        "}\n";
    gjdsl::FrontendResult fr = gjdsl::compileToIR(src);
    gjir::LowerResult lr = gjir::lowerModule(fr.module, "main");
    if (!lr.ok) {
        std::cout << "header_smoke lower failed: " << lr.error << "\n";
        return 1;
    }
    std::vector<unsigned char> bytes;
    gjgjb::Status es = gjgjb::gjbEncode(lr.mod, "module=@header_smoke; compiler=header_smoke", bytes);
    if (!es.ok()) {
        std::cout << "header_smoke encode failed: " << es.code << " " << es.message << "\n";
        return 1;
    }
    gjgjb::GjbImage img;
    gjgjb::Status ds = gjgjb::gjbDecode(bytes, img);
    if (!ds.ok()) {
        std::cout << "header_smoke decode failed: " << ds.code << " " << ds.message << "\n";
        return 1;
    }
    std::string dec, err;
    gjgjb::Status rs = gjgjb::execImage(img, dec, err);
    if (!rs.ok() || dec != "42") {
        std::cout << "header_smoke result failed: " << dec << " / " << err << "\n";
        return 1;
    }
    std::cout << "HEADER_SMOKE OK result=42\n";
    return 0;
}