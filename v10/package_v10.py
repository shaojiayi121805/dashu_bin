#!/usr/bin/env python3
"""Build a portable GJ v1.0 (GJ-DSL/GJB) distribution zip.

Usage:
  python package_v10.py --platform win|linux --gjc <built gjc binary> --out <zip>
                        [--docs-dir <dir>] [--version 1.0.0]
"""
import argparse
import hashlib
import os
import sys
import zipfile
from pathlib import Path

INCLUDE_TREE = [
    ("dashu_bin.h", "include/dashu_bin.h"),
    ("asm/gj_asm.h", "include/asm/gj_asm.h"),
    ("isa/gj_isa.h", "include/isa/gj_isa.h"),
    ("jit/gj_jit.h", "include/jit/gj_jit.h"),
    ("ir/gj_ir.h", "include/ir/gj_ir.h"),
    ("v10/gj_dsl.h", "include/v10/gj_dsl.h"),
    ("v10/gj_gjb.h", "include/v10/gj_gjb.h"),
]

README = """# GJ v1.0 (GJ-DSL 1.0 / GJB 1.0 / GJ-ISA 0.2 compatible)

This package contains the GJ-DSL v1.0 command-line compiler and the GJB v1.0
loader/runner, plus self-contained headers, five example programs, and the
v1.0 specifications.

## Contents

- `bin/gjc` (or `bin/gjc.exe`): compiler and `.gjb` runner
- `include/`: headers needed to embed the DSL front end and GJB loader
- `examples/`: five GJ-DSL programs (straight-line non-Turing-complete subset)
- `docs/`: DSL and GJB/ABI specifications
- `tools/smoke_install.py`: isolated-install acceptance script
- `tools/header_smoke.cpp`: packaged-header compile/run sample

## Quick start

```
bin/gjc --version
bin/gjc examples/mul_add.gj --out-dir out --run
bin/gjc --run-gjb out/mul_add.gjb
```

With no `--emit-*` option, one invocation writes:

- `out/<name>.out.gjir` (GJ-IR text)
- `out/<name>.out.isas` and `out/<name>.out.isab` (GJ-ISA asm and hex bytecode)
- `out/<name>.gjb` (GJB 1.0 binary container with CRC-32)
- `out/<name>.report.txt` (passes, lowering notes, format summary)

## Install acceptance

Extract the archive to a prefix, then run:

```
python3 tools/smoke_install.py --prefix <extracted>/gj-1.0.0 --cxx g++
```

`--cxx` is optional; when given, the packaged headers are compiled and run.
On POSIX systems make `bin/gjc` executable if the extraction tool dropped the
executable bit (`chmod +x bin/gjc`).

## Compatibility and limits

- GJB 1.0 instructions use GJ-ISA v0.2 encoding; the v1.0 loader accepts both
  GJB1 (1.0) and legacy GJ02 (v0.2) envelopes. The v0.2 loader rejects GJB1
  and newer GJ02 versions with error code 21.
- GJ-DSL v1.0 is a non-Turing-complete straight-line subset: `bigint` only,
  `let` / `return` / non-recursive functions, decimal literals, `+ - *`,
  unary `-`, and builtins `add`, `sub`, `mul`, `powmod`. There is no control
  flow, no loops, no recursion, and no `/`.
- Helper calls are statically inlined into the single-block `@main` entry.
- Only little-endian hosts are covered by tests; big-endian is not supported
  by the container spec (endian marker must be 1).
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", choices=["win", "linux"], required=True)
    ap.add_argument("--gjc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs-dir", default="")
    ap.add_argument("--version", default="1.0.0")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    root = here.parent
    gjc_path = Path(args.gjc)
    if not gjc_path.is_file():
        print(f"PACKAGE_FAIL missing gjc binary: {gjc_path}", file=sys.stderr)
        return 2

    top = f"gj-{args.version}"
    files = []  # (arcname, bytes, executable)

    bin_name = "gjc.exe" if args.platform == "win" else "gjc"
    files.append((f"{top}/bin/{bin_name}", gjc_path.read_bytes(), True))
    files.append((f"{top}/VERSION",
                  (f"gjc v{args.version}\\n"
                   f"platform={args.platform}\\n"
                   "dsl=1.0 gjb=1.0 isa=0.2\\n").encode("utf-8"), False))
    files.append((f"{top}/README.md", README.encode("utf-8"), False))

    for src_rel, dst_rel in INCLUDE_TREE:
        p = root / src_rel
        if not p.is_file():
            print(f"PACKAGE_FAIL missing header: {p}", file=sys.stderr)
            return 2
        files.append((f"{top}/{dst_rel}", p.read_bytes(), False))

    for p in sorted((here / "examples").glob("*.gj")):
        files.append((f"{top}/examples/{p.name}", p.read_bytes(), False))
    for name in ("smoke_install.py", "header_smoke.cpp"):
        p = here / name
        if not p.is_file():
            print(f"PACKAGE_FAIL missing tool file: {p}", file=sys.stderr)
            return 2
        files.append((f"{top}/tools/{name}", p.read_bytes(), name.endswith(".py")))

    if args.docs_dir:
        dd = Path(args.docs_dir)
        if not dd.is_dir():
            print(f"PACKAGE_FAIL missing docs dir: {dd}", file=sys.stderr)
            return 2
        docs = sorted(p for p in dd.glob("*.md") if "v1.0" in p.name)
        if not docs:
            print(f"PACKAGE_FAIL no v1.0 docs in {dd}", file=sys.stderr)
            return 2
        for p in docs:
            files.append((f"{top}/docs/{p.name}", p.read_bytes(), False))

    files.sort(key=lambda x: x[0])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname, data, is_exec in files:
            zi = zipfile.ZipInfo(arcname, date_time=(2026, 12, 21, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3  # Unix attributes so chmod bits survive unzip
            zi.external_attr = ((0o100755 if is_exec else 0o100644) << 16)
            zf.writestr(zi, data)

    data = out.read_bytes()
    print(f"PACKAGE_OK platform={args.platform} version={args.version} files={len(files)} "
          f"size={len(data)} sha256={sha256_bytes(data)} out={out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())