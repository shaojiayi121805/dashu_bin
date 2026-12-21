#!/usr/bin/env python3
"""Isolated-install acceptance for the GJ v1.0 package.

Runs the packaged compiler against all five examples, verifies golden results
for compile+run and --run-gjb, exercises CLI error codes, and optionally
compiles/runs the packaged headers with tools/header_smoke.cpp.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

GOLDEN = {
    "mul_add": "1097393689176954732318930041160754458164008230452999588477363",
    "sub_chain": "123456787",
    "powmod_builtin": "688423210",
    "function_calls": "152415787532388367501905199875019051902",
    "rsa_like": "78167350794855861796154949602490019989672064825500128180802666878635096222757",
}


def run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def result_of(out: str):
    for line in out.splitlines():
        if line.startswith("result="):
            return line.split("=", 1)[1].strip()
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--cxx", default="")
    args = ap.parse_args()
    prefix = Path(args.prefix).resolve()
    gjc = prefix / "bin" / ("gjc.exe" if sys.platform == "win32" else "gjc")
    if not gjc.is_file():
        # fall back to the other name for cross-checked layouts
        for cand in (prefix / "bin" / "gjc", prefix / "bin" / "gjc.exe"):
            if cand.is_file():
                gjc = cand
                break
    if not gjc.is_file():
        print(f"INSTALL_SMOKE FAIL missing binary under {prefix / 'bin'}")
        return 2
    checks = 0

    r = run([str(gjc), "--version"])
    checks += 1
    if r.returncode != 0 or "gjc v1.0" not in r.stdout:
        print("INSTALL_SMOKE FAIL version:", r.stdout)
        return 1

    with tempfile.TemporaryDirectory(prefix="gj_install_smoke_") as td:
        tmp = Path(td)
        out_dir = tmp / "out"
        for name, golden in sorted(GOLDEN.items()):
            ex = prefix / "examples" / f"{name}.gj"
            checks += 1
            if not ex.is_file():
                print(f"INSTALL_SMOKE FAIL missing example {ex}")
                return 1
            r = run([str(gjc), str(ex), "--out-dir", str(out_dir), "--run"])
            if r.returncode != 0 or result_of(r.stdout) != golden:
                print(f"INSTALL_SMOKE FAIL {name} compile+run rc={r.returncode} out={r.stdout}")
                return 1
            for suffix in (".out.gjir", ".out.isas", ".out.isab", ".gjb", ".report.txt"):
                checks += 1
                if not (out_dir / f"{name}{suffix}").is_file():
                    print(f"INSTALL_SMOKE FAIL {name} missing {suffix}")
                    return 1
            r = run([str(gjc), "--run-gjb", str(out_dir / f"{name}.gjb")])
            checks += 1
            if r.returncode != 0 or result_of(r.stdout) != golden:
                print(f"INSTALL_SMOKE FAIL {name} --run-gjb rc={r.returncode} out={r.stdout}")
                return 1

        # Negative CLI behavior through the installed binary.
        bad_parse = tmp / "bad_parse.gj"
        bad_parse.write_text(
            "module bad;\nfn main() -> bigint {\n  if (1) { return 1; }\n  return 0;\n}\n",
            encoding="utf-8")
        r = run([str(gjc), str(bad_parse), "--out-dir", str(tmp / "o1")])
        checks += 1
        if r.returncode != 2:
            print(f"INSTALL_SMOKE FAIL parse exit={r.returncode} out={r.stdout}")
            return 1
        r = run([str(gjc), str(tmp / "missing_nope.gj"), "--out-dir", str(tmp / "o2")])
        checks += 1
        if r.returncode != 6:
            print(f"INSTALL_SMOKE FAIL io exit={r.returncode} out={r.stdout}")
            return 1
        trunc = tmp / "trunc.gjb"
        trunc.write_bytes(b"GJB1" + b"\x00" * 10)
        r = run([str(gjc), "--run-gjb", str(trunc)])
        checks += 1
        if r.returncode != 8 or "error[" not in r.stdout:
            print(f"INSTALL_SMOKE FAIL bad gjb exit={r.returncode} out={r.stdout}")
            return 1

        if args.cxx:
            hs = prefix / "tools" / "header_smoke.cpp"
            exe = tmp / ("header_smoke.exe" if sys.platform == "win32" else "header_smoke")
            r = run([args.cxx, "-O2", "-std=c++17", "-I", str(prefix / "include"), str(hs), "-o", str(exe)])
            checks += 1
            if r.returncode != 0:
                print(f"INSTALL_SMOKE FAIL header compile rc={r.returncode}\n{r.stdout}")
                return 1
            r = run([str(exe)])
            checks += 1
            if r.returncode != 0:
                print(f"INSTALL_SMOKE FAIL header run rc={r.returncode}\n{r.stdout}")
                return 1

    print(f"INSTALL_SMOKE OK checks={checks} examples=5 prefix={prefix.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())