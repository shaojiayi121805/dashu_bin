# Rebuild + run all hardware-model tests on Windows (g++ in PATH).
$ErrorActionPreference = 'Stop'
$gpp = (Get-Command g++ -ErrorAction Stop).Source
Set-Location $PSScriptRoot
foreach ($t in @('hw_sim_test','riscv_ext_sim_test','hw02_cycle_sim_test','hw02_cycle_test','riscv_perf')) {
    & $gpp -std=c++17 -O2 "$t.cpp" -o "$t.exe"
    if ($LASTEXITCODE -ne 0) { throw "build failed: $t.cpp" }
}
& .\hw_sim_test.exe
if ($LASTEXITCODE -ne 0) { throw 'hw_sim_test failed' }
& .\riscv_ext_sim_test.exe
if ($LASTEXITCODE -ne 0) { throw 'riscv_ext_sim_test failed' }
& .\hw02_cycle_test.exe
if ($LASTEXITCODE -ne 0) { throw 'hw02_cycle_test failed' }
& .\hw02_cycle_sim_test.exe
if ($LASTEXITCODE -ne 0) { throw 'hw02_cycle_sim_test failed' }
$elfsReady = $true
foreach ($k in @('mac','addc','mul64')) {
    foreach ($v in @('base','gj')) {
        if (-not (Test-Path -LiteralPath "riscv_bin\${k}_${v}.elf")) { $elfsReady = $false }
    }
}
if ($elfsReady) {
    foreach ($k in @('mac','addc','mul64')) {
        & .\riscv_perf.exe "riscv_bin\${k}_base.elf" "riscv_bin\${k}_gj.elf" $k 50
        if ($LASTEXITCODE -ne 0) { throw "riscv_perf $k failed" }
    }
} else {
    Write-Output 'HW_TESTS_DONE (riscv_perf skipped: run hw/build_riscv_bench.sh on a host with RISC-V GNU toolchain first; RTL simulation: run hw/rtl/gj_mfma2_pipe_tb.v with iverilog)'
    exit 0
}
Write-Output 'HW_TESTS_DONE (RTL simulation: run hw/rtl/gj_mfma2_pipe_tb.v on a host with iverilog; ELF rebuild: hw/build_riscv_bench.sh on RISC-V GNU toolchain)'