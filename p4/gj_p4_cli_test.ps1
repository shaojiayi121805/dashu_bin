param(
    [string]$Gjr = (Join-Path $PSScriptRoot 'gjr.exe'),
    [string]$Examples = (Join-Path $PSScriptRoot 'examples'),
    [string]$WorkDir = (Join-Path ([IO.Path]::GetTempPath()) ("p4_cli_test_" + [Guid]::NewGuid().ToString('N')))
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $WorkDir)) {
    New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
}
$checks = 0
$fails = 0
function Check([bool]$Cond, [string]$Msg) {
    $script:checks++
    if (-not $Cond) {
        $script:fails++
        Write-Output ("FAIL: " + $Msg)
    }
}

function Invoke-Gjr([string[]]$ArgList, [string]$Name) {
    $psi = [Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $Gjr
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $p = [Diagnostics.Process]::Start($psi)
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    $timedOut = $false
    if (-not $p.WaitForExit(15000)) {
        $timedOut = $true
        try { $p.Kill($true) } catch { try { $p.Kill() } catch {} }
    }
    $out = $outTask.GetAwaiter().GetResult()
    $err = $errTask.GetAwaiter().GetResult()
    $code = if ($timedOut) { -999 } else { $p.ExitCode }
    [IO.File]::WriteAllText((Join-Path $WorkDir ($Name + '.out')), $out, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText((Join-Path $WorkDir ($Name + '.err')), $err, [Text.UTF8Encoding]::new($false))
    [pscustomobject]@{ Code = $code; Out = $out; Err = $err; TimedOut = $timedOut }
}

function Write-Fixture([string]$Name, [string]$Text) {
    $p = Join-Path $WorkDir $Name
    [IO.File]::WriteAllText($p, $Text, [Text.UTF8Encoding]::new($false))
    return $p
}

$param = Join-Path $Examples 'param_main.gj'
$paramCopy = Join-Path $WorkDir 'param_main.gj'
Copy-Item -LiteralPath $param -Destination $paramCopy -Force

# Nested parentheses fixtures.
foreach ($n in 2000, 2500, 5000) {
    $src = 'module Nest;' + "`n" + 'fn main() -> bigint { return ' + ('(' * $n) + '1' + (')' * $n) + '; }' + "`n"
    [void](Write-Fixture ("nest" + $n + ".gj") $src)
}

# 65536-parameter fixture (load must reject before any 16-bit truncation).
$sb = [Text.StringBuilder]::new()
[void]$sb.Append("module Many;`nfn f(")
for ($i = 0; $i -lt 65536; $i++) {
    if ($i -gt 0) { [void]$sb.Append(', ') }
    [void]$sb.Append('p').Append($i).Append(': bigint')
}
[void]$sb.Append(") -> bigint { return p0; }`nfn main() -> bigint { return 0; }`n")
$many = Write-Fixture 'many_65536.gj' $sb.ToString()

$edge = Write-Fixture 'powmod_edge.gj' ("module Edge;`nfn f(a: bigint, b: bigint, m: bigint) -> bigint { return powmod(a, b, m); }`nfn main() -> bigint { return 0; }`n")

# 1. Normal run.
$r = Invoke-Gjr @($paramCopy, '--arg', '1', '--arg', '2') 'normal'
Check ($r.Code -eq 0) "normal exit expected 0 got $($r.Code)"
Check ($r.Out -match 'engine=jit') 'normal uses jit engine'
Check ($r.Out -match 'result=19') 'normal param_main(1,2)=19'

# 2. Strict numeric option validation.
foreach ($bad in 'abc', '-1', '999999999999999999999999') {
    $tag = ($bad -replace '[^A-Za-z0-9]', '_')
    $r = Invoke-Gjr @($paramCopy, '--arg', '1', '--arg', '2', '--max-ops', $bad) ("maxops_" + $tag)
    Check ($r.Code -eq 1) "--max-ops $bad exit expected 1 got $($r.Code)"
    Check ($r.Err -match 'bad --max-ops') "--max-ops $bad reports usage error"
}
$r = Invoke-Gjr @($paramCopy, '--arg', '1', '--arg', '2', '--max-ops', '0') 'maxops_0'
Check ($r.Code -eq 0) '--max-ops 0 means unlimited and succeeds'

foreach ($bad in 'abc', '-1', '0', '10001', '999999999999999999999999') {
    $tag = ($bad -replace '[^A-Za-z0-9]', '_')
    $r = Invoke-Gjr @($paramCopy, '--arg', '1', '--arg', '2', '--bench', $bad) ("bench_bad_" + $tag)
    Check ($r.Code -eq 1) "--bench $bad exit expected 1 got $($r.Code)"
    Check ($r.Err -match 'bad --bench') "--bench $bad reports usage error"
}
$r = Invoke-Gjr @($paramCopy, '--arg', '1', '--arg', '2', '--bench', '1') 'bench_1'
Check ($r.Code -eq 0) '--bench 1 succeeds'
Check ($r.Out -match 'bench_n=1 args=1,2 call=main') 'bench output records n and args'
Check ($r.Out -match 'result=19') 'bench result=19'
$r = Invoke-Gjr @($paramCopy, '--arg', '1', '--arg', '2', '--bench', '10000') 'bench_10000'
Check ($r.Code -eq 0) '--bench 10000 upper bound accepted'
Check ($r.Out -match 'bench_n=10000 args=1,2') 'bench 10000 output records n/args'

# 3. Nesting depth: 2000 passes, 2500/5000 are DSL errors (exit 2), never crash.
$nest2000 = Join-Path $WorkDir 'nest2000.gj'
$r = Invoke-Gjr @($nest2000) 'nest2000'
Check ($r.Code -eq 0) "nest2000 exit expected 0 got $($r.Code)"
Check ($r.Out -match 'result=1') 'nest2000 result=1'
foreach ($n in 2500, 5000) {
    $r = Invoke-Gjr @((Join-Path $WorkDir ("nest" + $n + ".gj"))) ("nest" + $n)
    Check ($r.Code -eq 2) "nest$n exit expected 2 got $($r.Code)"
    Check ($r.Err -match 'nesting depth limit') "nest$n reports nesting depth error"
}

# 4. Parameter ceiling through CLI.
$r = Invoke-Gjr @($many) 'many_65536'
Check ($r.Code -eq 2) "many_65536 exit expected 2 got $($r.Code)"
Check ($r.Err -match 'too many parameters') 'many_65536 reports too many parameters'

# 5. JIT powmod error reason matches interpreter.
foreach ($m in @('0', '-5')) {
    $tag = if ($m -eq '0') { 'mod0' } else { 'modneg' }
    $j = Invoke-Gjr @($edge, '--call', 'f', '--arg', '2', '--arg', '3', '--arg', $m, '--mode=jit') ("pow_" + $tag + "_jit")
    $i = Invoke-Gjr @($edge, '--call', 'f', '--arg', '2', '--arg', '3', '--arg', $m, '--mode=interp') ("pow_" + $tag + "_interp")
    $needle = if ($m -eq '0') { 'modulus is zero' } else { 'negative modulus' }
    Check ($j.Code -eq 9 -and $j.Err -match $needle) "jit powmod $needle"
    Check ($i.Code -eq 9 -and $i.Err -match $needle) "interp powmod $needle"
    Check ($j.Err -eq $i.Err) "jit/interp powmod error text identical ($needle)"
}
$j = Invoke-Gjr @($edge, '--call', 'f', '--arg', '2', '--arg', '-1', '--arg', '5', '--mode=jit') 'pow_negexp_jit'
$i = Invoke-Gjr @($edge, '--call', 'f', '--arg', '2', '--arg', '-1', '--arg', '5', '--mode=interp') 'pow_negexp_interp'
Check ($j.Code -eq 9 -and $j.Err -match 'negative exponent') 'jit powmod negative exponent'
Check ($i.Code -eq 9 -and $i.Err -match 'negative exponent') 'interp powmod negative exponent'
Check ($j.Err -eq $i.Err) 'jit/interp negative exponent error text identical'

Write-Output ("P4 CLI tests: checks=$checks fails=$fails workdir=" + $WorkDir)
if ($fails -ne 0) { exit 1 }
exit 0