<#
.SYNOPSIS
    Verify all Lean 4 Heilbronn Unit Disk certificates in lean_certs/ using the local Lean 4 kernel.
#>
$ErrorActionPreference = "Stop"

$leanExe = Get-Command lean -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $leanExe) {
    $fallback = Join-Path $env:USERPROFILE ".elan\bin\lean.exe"
    if (Test-Path $fallback) {
        $leanExe = $fallback
    } else {
        Write-Error "Lean 4 not found. Install elan from https://lean-lang.org/lean4/doc/setup.html"
        exit 1
    }
}

Write-Host "Using Lean: $leanExe"
& $leanExe --version

$certDir = Join-Path $PSScriptRoot "lean_certs"
$files = Get-ChildItem -Path $certDir -Filter "*.lean" | Sort-Object { [int]([regex]::Match($_.BaseName, '\d+').Value) }

if ($files.Count -eq 0) {
    Write-Error "No .lean certificate files found in $certDir"
    exit 1
}

$totalSw = [System.Diagnostics.Stopwatch]::StartNew()
$failed = 0

foreach ($f in $files) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $leanExe $f.FullName
    $rc = $LASTEXITCODE
    $sw.Stop()
    if ($rc -ne 0) {
        Write-Host ("FAIL | {0,-24} | exit={1} | {2:N2}s" -f $f.Name, $rc, $sw.Elapsed.TotalSeconds) -ForegroundColor Red
        $failed++
    } else {
        Write-Host ("PASS | {0,-24} | exit=0 | {1:N2}s" -f $f.Name, $sw.Elapsed.TotalSeconds) -ForegroundColor Green
    }
}

$totalSw.Stop()
Write-Host ("`nVerified {0} certificates in {1:N2}s (failed={2})." -f $files.Count, $totalSw.Elapsed.TotalSeconds, $failed)
if ($failed -gt 0) { exit 1 }
