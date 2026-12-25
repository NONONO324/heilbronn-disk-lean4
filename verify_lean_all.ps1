<#
.SYNOPSIS
    Verify all Lean 4 Heilbronn Unit Disk certificates in lean_certs/ using the local Lean 4 kernel,
    including strict `#print axioms` verification (zero sorry, zero native_decide, [propext] only).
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

$utf8NoBom = New-Object System.Text.UTF8Encoding $false
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("heilbronn_lean_audit_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

$totalSw = [System.Diagnostics.Stopwatch]::StartNew()
$failed = 0

try {
    foreach ($f in $files) {
        $ns = $f.BaseName
        $src = [System.IO.File]::ReadAllText($f.FullName, [System.Text.Encoding]::UTF8)
        $auditText = $src + "`n" + @"
#print axioms $ns.pts_length
#print axioms $ns.check_disk_ok
#print axioms $ns.check_triples_ok
#print axioms $ns.all_points_in_unit_disk
#print axioms $ns.all_triangles_lower_bound
"@
        $tmpFile = Join-Path $tmpDir $f.Name
        [System.IO.File]::WriteAllText($tmpFile, $auditText, $utf8NoBom)

        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $outLines = & $leanExe $tmpFile 2>&1
        $rc = $LASTEXITCODE
        $sw.Stop()

        $outText = ($outLines | ForEach-Object { $_.ToString() }) -join "`n"
        $requiredThms = @(
            "$ns.pts_length",
            "$ns.check_disk_ok",
            "$ns.check_triples_ok",
            "$ns.all_points_in_unit_disk",
            "$ns.all_triangles_lower_bound"
        )

        $axiomOk = $true
        foreach ($thm in $requiredThms) {
            $nonePattern = "'" + [regex]::Escape($thm) + "' does not depend on any axioms"
            $propextPattern = "'" + [regex]::Escape($thm) + "' depends on axioms: \[propext\]"
            if (-not ($outText -match $nonePattern -or $outText -match $propextPattern)) {
                $axiomOk = $false
            }
        }
        if ($outText -match "sorryAx|Lean\.ofReduceBool|Lean\.trustCompiler|Classical\.choice|Quot\.sound") {
            $axiomOk = $false
        }

        if ($rc -ne 0 -or -not $axiomOk) {
            Write-Host ("FAIL | {0,-24} | exit={1} | axioms_ok={2} | {3:N2}s" -f $f.Name, $rc, $axiomOk, $sw.Elapsed.TotalSeconds) -ForegroundColor Red
            Write-Host $outText
            $failed++
        } else {
            Write-Host ("PASS | {0,-24} | exit=0 | axioms=[propext] | {1:N2}s" -f $f.Name, $sw.Elapsed.TotalSeconds) -ForegroundColor Green
        }
    }
} finally {
    if (Test-Path $tmpDir) {
        Remove-Item -Recurse -Force $tmpDir
    }
}

$totalSw.Stop()
Write-Host ("`nVerified {0} certificates with strict axiom audit in {1:N2}s (failed={2})." -f $files.Count, $totalSw.Elapsed.TotalSeconds, $failed)
if ($failed -gt 0) { exit 1 }
