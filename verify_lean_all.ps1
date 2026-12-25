<#
.SYNOPSIS
    Verify all 17 Lean 4 Heilbronn Unit Disk certificates (n=14..30) in lean_certs/ using the local Lean 4 kernel,
    with manifest enforcement, strict literal S/B/pts checks (preventing expression tampering such as B := X/X),
    static source screening, Lean-checked literal equality assertions, and exact whole-output `#print axioms` verification.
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
$expectedNs = 14..30
$expectedNames = @($expectedNs | ForEach-Object { "HeilbronnDiskN$_.lean" })
$actualFiles = @(Get-ChildItem -LiteralPath $certDir -Filter "*.lean" -File | Sort-Object Name)
$actualNames = @($actualFiles | ForEach-Object { $_.Name })

$expectedSorted = @($expectedNames | Sort-Object)
if ($actualNames.Count -ne $expectedSorted.Count -or (Compare-Object $expectedSorted $actualNames)) {
    Write-Error ("Certificate manifest mismatch in {0}. Expected exactly HeilbronnDiskN14.lean..HeilbronnDiskN30.lean (17 files); found {1} file(s)." -f $certDir, $actualNames.Count)
    exit 1
}

$utf8NoBom = New-Object System.Text.UTF8Encoding $false
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("heilbronn_lean_audit_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

$totalSw = [System.Diagnostics.Stopwatch]::StartNew()
$failed = 0

try {
    foreach ($n in $expectedNs) {
        $fname = "HeilbronnDiskN$n.lean"
        $fPath = Join-Path $certDir $fname
        $ns = "HeilbronnDiskN$n"
        $src = [System.IO.File]::ReadAllText($fPath, [System.Text.Encoding]::UTF8)

        # Static source screening (outside comments)
        $noBlock = [regex]::Replace($src, "/-.*?-/", "", [System.Text.RegularExpressions.RegexOptions]::Singleline)
        $noComments = [regex]::Replace($noBlock, "--[^\r\n]*", "")
        if ($noComments -match "(^|[^A-Za-z0-9_])(sorry|axiom|native_decide|unsafe|partial|extern|implemented_by)([^A-Za-z0-9_]|$)" -or $noComments -match "#(eval|print|check|reduce)([^A-Za-z0-9_]|$)") {
            Write-Host ("FAIL | {0,-24} | forbidden keyword or command in source" -f $fname) -ForegroundColor Red
            $failed++
            continue
        }

        # Strict literal header check (rejects expression tampering such as `def B : Nat := X / X`)
        $hdrMatch = [regex]::Match(
            $noComments,
            "^\s*namespace\s+" + [regex]::Escape($ns) + "\s+" +
            "def\s+S\s*:\s*Int\s*:=\s*(1000000000000)\s+" +
            "def\s+S2\s*:\s*Int\s*:=\s*S\s*\*\s*S\s+" +
            "def\s+B\s*:\s*Nat\s*:=\s*(\d+)\s+" +
            "def\s+pts\s*:\s*List\s*\(Int\s*×\s*Int\)\s*:=\s*\[",
            [System.Text.RegularExpressions.RegexOptions]::Singleline
        )
        if (-not $hdrMatch.Success) {
            Write-Host ("FAIL | {0,-24} | non-canonical or non-literal S/S2/B header" -f $fname) -ForegroundColor Red
            $failed++
            continue
        }
        $bLit = $hdrMatch.Groups[2].Value
        if ($bLit -eq "0") {
            Write-Host ("FAIL | {0,-24} | B must be positive" -f $fname) -ForegroundColor Red
            $failed++
            continue
        }

        $auditText = $src + "`n" + @"
example : $ns.S = 1000000000000 := by decide
example : $ns.S2 = 1000000000000000000000000 := by decide
example : $ns.B = $bLit := by decide
example : 0 < $ns.B := by decide
#print axioms $ns.pts_length
#print axioms $ns.check_disk_ok
#print axioms $ns.check_triples_ok
#print axioms $ns.all_points_in_unit_disk
#print axioms $ns.all_triangles_lower_bound
"@
        $tmpFile = Join-Path $tmpDir $fname
        [System.IO.File]::WriteAllText($tmpFile, $auditText, $utf8NoBom)

        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $rawOut = & $leanExe $tmpFile 2>&1
        $rc = $LASTEXITCODE
        $sw.Stop()

        $lines = @(
            $rawOut |
            ForEach-Object { $_.ToString().Replace("`r", "").Trim() } |
            Where-Object { $_ -ne "" }
        )

        # Require EXACTLY the 5 expected `#print axioms` lines and nothing else (no extra diagnostics/spoofing)
        $exactOk = ($rc -eq 0) -and ($lines.Count -eq 5)
        if ($exactOk) {
            $e0 = "'$ns.pts_length' does not depend on any axioms"
            $e1 = "'$ns.check_disk_ok' does not depend on any axioms"
            $e2 = "'$ns.check_triples_ok' does not depend on any axioms"
            $e3a = "'$ns.all_points_in_unit_disk' depends on axioms: [propext]"
            $e3b = "'$ns.all_points_in_unit_disk' does not depend on any axioms"
            $e4a = "'$ns.all_triangles_lower_bound' depends on axioms: [propext]"
            $e4b = "'$ns.all_triangles_lower_bound' does not depend on any axioms"

            $exactOk = (
                ($lines[0] -eq $e0) -and
                ($lines[1] -eq $e1) -and
                ($lines[2] -eq $e2) -and
                (($lines[3] -eq $e3a) -or ($lines[3] -eq $e3b)) -and
                (($lines[4] -eq $e4a) -or ($lines[4] -eq $e4b))
            )
        }

        if (-not $exactOk) {
            Write-Host ("FAIL | {0,-24} | exit={1} | lines={2} | {3:N2}s" -f $fname, $rc, $lines.Count, $sw.Elapsed.TotalSeconds) -ForegroundColor Red
            $lines | ForEach-Object { Write-Host "  $_" }
            $failed++
        } else {
            Write-Host ("PASS | {0,-24} | exit=0 | axioms=[propext] | {1:N2}s" -f $fname, $sw.Elapsed.TotalSeconds) -ForegroundColor Green
        }
    }
} finally {
    if (Test-Path $tmpDir) {
        Remove-Item -Recurse -Force $tmpDir
    }
}

$totalSw.Stop()
Write-Host ("`nVerified {0} certificates with strict manifest, literal B/S check & exact axiom audit in {1:N2}s (failed={2})." -f $expectedNs.Count, $totalSw.Elapsed.TotalSeconds, $failed)
if ($failed -gt 0) { exit 1 }
