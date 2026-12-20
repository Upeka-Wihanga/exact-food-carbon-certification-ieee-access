param(
    [string] $Python,
    [string] $InputFile,
    [ValidateSet('uniform', 'learned')][string] $Prior = 'uniform',
    [ValidateSet('screened', 'exact')][string] $Scorer = 'screened',
    [switch] $Headless,
    [switch] $ExportEvidence,
    [string] $VerifyEvidence
)

$ErrorActionPreference = 'Stop'
if ($ExportEvidence -and $VerifyEvidence) { throw 'ExportEvidence and VerifyEvidence are mutually exclusive.' }
if ($VerifyEvidence) { $VerifyEvidence = (Resolve-Path -LiteralPath $VerifyEvidence).Path }
$project = Split-Path -Parent $PSScriptRoot
$oldTcl = $env:TCL_LIBRARY
$oldTk = $env:TK_LIBRARY
Push-Location -LiteralPath $project
try {
    if (-not $Python) {
        $candidates = @('.venv/Scripts/python.exe', '.cache/clean-local-demo/.venv/Scripts/python.exe')
        foreach ($candidate in $candidates) {
            if (Test-Path -LiteralPath $candidate) {
                & $candidate -E -c 'import numpy, scipy' 2>$null
                if ($LASTEXITCODE -eq 0) {
                    $Python = $candidate
                    break
                }
            }
        }
        if (-not $Python) {
            throw 'Set -Python to a Python 3.12 environment with requirements-windows.lock installed.'
        }
    }
    $arguments = @('-E', '-m', 'app', '--prior', $Prior, '--scorer', $Scorer)
    if ($InputFile) { $arguments += @('--input', $InputFile) }
    if ($VerifyEvidence) {
        $arguments += @('--verify-evidence', $VerifyEvidence)
    } elseif ($ExportEvidence) {
        $arguments += '--export-evidence'
    } elseif ($Headless) {
        $arguments += '--headless'
    } else {
        & $Python -E -c 'import tkinter; tkinter.Tcl()' 2>$null
        if ($LASTEXITCODE -ne 0) {
            $prefix = & $Python -E -c 'import sys; print(sys.prefix)'
            $install = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Programs/Python'
            $libraries = @((Join-Path $prefix 'tcl'))
            $libraries += @(Get-ChildItem -LiteralPath $install -Directory -ErrorAction SilentlyContinue |
                ForEach-Object { Join-Path $_.FullName 'tcl' })
            foreach ($candidate in $libraries) {
                $tcl = Join-Path $candidate 'tcl8.6'
                $tk = Join-Path $candidate 'tk8.6'
                if ((Test-Path -LiteralPath (Join-Path $tcl 'init.tcl')) -and
                    (Test-Path -LiteralPath (Join-Path $tk 'tk.tcl'))) {
                    $env:TCL_LIBRARY = $tcl
                    $env:TK_LIBRARY = $tk
                    & $Python -E -c 'import tkinter; tkinter.Tcl()' 2>$null
                    if ($LASTEXITCODE -eq 0) { break }
                }
            }
        }
    }
    & $Python @arguments
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    $env:TCL_LIBRARY = $oldTcl
    $env:TK_LIBRARY = $oldTk
    Pop-Location
}
