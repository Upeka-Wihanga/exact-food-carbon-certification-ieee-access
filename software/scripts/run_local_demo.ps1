param(
    [string] $Python,
    [string] $InputFile,
    [ValidateSet('uniform', 'learned')][string] $Prior = 'uniform',
    [ValidateSet('screened', 'exact')][string] $Scorer = 'screened',
    [switch] $Headless
)

$ErrorActionPreference = 'Stop'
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
    if ($Headless) {
        $arguments += '--headless'
    } else {
        & $Python -E -c 'import tkinter; tkinter.Tcl()' 2>$null
        if ($LASTEXITCODE -ne 0) {
            $install = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Programs/Python'
            foreach ($candidate in Get-ChildItem -LiteralPath $install -Directory -ErrorAction SilentlyContinue) {
                $tcl = Join-Path $candidate.FullName 'tcl/tcl8.6'
                $tk = Join-Path $candidate.FullName 'tcl/tk8.6'
                if ((Test-Path -LiteralPath (Join-Path $tcl 'init.tcl')) -and
                    (Test-Path -LiteralPath (Join-Path $tk 'tk.tcl'))) {
                    $env:TCL_LIBRARY = $tcl
                    $env:TK_LIBRARY = $tk
                    break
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
