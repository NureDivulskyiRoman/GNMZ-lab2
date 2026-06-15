param(
    [string]$PythonExe = "",
    [switch]$InstallCuda
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

function Find-Python311 {
    param([string]$ExplicitPath)

    if ($ExplicitPath) {
        if (-not (Test-Path -LiteralPath $ExplicitPath)) {
            throw "Python executable not found: $ExplicitPath"
        }
        return @{ Command = $ExplicitPath; Prefix = @() }
    }

    $known = @(
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "C:\Python311\python.exe"
    )
    foreach ($candidate in $known) {
        if (Test-Path -LiteralPath $candidate) {
            return @{ Command = $candidate; Prefix = @() }
        }
    }

    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.11 -c "import sys; print(sys.executable)" *> $null
        if ($LASTEXITCODE -eq 0) {
            return @{ Command = "py"; Prefix = @("-3.11") }
        }
    }

    throw "Python 3.11 x64 was not found. Install it from https://www.python.org/downloads/ and run this script again."
}

$Python = Find-Python311 -ExplicitPath $PythonExe

function Invoke-BasePython {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Arguments)
    & $Python.Command @($Python.Prefix) @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE"
    }
}

function Get-PythonVersion {
    param(
        [string]$Command,
        [string[]]$Prefix = @()
    )

    try {
        $version = & $Command @Prefix -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
        if ($LASTEXITCODE -ne 0) {
            return $null
        }
        return ($version | Select-Object -Last 1).Trim()
    }
    catch {
        return $null
    }
}

$BaseVersion = Get-PythonVersion -Command $Python.Command -Prefix $Python.Prefix
if ($BaseVersion -ne "3.11") {
    throw "Selected Python must be 3.11, detected: $BaseVersion"
}

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (Test-Path -LiteralPath $VenvPython) {
    $VenvVersion = Get-PythonVersion -Command $VenvPython
    if ($VenvVersion -ne "3.11") {
        $suffix = if ($VenvVersion) { "python$($VenvVersion.Replace('.', ''))" } else { "broken" }
        $backupName = ".venv_${suffix}_" + (Get-Date -Format "yyyyMMdd_HHmmss")
        $venvPath = (Resolve-Path -LiteralPath ".venv").Path
        $backupPath = Join-Path $ProjectRoot $backupName
        $resolvedRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path.TrimEnd("\")

        if (-not $venvPath.StartsWith("$resolvedRoot\", [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to move virtual environment outside project: $venvPath"
        }
        if (-not $backupPath.StartsWith("$resolvedRoot\", [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to create backup outside project: $backupPath"
        }

        $displayVersion = if ($VenvVersion) { $VenvVersion } else { "unknown" }
        Write-Host "Existing .venv uses Python $displayVersion."
        Write-Host "Moving it to $backupName"
        Move-Item -LiteralPath $venvPath -Destination $backupPath
    }
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host "Creating Python 3.11 virtual environment..."
    Invoke-BasePython -Arguments @("-m", "venv", ".venv")
}

Write-Host "Installing dependencies..."
& $VenvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

$HasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$TorchCuda = $null
try {
    $TorchCuda = & $VenvPython -c "import torch; print(torch.version.cuda or '')" 2>$null
    if ($LASTEXITCODE -ne 0) {
        $TorchCuda = $null
    }
}
catch {
    $TorchCuda = $null
}

if ($HasNvidia -and -not $TorchCuda -and $InstallCuda) {
    Write-Host "NVIDIA GPU detected. Installing the official PyTorch CUDA 12.6 build (about 2.6 GB)..."
    & $VenvPython -m pip install --upgrade `
        torch==2.11.0 torchvision==0.26.0 setuptools==81.0.0 `
        --index-url https://download.pytorch.org/whl/cu126
    if ($LASTEXITCODE -ne 0) { throw "PyTorch CUDA installation failed" }
}
elseif ($HasNvidia -and -not $TorchCuda) {
    Write-Host "NVIDIA GPU detected, but the installed PyTorch build is CPU-only."
    Write-Host "The project remains usable for validation and CPU inference."
    Write-Host "Optional CUDA install (about 2.6 GB):"
    Write-Host "  .\scripts\setup_windows.ps1 -InstallCuda"
}

& $VenvPython -m pip install -e .
if ($LASTEXITCODE -ne 0) { throw "dependency installation failed" }

Write-Host ""
Write-Host "Setup completed."
Write-Host "Next commands:"
Write-Host "  .\scripts\run.ps1 doctor"
Write-Host "  .\scripts\run.ps1 validate-data --preview"
