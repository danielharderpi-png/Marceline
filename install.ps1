<#
.SYNOPSIS
  One-command Windows installer for Marceline.
.PARAMETER Unsloth
  Install the optional NVIDIA CUDA Unsloth + QLoRA requirements in addition to the lightweight core.
#>
param(
    [switch]$Unsloth
)

$ErrorActionPreference = "Stop"

Write-Host "=== Marceline Windows Installer ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    Write-Host "Creating Python virtual environment (.venv)..."
    python -m venv .venv
}

$py = ".\.venv\Scripts\python.exe"
$pip = ".\.venv\Scripts\pip.exe"

Write-Host "Upgrading pip..."
& $py -m pip install --upgrade pip

if ($Unsloth) {
    Write-Host "Installing NVIDIA Unsloth + QLoRA stack (requirements-unsloth.txt)..."
    & $pip install -r requirements-unsloth.txt
} else {
    Write-Host "Installing lightweight core stack (requirements.txt, zero PyTorch required)..."
    & $pip install -r requirements.txt
}

Write-Host "Running Marceline hardware check and RAG bootstrap..."
& $py bootstrap.py

Write-Host "`nDone! Activate with .\.venv\Scripts\Activate.ps1 and run: python server.py" -ForegroundColor Green
