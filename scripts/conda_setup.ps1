# Create or update the conda environment for Bangla-English QA Lab (Windows).
# Run from "Miniforge Prompt" / "Anaconda PowerShell Prompt", or any PowerShell after `conda init powershell`.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\conda_setup.ps1 [-Profile cpu|cuda|demo] [-Name bnqa]
param([ValidateSet("cpu", "cuda", "demo")][string]$Profile = "cpu", [string]$Name = "")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not $Name) { $Name = if ($Profile -eq "demo") { "bnqa-demo" } else { "bnqa" } }
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
  throw "conda not found. Install Miniforge (https://conda-forge.org/download/) and use the Miniforge Prompt."
}
$File = "conda\environment-$Profile.yml"
$Existing = (conda env list) | ForEach-Object { ($_ -split '\s+')[0] }
if ($Existing -contains $Name) {
  Write-Host "Updating existing environment '$Name' from $File"
  conda env update -n $Name -f $File --prune
} else {
  Write-Host "Creating environment '$Name' from $File"
  conda env create -n $Name -f $File
}
if ($LASTEXITCODE -ne 0) { throw "conda environment creation failed" }
if ($Profile -ne "demo") {
  conda run -n $Name --no-capture-output python -m pip check
  if ($LASTEXITCODE -ne 0) { throw "Dependency compatibility check failed" }
}
conda run -n $Name --no-capture-output python -m bnqa.cli doctor
conda run -n $Name python -m pip freeze | Out-File -Encoding utf8 "installed-environment-$Name.txt"
conda env export -n $Name --no-builds | Out-File -Encoding utf8 "conda\environment-$Name.lock.yml"
Write-Host ""
Write-Host "Setup complete. Next:"
Write-Host "  conda activate $Name"
Write-Host ("  python -m bnqa.cli serve" + $(if ($Profile -eq "demo") { " --demo" } else { "" }))
