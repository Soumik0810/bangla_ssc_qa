# Start the web app inside the conda environment (default name: bnqa; override with $env:BNQA_CONDA_ENV).
Set-Location (Join-Path $PSScriptRoot "..")
$EnvName = if ($env:BNQA_CONDA_ENV) { $env:BNQA_CONDA_ENV } else { "bnqa" }
conda run -n $EnvName --no-capture-output python -m bnqa.cli serve @args
