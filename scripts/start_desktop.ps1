# Start the desktop app with the conda environment's Python and Node.js (Windows).
Set-Location (Join-Path $PSScriptRoot "..\desktop")
$EnvName = if ($env:BNQA_CONDA_ENV) { $env:BNQA_CONDA_ENV } else { "bnqa" }
$Prefix = (conda run -n $EnvName python -c "import sys; print(sys.prefix)").Trim()
$env:BNQA_PYTHON = Join-Path $Prefix "python.exe"
if (-not (Test-Path node_modules)) { conda run -n $EnvName --no-capture-output npm install }
conda run -n $EnvName --no-capture-output npm start -- @args
