# Optional helper for using separate analysis and inference interpreters.
# Supply absolute interpreter paths in PHASE1_CPU and PHASE1_GPU when needed.
$cpu = if ($env:PHASE1_CPU) { $env:PHASE1_CPU } else { (Get-Command python -CommandType Application | Select-Object -First 1).Source }
$gpu = if ($env:PHASE1_GPU) { $env:PHASE1_GPU } else { $cpu }
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot "cache/mpl"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
foreach ($folder in "logs","cache/mpl","figures","artifacts","reports") {
    New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot $folder) | Out-Null
}
