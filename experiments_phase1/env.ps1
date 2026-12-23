Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE="1"
$env:PYTHONUTF8="1"
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONNOUSERSITE="1"
$env:TEMP="$pwd\cache\tmp"; $env:TMP="$pwd\cache\tmp"
$env:MPLCONFIGDIR="$pwd\cache\mpl"
$env:TORCH_HOME="$pwd\cache\torch"
$env:TORCHINDUCTOR_CACHE_DIR="$pwd\cache\inductor"
$env:CUDA_CACHE_PATH="$pwd\cache\cuda"
$env:PIP_CACHE_DIR="$pwd\cache\pip"
$env:PYTHONPATH="$pwd\deps;$pwd\src"
$env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"; $env:OPENBLAS_NUM_THREADS="1"
$cpu="$HOME\anaconda3\python.exe"
$gpu="D:\RVC\RVC20240604Nvidia50x0\runtime\python.exe"
if ($env:PHASE1_CPU){$cpu=$env:PHASE1_CPU}
if ($env:PHASE1_GPU){$gpu=$env:PHASE1_GPU}
foreach ($folder in 'analysis','logs','cache','cache\tmp','cache\mpl','cache\cuda','figures','artifacts','reports','configs'){New-Item -ItemType Directory -Force -Path $folder | Out-Null}
