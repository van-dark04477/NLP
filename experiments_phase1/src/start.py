"""Entry point for regular and embedded Windows Python distributions."""
import sys,os,runpy
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.chdir(root)
for folder in ("logs", "figures", "reports", "analysis", "artifacts"):
    (root / folder).mkdir(exist_ok=True)
sys.path[:0]=[str(root/'src'),str(root/'deps')]
for key,sub in dict(MPLCONFIGDIR='mpl',TEMP='tmp',TMP='tmp',CUDA_CACHE_PATH='cuda',TORCH_HOME='torch',TORCHINDUCTOR_CACHE_DIR='inductor').items():
    d=root/'cache'/sub
    d.mkdir(parents=True,exist_ok=True)
    os.environ[key]=str(d)
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.argv=sys.argv[1:]
runpy.run_path(str(root/'src'/sys.argv[0]),run_name='__main__')
