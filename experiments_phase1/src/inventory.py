"""Read-only checkpoint audit on CPU. Does not instantiate models, generate data, or run predictions."""
import sys, hashlib, platform, zipfile
from pathlib import Path
from stats_core import read,save
from importlib.metadata import version
import torch
paths=[]
for p in sorted(Path('artifacts').glob('*/*.pt')):
    with zipfile.ZipFile(p) as f:
        assert f.testzip() is None
    z=torch.load(p,map_location='cpu',weights_only=False)
    progress=read(p.parent/'progress.json')
    assert z['seed']==progress['seed'] and z['env']==progress['env']
    if p.name=='last.pt':
        assert z['step']==progress['step'] and all(k in z for k in ('net','optimizer','lr_init','length_seed','cpu','cuda','micro','batch','history'))
        assert len(z['optimizer']['state'])>0
        assert all(int(v['step'])==z['step'] for v in z['optimizer']['state'].values())
    if p.name=='best.pt':
        assert z['step']==min(progress['history'],key=lambda a:a['dev'])['step']
    paths.append(dict(path=p.as_posix(),step=z['step'],seed=z['seed'],sha256=hashlib.sha256(p.read_bytes()).hexdigest(),size=p.stat().st_size))
    del z
save('analysis/ckpt_manifest.json',paths)
save('configs/runtime_gpu.json',dict(python=platform.python_version(),packages={k:version(k) for k in ('torch','numpy','scipy','matplotlib')},cuda=torch.version.cuda))
print(len(paths),'verified checkpoints,',sum(a['size'] for a in paths),'bytes')
