from pathlib import Path
import re, subprocess, sys, time, hashlib, json
root=Path(__file__).resolve().parents[1]
src=(root.parent/'ICL_Research_Plan_5_Iterations.md').read_text(encoding='utf8')
code=re.findall(r'\x60{3}python\n(.*?)\n\x60{3}',src,re.S)
assert len(code)==2
for name,body in zip(('oracle_sanity','rotation_sanity'),code):
    p=root/'src'/(name+'.py')
    p.write_text(body,encoding='utf8')
    start=time.time()
    with (root/'logs'/(name+'.log')).open('w') as f:
        subprocess.run([sys.executable,'-B',str(p)],cwd=root,stdout=f,check=True)
    stats={'seconds':time.time()-start,'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    (root/'analysis'/(name+'_time.json')).write_text(json.dumps(stats))
    print(name,stats,flush=True)
