"""Read wall-clock durations from the single-clock ledger. Do not rewrite any .pt file."""
from stats_core import *
import re
book=[json.loads(line) for line in Path('logs/device_time.jsonl').read_text(encoding='utf8').splitlines()]
T=0.
for d in Path('artifacts').glob('two-*'):
    p=d/'progress.json'
    a=read(p)
    if a['gpu_s']<0:
        a['timing_note']='Windows clock origins differed. Use the monotonic device_time ledger instead of the auxiliary gpu_s field in this archived checkpoint.'
        a['gpu_s']=sum(r['seconds'] for r in book if r['label']==d.name)
        assert a['gpu_s']>0
        save(p,a)
    T+=a['gpu_s']
z=read('analysis/e1_results.json')
z['training_s']=T
save('analysis/e1_results.json',z)
p=Path('reports/01_Paired.md')
s=p.read_text(encoding='utf8')
s=re.sub(r'训练计时含三轮共 [-.\d]+ 秒',f'训练计时含三轮共 {T:.1f} 秒',s)
if 'Windows' not in s:s+='\n方案 B 的训练计时用 [独立单调时钟账本](../logs/device_time.jsonl) 复核。Windows 两个计时器的起点不一致，已修正进度表。保留原始权重文件，二维 B 检查点中辅助字段 gpu_s 不用于统计。\n'
report('01_Paired',s)
print('corrected total',T)
