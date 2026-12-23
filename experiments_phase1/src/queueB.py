"""Local one-device job queue. Start in the experiment directory. No remote jobs."""
import sys,os,time,subprocess,argparse,concurrent.futures
from pathlib import Path
from stats_core import *
def record(name,status,**kwargs):
    with open('logs/queue.jsonl','a',encoding='utf8') as f:
        print(json.dumps(dict(time=time.time(),job=name,status=status,**kwargs),ensure_ascii=False),file=f)
    print(time.strftime('%H:%M:%S'),name,status,flush=True)
def launch(name,cmd,marker=None,cpu=False):
    if marker and Path(marker).exists():
        record(name,'cached')
        return
    args=([sys.executable,'-B','-u','src/'+cmd[0]] if cpu else [opt.gpu,'-B','-u','src/start.py',cmd[0]])+cmd[1:]
    record(name,'start',cmd=cmd,cpu=cpu)
    t=time.monotonic()
    with open('logs/'+name+'.log','a',encoding='utf8') as out:
        ret=subprocess.run(args,stdout=out,stderr=subprocess.STDOUT,cwd=Path.cwd())
    if ret.returncode or marker and not Path(marker).exists():
        record(name,'blocked',seconds=time.monotonic()-t)
        raise RuntimeError('review logs/'+name+'.log')
    record(name,'complete',seconds=time.monotonic()-t)
def require(gate):
    if not read('analysis/'+gate+'.json')['passed']:
        record(gate,'gate not met')
        raise RuntimeError('gate not met: '+gate)
def after_two():
    require('e1_gate_B')
    val=pool.submit(launch,'optimization',['optimization.py'],'reports/01a_Optimization.md',True)
    launch('exp1B',['exp1B.py'],'analysis/e1_results.json')
    require('e1_test_gate')
    val.result()
    if not Path('analysis/probe_range.json').exists():
        launch('probe_range',['probe_range.py'],'analysis/probe_range.json',True)
    assert read('analysis/probe_gate.json')['4'][1]>.0001
    launch('benchB_cont',['roundb.py','cont'],'analysis/capB_cont.json')
    launch('trainB_cont',['trainB.py','cont'],'analysis/e2_gate_B.json')
    require('e2_gate_B')
def other_train():
    require('e1_test_gate')
    require('e2_gate_B')
    for env in ['bank','fixed','mt']:
        if env=='mt':launch('benchB_mt',['roundb.py','mt'],'analysis/capB_mt.json')
        launch('trainB_'+env,['trainB.py',env])
    record('training conditions','completed')
def run():
    if opt.mode in ['fit','two']:
        launch('benchB_two',['roundb.py','two'],'analysis/capB_two.json')
        launch('trainB_two',['trainB.py','two'],'analysis/e1_gate_B.json')
        if opt.mode=='two':return
    if opt.mode=='join':
        # Attach to a live E1 worker. A failed process can never release dependent training.
        start=time.monotonic()
        while not Path('analysis/e1_gate_B.json').exists():
            if time.monotonic()-start>900 or 'Traceback' in Path('logs/trainB_two.log').read_text(errors='replace'):
                raise RuntimeError('two worker failed or not available')
            time.sleep(1)
    if opt.mode in ['join','fit','main']:after_two()
    if opt.mode in ['join','fit','other']:other_train()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['join','fit','two','main','other'])
    parser.add_argument('--gpu',required=True)
    opt=parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(3) as pool:run()
