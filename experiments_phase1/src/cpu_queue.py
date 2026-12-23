"""Overlap two independent post-freeze jobs with ongoing single-device training."""
import argparse,subprocess,concurrent.futures,sys,os,time
from pathlib import Path
from stats_core import read
def command(tag,script,*args):
    exe=[o.runtime,'-B','-u','src/start.py',script]
    print(time.strftime('%H:%M:%S'),'begin',tag,flush=True)
    with open('logs/'+tag+'.log','a',encoding='utf8') as f:
        subprocess.run(exe+list(args),stdout=f,stderr=subprocess.STDOUT,check=True)
    print(time.strftime('%H:%M:%S'),'done',tag,flush=True)
def wait_locks():
    t0=time.monotonic()
    while not Path('analysis/locations.json').exists():
        if time.monotonic()-t0>2400 or Path('analysis/id_review.json').exists():raise RuntimeError('no release')
        l=Path('logs/freeze_interventions.log')
        if l.exists() and 'Traceback' in l.read_text(errors='replace'):raise RuntimeError('review calibration')
        time.sleep(2)
    assert read('analysis/e2_gate_B.json')['passed'] and read('analysis/branch.json')['choice'] in ('A','B')
def transfers():
    if all(Path(f'analysis/e3/transfer_{s}.json').exists() for s in [137,419,827]):return
    command('transfer_test','transfer_test.py','--threads','2')
def attributes():
    if len(list(Path('analysis/e4').glob('*_8_*/block_*.npz')))==48:return
    command('attribution_primary','attribution.py','--threads','2','--cells','8')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--runtime',required=True)
    o=parser.parse_args()
    wait_locks()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(fn) for fn in (transfers,attributes)]
        for job in concurrent.futures.as_completed(jobs):job.result()
