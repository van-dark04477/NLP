"""Lock all four final-step checkpoints by content before running comparative risk and probe tests."""
from eval_sets import *
def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def freeze():
    assert read('analysis/e1_test_gate.json')['passed']
    assert read('analysis/e2_gate_B.json')['passed']
    assert read('analysis/branch.json')['protocol_sha']==file_sha('configs/analysis_protocol.json')
    choices=read('analysis/locations.json')
    models={}
    rows=[]
    for seed in seeds:
        lengths_train=None
        for env in envs:
            ck=model_file(env,seed)
            progress=read(ck.parent/'progress.json')
            steps=progress['step']
            assert progress['batch']==256
            tr=np.concatenate([np.load(p)['history_lengths'] for p in sorted(ck.parent.glob('val_*.npz'))])
            assert len(tr)==steps and 0 in tr
            if lengths_train is None:lengths_train=tr
            assert np.array_equal(tr,lengths_train)
            fingerprint=file_sha(ck)
            models[f'{env}-{seed}']=dict(path=str(ck),sha256=fingerprint,steps=steps,episodes=steps*progress['batch'],counts=dict(zip(map(str,np.unique(tr)),np.unique(tr,return_counts=True)[1].tolist())))
            if env=='cont':assert choices[str(seed)]['sha']==fingerprint
            if env in ('cont','bank','fixed'):assert progress['parameters']==4820481
            r=progress['history'][-1]
            rows.append(dict(seed=seed,env=env,validation=r['val'],val_eta=r['eta'],deviation=r['dev'],seconds=progress['gpu_s'],parameters=progress['parameters'],peak=r['peak_GB']))
    data=dict(models=models,conditions=rows,protocol=file_sha('configs/analysis_protocol.json'),optimizer=file_sha('configs/roundB.json'))
    name='analysis/freeze4.json'
    if Path(name).exists():assert read(name)==data
    else:save(name,data)
    print('Locked',len(models),'matched runs')
if __name__=='__main__':freeze()
