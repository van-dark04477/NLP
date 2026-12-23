"""Pre-target KV replacement on fresh tasks. Test uses only frozen masks and subspaces."""
from transfer import *
from roundb import logbook,check_budget
from engine import Monitor
def covariates(pa,pb,key,donor,ha):
    r=np.random.default_rng(uid('unrelated',key))
    pi=angles(r,donor,len(pa))
    perm=np.stack([r.permutation(J) for _ in pa])
    permuted=ha[np.arange(len(pa))[:,None],perm]
    broken=ha.copy()
    broken[:,:,2:]=np.roll(ha[:,:,2:],1,axis=1)
    return dict(same_A=history(pa,(key,'same_A')),same_B=history(pb,(key,'same_B')),
                unrelated=history(pi,(key,'unrelated')),perm_A=permuted,broken_A=broken)
def basis_pair(basis,m):
    return tensor(basis['sub'],m),tensor(basis['random'],m)
@torch.no_grad()
def evaluate_block(m,key,donor,n,sel,patterns,basis,rand,idx,nt=8):
    # Step 1: read histories. The code path into the cache generator accepts h only.
    pa,pb,ha,hb=prefixes(n,key,donor)
    ca=cache(m,ha)
    cb=cache(m,hb)
    va,vb=flatten(ca),flatten(cb)
    diff=va-vb
    b=cb,vb
    # Prefix-only contrasts and other histories are all generated before target coefficients.
    other=covariates(pa,pb,key,donor,ha)
    extra={k:flatten(cache(m,h))-vb for k,h in other.items()}
    empty=cache(m,ha[:,:0])
    winner=sel['selected']
    results={}
    norms={}
    def score(name,change=None,cc=None):
        kv=cc if cc is not None else transplant(b,change)
        # Replaying this independent stream guarantees paired targets. No target is used to select or create the patch.
        y,t1,t2=future(pa,pb,key,nt)
        sec=np.tile(np.vstack((np.eye(2),-np.eye(2)))[None],(n,1,1))
        labels=np.concatenate((wrap(y),sec),axis=1)
        pred=suffix(m,kv,labels)
        results[name]=pred.cpu().numpy()
        if change is not None:norms[name]=change.norm(dim=1).cpu().numpy()
        return y,t1,t2
    zero=torch.zeros_like(diff)
    y,ta,tb=score('recipient',zero,cb)
    score('full',diff,ca)
    score('identity',zero)
    score('no_history',cc=empty)
    winner_delta=selector(winner,diff,patterns,basis)
    score('selected',winner_delta)
    score('random_selected',selector(winner,diff,patterns,basis,rand,'random',key))
    score('norm',matched_noise(winner_delta,patterns.get(winner),key))
    for label,name in sel.items():
        if label=='selected':continue
        piece=selector(name,diff,patterns,basis)
        score(label,piece)
        if label in ['head','layer','pos','top','block','cell','rank2','rank4']:
            rd=selector(name,diff,patterns,basis,rand,'random',(key,label))
            score('random_'+label,rd)
            if label in ['rank2','rank4']:
                normrd=rd*(piece.norm(dim=1,keepdim=True)/rd.norm(dim=1,keepdim=True).clamp_min(1.e-10))
                score('equal_'+label,normrd)
    for label,val in extra.items():
        score(label,selector(winner,val,patterns,basis))
        if label in ['perm_A','broken_A']:score('direct_'+label,val)
    # Direct, uncached prediction verifies the positive control and the identity path.
    plain=net.predict(m,np.repeat(ha,nt,0),y.reshape(-1,2),bs=128).reshape(n,nt,2)
    er=float(np.max(np.abs(results['full'][:,1:nt+1]-plain)))
    iderr=float(np.max(np.abs(results['recipient']-results['identity'])))
    assert er<.0002 and iderr<1e-6,(er,iderr)
    assert np.max(np.abs(norms['selected']-norms['norm'])/np.maximum(norms['selected'],1e-7))<2e-4
    ra=A*rot(y,mean_dir(sufficient(ha),'cont' if donor=='cont' else 'wide'))
    rb=A*rot(y,mean_dir(sufficient(hb),'cont'))
    selq=np.random.default_rng(uid('new-query',key)).integers(0,2,size=(n,nt))
    out=dict(phi_a=pa,phi_b=pb,truth_a=ta,truth_b=tb,ref_a=ra,ref_b=rb,labels=y,random_query=selq,check=np.array([er,iderr]))
    for k,v in results.items():out['response_'+k]=v
    for k,v in norms.items():out['norm_'+k]=v
    return out
def evaluate(seed,place,which=None):
    start=time.perf_counter()
    source=read('analysis/locations.json')[str(seed)]
    folder=Path(source['folder'])
    assert hashlib.sha256(Path(source['source']).read_bytes()).hexdigest()==source['sha']
    assert read(folder/'location.json')==source['result']
    hashes={k:hashlib.sha256((folder/k).read_bytes()).hexdigest() for k in ['basis.npz','patterns.npz']}
    assert source['frozen_files']==hashes
    m=net.loadnet(source['source'])
    sel=source['result']['selected_by']
    patterns=as_masks(m,dict(np.load(folder/'patterns.npz')))
    base=np.load(folder/'basis.npz')
    basis,rand=basis_pair(base,m)
    for donor in ['cont','ood'] if which is None else [which]:
        sub=ROOT/f'{donor}-{seed}'
        sub.mkdir(exist_ok=True,parents=True)
        n=common['testN']['transfer_pairs']
        nt=common['testN']['targets_per_pair']
        assert n%32==0
        for i in range(0,n,32):
            p=sub/f'pair_{i:04d}.npz'
            if p.exists():
                assert str(np.load(p)['modelsha'])==source['sha']
                continue
            key=('e3test',donor,i)
            records=evaluate_block(m,key,donor,32,sel,patterns,basis,rand,i,nt)
            atomic_npz(p,**records,modelsha=source['sha'])
            if place=='cuda':
                meter.guard()
                check_budget('transfer',time.perf_counter()-start)
        print('transfer',seed,donor,'elapsed',time.perf_counter()-start,flush=True)
    save(ROOT/f'transfer_{seed}.json',dict(sha=source['sha'],device=place,seconds=time.perf_counter()-start))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--seeds',nargs='+',type=int,default=seeds)
    parser.add_argument('--threads',default=4,type=int)
    options=parser.parse_args()
    compute(options.device,options.threads)
    if options.device=='cuda':meter=Monitor()
    start=time.perf_counter()
    try:
        for seed in options.seeds:evaluate(seed,options.device)
    finally:
        if options.device=='cuda':
            save(ROOT/'meter.json',meter.done())
            logbook('transfer',time.perf_counter()-start)
