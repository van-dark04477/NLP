"""Observe convergence and slope collapse using validation outputs only."""
from uncertainty import *
def diagnostics(d):
    meta=read(d/'progress.json')
    base=np.load(d/'validation_spec.npz')
    p=base['analytic']
    y=base['truth']
    baseline=(p**2).mean()
    rows=[]
    for row in meta['history']:
        s=row['step']
        x=np.load(d/f'val_{s:05d}.npz')['pred']
        den=max(1e-20,np.mean(x**2))
        gain=(np.mean(y**2)-np.mean((x-y)**2))/(np.mean(y**2)-np.mean((p-y)**2))
        alignment=np.mean(x*p)/np.sqrt(den*baseline)
        scale=np.std(x)/np.std(p)
        rows.append(dict(step=s,risk=row['val'],eta=gain,projected_gain=1-np.mean((x-p)**2)/baseline,relative_std=scale,alignment=alignment,preclip=row['grad'],fraction=row['clip_frac']))
    return rows
if __name__=='__main__':
    import sys
    for pattern in sys.argv[1:] or ['cont-*-B']:
        for folder in Path('artifacts').glob(pattern):
            if not (folder/'progress.json').exists():continue
            rows=diagnostics(folder)
            compile_table('analysis/validation/'+folder.name+'.csv',rows)
            print(folder, 'step, eta, normalized SD, alignment, gain vs expected risk')
            for z in rows[::max(1,len(rows)//5)]+[rows[-1]]:
                print(z['step'], *(round(z[k],5) for k in ['eta','relative_std','alignment','projected_gain']))
