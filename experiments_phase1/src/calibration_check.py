"""Smoke tests of intervention and attribution using fresh development-only labels."""
from transfer_test import *
from eval_sets import model_file
compute('cpu',4)
seed=137
info=cal_one(seed,model_file('cont',seed))
m=net.loadnet(info['source'])
folder=Path(info['folder'])
patterns=as_masks(m,dict(np.load(folder/'patterns.npz')))
sub,random=basis_pair(np.load(folder/'basis.npz'),m)
test=evaluate_block(m,('calibration-check','no-test'), 'cont',12,info['result']['selected_by'],patterns,sub,random,0)
assert np.isfinite(test['response_selected']).all()
print('calibration controls', len([k for k in test if k.startswith('response_')]), 'max direct difference',test['check'])
print('same-shape random',list(test['norm_random_selected'].shape),'mean selected to full norm',np.mean(test['norm_selected']/test['norm_full']))
save('analysis/e3/instrument_check.json',dict(cache_errors=test['check'],controls=[k for k in test if k.startswith('response_')],n=12,seed=137))
