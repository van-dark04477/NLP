import json
from pathlib import Path
import numpy as np
from scipy.special import i0e, i1e, softmax

rng = np.random.default_rng(20261112)
N = 20000
rho, sigma, phi = .8, .5, np.pi/4
q = 1+sigma*sigma
scale = rho/q
angles = np.arange(4)*np.pi/2
u = rng.normal(size=(N,2))
z = rng.normal(size=(N,2))
c0, s0 = np.cos(phi), np.sin(phi)
v = rho*np.column_stack((c0*u[:,0]+s0*u[:,1],-s0*u[:,0]+c0*u[:,1]))+np.sqrt(1-rho*rho)*z
y = u+sigma*rng.normal(size=(N,2))

def predict(c,s):
    return scale*np.column_stack((c*y[:,0]+s*y[:,1],-s*y[:,0]+c*y[:,1]))

rows=[]
for J in [1,4,8,16]:
    hu = rng.normal(size=(N,J,2))
    hv = rho*np.stack((c0*hu[:,:,0]+s0*hu[:,:,1],-s0*hu[:,:,0]+c0*hu[:,:,1]),axis=2)
    hv += np.sqrt(1-rho*rho)*rng.normal(size=(N,J,2))
    hu += sigma*rng.normal(size=(N,J,2))
    hv += sigma*rng.normal(size=(N,J,2))
    tc = np.sum(hu[:,:,0]*hv[:,:,0]+hu[:,:,1]*hv[:,:,1],axis=1)
    ts = np.sum(hu[:,:,1]*hv[:,:,0]-hu[:,:,0]*hv[:,:,1],axis=1)
    lc,ls=rho*tc/(q*q-rho*rho),rho*ts/(q*q-rho*rho)
    kappa = np.hypot(lc,ls)
    mu=np.arctan2(ls,lc)
    r=i1e(kappa)/i0e(kappa)
    c,s=r*np.cos(mu),r*np.sin(mu)
    weights=softmax(lc[:,None]*np.cos(angles)+ls[:,None]*np.sin(angles),axis=1)
    cb,sb=weights@np.cos(angles),weights@np.sin(angles)
    continuous=predict(c,s)
    bank=predict(cb,sb)
    # Fixed label probe y=(1,1)/sqrt(2), query first hidden coordinate.
    witness=scale*(c+s)/np.sqrt(2)
    bank_max=scale/np.sqrt(2)
    rows.append({'history_tasks':J,
                 'continuous_uniform_prior_reference_MSE':float(np.mean((continuous-v)**2)),
                 'four_angle_bank_posterior_MSE':float(np.mean((bank-v)**2)),
                 'fraction_reference_above_all_bank_predictions_at_probe':float(np.mean(witness>bank_max+1e-10))})
    # Confirm Bessel closed form by independent numerical integration.
    grid=np.linspace(-np.pi,np.pi,8192,endpoint=False)
    wg=softmax(lc[:5,None]*np.cos(grid)+ls[:5,None]*np.sin(grid),axis=1)
    assert np.max(np.abs(wg@np.cos(grid)-c[:5]))<1e-10
    assert np.max(np.abs(wg@np.sin(grid)-s[:5]))<1e-10
out={'status':'CPU reference-only validation; no neural model',
     'episodes':N,'rho':rho,'noise_sd':sigma,'test_angle':float(phi),
     'candidate_angles':angles.tolist(),
     'known_environment_MSE_theory_per_coordinate':1-rho*rho/q,
     'reference_prior':'uniform full circle; known extra modeling assumption',
     'rows':rows}
Path('analysis/rotation_sanity.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
