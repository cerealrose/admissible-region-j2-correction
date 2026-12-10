"""Downstream test: classification of synthetic low-perigee objects by each constraint vs truth."""
import numpy as np, json, j2ar as J
from multiprocessing import Pool
H=100.0
def job(seed):
    rng=np.random.default_rng(seed)
    e=np.exp(rng.uniform(np.log(0.003),np.log(0.7))); i=np.arccos(rng.uniform(-1,1)); w,nu,Om=rng.uniform(0,2*np.pi,3)
    hp=rng.uniform(80,120); a=(J.RE+hp)/(1-e)
    r0,v0=J.coe2rv(a,e,i,w,nu,Om=Om)
    t=J.true_min_alt(r0,v0)
    phi,rad,rhat=J.predicted_track(r0,v0); phi2,rad2,rhat2=J.predicted_track(r0,v0,dyn=False)
    el=J.rv2el(r0,v0)
    return dict(e=e,i=float(np.degrees(i)),hp=hp,true_sph=t['r']-J.RE,true_ell=t['alt'],
                kep_sph=el['a']*(1-el['e'])-J.RE, j2_sph=J._parab_min(rad)-J.RE,
                kep_ell=J._parab_min(rad2-J.surface_radius(rhat2[:,2])), j2_ell=J._parab_min(rad-J.surface_radius(rhat[:,2])))
if __name__=='__main__':
    with Pool(2) as p: out=p.map(job,range(2000),chunksize=10)
    json.dump(out,open('classify.json','w'),default=float); print('done')
