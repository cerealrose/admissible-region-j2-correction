"""Deterministic validation of the minimum-radius predictors (Sec. 5.7).
Omega is irrelevant for a zonal field; omega and nu0 on a 12x12 grid."""
import numpy as np, json, sys, j2ar as J
from multiprocessing import Pool
CASES=[(6800,1e-5,51.6),(7000,0.001,90.0),(7000,0.01,45.0),(7000,0.02,63.4),(7000,0.05,63.4),
       (9000,0.28,51.6),(12000,0.45,63.4),(24400,0.73,28.5),(26560,0.74,63.4),(100000,0.935,98.0),
       (26560,0.01,55.0),(42164,0.01,5.0),(42164,2e-4,0.1)]
G=12
def job(args):
    a,e,i0,w,nu=args
    r,v=J.coe2rv(a,e,np.radians(i0),w,nu)
    rs,rps=J.true_min_radius(r,v)
    pg=J.predicted_min_radius_general(r,v,N=32)
    el=J.rv2el(r,v)
    pv=J.predicted_min_radius(el) if e<0.06 else np.nan
    return dict(a=a,e=e,i=i0,w=float(w),nu=float(nu),rstar=rs,minrp=rps,pred=pg,predvec=float(pv),kep=el['a']*(1-el['e']))
if __name__=='__main__':
    args=[(a,e,i,w,nu) for a,e,i in CASES for w in np.linspace(0,2*np.pi,G,endpoint=False) for nu in np.linspace(0,2*np.pi,G,endpoint=False)]
    with Pool(int(sys.argv[1])) as p: out=p.map(job,args,chunksize=8)
    json.dump(out,open('sweep.json','w'))
    print('done',len(out))
