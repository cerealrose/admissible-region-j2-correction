"""Predictor against J2-only and J2-J6 integrations for 192 near-circular LEO orbits
(a = 6800, 7000 km; e = 1e-4, 1e-3, 1e-2; i = 28.5, 45, 63.4, 98 deg; eight random phases, seed 31).
Gives the J3-J6 shift of r_star and the predictor error quoted in Sec. 4.2 -> j3_nearcirc.json."""
import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, json, j2ar as J
from multiprocessing import Pool
def job(args):
    a,e,i,w,nu=args
    r0,v0=J.coe2rv(a,e,np.radians(i),w,nu)
    pr=J.predicted_min_radius_general(r0,v0,N=32,M=2048)
    t2,_=J.true_min_radius(r0,v0); t6,_=J.true_min_radius(r0,v0,field='zonal')
    return dict(a=a,e=e,i=i,w=w,nu=nu,err_j2=pr-t2,err_j6=pr-t6,d=t6-t2)
if __name__=='__main__':
    rng=np.random.default_rng(31)
    cases=[(a,e,i) for a in (6800,7000) for e in (1e-4,0.001,0.01) for i in (28.5,45.0,63.4,98.0)]
    ph=[tuple(rng.uniform(0,2*np.pi,2)) for _ in range(8)]
    args=[(a,e,i,w,nu) for a,e,i in cases for w,nu in ph]
    with Pool(2) as p: out=p.map(job,args,chunksize=4)
    json.dump(out,open('j3_nearcirc.json','w'),default=float)
    E2=np.array([o['err_j2'] for o in out]); E6=np.array([o['err_j6'] for o in out]); D=np.array([o['d'] for o in out])
    print(len(out),'orbits; max|err vs J2| %.3f km, max|err vs J2-J6| %.3f km, max|J2-J6 minus J2 truth| %.3f km'%(abs(E2).max(),abs(E6).max(),abs(D).max()))
    for i in (28.5,45.0,63.4,98.0):
        m=[o for o in out if o['i']==i]; print(i,'max|err_j6| %.3f'%max(abs(o['err_j6']) for o in m),'max|d| %.3f'%max(abs(o['d']) for o in m))
