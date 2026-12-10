import numpy as np, json, j2ar as J
from multiprocessing import Pool
J2_0=1.08262668e-3
def job(args):
    lam,span,a,e,i0,w,nu=args
    J.J2=lam*J2_0
    r0,v0=J.coe2rv(a,e,np.radians(i0),w,nu)
    tr,_=J.true_min_radius(r0,v0,span=span); pr=J.predicted_min_radius_general(r0,v0,N=32,M=2048,span=span)
    return dict(lam=lam,span=span,a=a,e=e,i=i0,err=pr-tr)
def job_inc(args):
    a,e,i0,w,nu=args; J.J2=J2_0
    r0,v0=J.coe2rv(a,e,np.radians(i0),w,nu)
    tr,_=J.true_min_radius(r0,v0); pr=J.predicted_min_radius_general(r0,v0,N=32,M=2048)
    el=J.rv2el(r0,v0)
    return dict(a=a,e=e,i=i0,err=pr-tr,kep=el['a']*(1-el['e'])-tr)
if __name__=='__main__':
    rng=np.random.default_rng(11)
    cases=[(7000,0.001,90.0),(7000,0.01,45.0),(9000,0.28,51.6),(24400,0.73,28.5)]
    ph=[tuple(rng.uniform(0,2*np.pi,2)) for _ in range(12)]
    args=[(lam,1.1,a,e,i,w,nu) for lam in (1,0.5,0.25,0.125) for a,e,i in cases for w,nu in ph]
    args+=[(1.0,span,a,e,i,w,nu) for span in (0.55,2.2) for a,e,i in cases for w,nu in ph]
    G=6; grid=[(w,nu) for w in np.linspace(0,2*np.pi,G,endpoint=False) for nu in np.linspace(0,2*np.pi,G,endpoint=False)]
    args2=[(a,e,i,w,nu) for a,e in [(7000,0.01),(9000,0.28),(24400,0.73)] for i in (0.1,28.5,51.6,63.4,98.0,140.0) for w,nu in grid]
    with Pool(2) as p:
        out=p.map(job,args,chunksize=4); out2=p.map(job_inc,args2,chunksize=6)
    json.dump(dict(lam=out,inc=out2),open('lam.json','w'),default=float)
    for a,e,i in cases:
        s=[]
        for lam in (1,0.5,0.25,0.125):
            E=np.array([o['err'] for o in out if o['lam']==lam and o['span']==1.1 and o['a']==a and o['e']==e]); s.append(np.sqrt(np.mean(E**2)))
        sp={span:np.sqrt(np.mean(np.array([o['err'] for o in out if o['lam']==1 and o['span']==span and o['a']==a and o['e']==e])**2)) for span in (0.55,1.1,2.2)}
        print(a,e,'rms by lam',['%.2e'%x for x in s],'ratios',['%.2f'%(s[k]/s[k+1]) for k in range(3)],'| rms by span',{k:'%.3f'%v for k,v in sp.items()})
    for a,e in [(7000,0.01),(9000,0.28),(24400,0.73)]:
        print(a,e,{i:'%.3f'%max(abs(o['err']) for o in out2 if o['a']==a and o['i']==i) for i in (0.1,28.5,51.6,63.4,98.0,140.0)})
