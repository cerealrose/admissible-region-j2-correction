"""Mean-element baseline: fit SGP4 (Brouwer-Lyddane, B*=0) mean elements to the epoch state,
propagate one revolution with SGP4, take the minimum radius. Near-Earth (period < 225 min) only."""
import numpy as np, time, j2ar as J
from sgp4.api import Satrec, WGS84
def sgp4_state(y, tmin):
    n,ex,ey,i,O,lam=y
    e=np.hypot(ex,ey); w=np.arctan2(ey,ex); M=lam-w
    s=Satrec(); s.sgp4init(WGS84,'i',1,25000.0,0.0,0.0,0.0,e,w%(2*np.pi),i,M%(2*np.pi),n,O%(2*np.pi))
    rs=[];vs=[]
    for t in tmin:
        e_,r_,v_=s.sgp4_tsince(t)
        if e_!=0: return None,None
        rs.append(r_); vs.append(v_)
    return np.array(rs),np.array(vs)
def fit_mean(r0,v0):
    el=J.rv2el(r0,v0)
    a=el['a']; e=el['e']; i=el['i']; O=el['Om']; w=el['w']; nu=el['u']-w
    E=2*np.arctan(np.sqrt((1-e)/(1+e))*np.tan(nu/2)); M=E-e*np.sin(E)
    y=np.array([np.sqrt(J.MU/a**3)*60,e*np.cos(w),e*np.sin(w),i,O,M+w])
    target=np.r_[r0,v0]; d=np.array([1e-9,1e-8,1e-8,1e-8,1e-8,1e-8])
    for it in range(20):
        R,V=sgp4_state(y,[0.0]); f=np.r_[R[0],V[0]]-target
        if np.max(np.abs(f[:3]))<1e-7 and np.max(np.abs(f[3:]))<1e-10: break
        Jm=np.zeros((6,6))
        for k in range(6):
            yp=y.copy(); yp[k]+=d[k]; Rp,Vp=sgp4_state(yp,[0.0]); Jm[:,k]=(np.r_[Rp[0],Vp[0]]-target-f)/d[k]
        y=y-np.linalg.solve(Jm,f)
    return y
def sgp4_min_radius(r0,v0,span=1.1,n=2201):
    x=fit_mean(r0,v0); T=2*np.pi/x[0]*span
    R,_=sgp4_state(x,np.linspace(0,T,n)); rn=np.linalg.norm(R,axis=1)
    return J._parab_min(rn)
if __name__=='__main__':
    import json
    rng=np.random.default_rng(5); out=[]
    cases=[(7000,0.001,90.0),(7000,0.01,45.0),(7000,0.05,63.4),(9000,0.28,51.6),(12000,0.45,63.4)]
    for a,e,i0 in cases:
        for k in range(8):
            w,nu=rng.uniform(0,2*np.pi,2); r0,v0=J.coe2rv(a,e,np.radians(i0),w,nu)
            t=time.time(); rs=sgp4_min_radius(r0,v0); ts=time.time()-t
            t=time.time(); rp=J.predicted_min_radius_general(r0,v0,N=32,M=2048); tp=time.time()-t
            t=time.time(); tr,_=J.true_min_radius(r0,v0); tt=time.time()-t
            out.append(dict(a=a,e=e,i=i0,sgp4=rs-tr,pred=rp-tr,t_sgp4=ts,t_pred=tp,t_prop=tt))
        R=[o for o in out if o['a']==a and o['e']==e]
        print(a,e,i0,'sgp4 err max %.3f  pred err max %.3f | ms sgp4 %.1f pred %.1f prop %.1f'%(max(abs(o['sgp4']) for o in R),max(abs(o['pred']) for o in R),
              1e3*np.mean([o['t_sgp4'] for o in R]),1e3*np.mean([o['t_pred'] for o in R]),1e3*np.mean([o['t_prop'] for o in R])))
    json.dump(out,open('baseline_sgp4.json','w'),indent=1)
