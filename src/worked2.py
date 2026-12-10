"""Sec. 6.1 worked example with the realistic LEO attributable (att_leo.json)."""
import numpy as np, json, sys, j2ar as J
from scipy.optimize import brentq
from multiprocessing import Pool
A=json.load(open('att_leo.json')); A={k:(np.array(v) if isinstance(v,list) else v) for k,v in A.items() if k!='truth'}
rmin=J.RE+100.0
def st(rho,rd): return J.state(rho,rd,A)
def g_kep(rho,rd):
    el=J.rv2el(*st(rho,rd)); return el['a']*(1-el['e'])-rmin
def g_pred(rho,rd):
    r,v=st(rho,rd); el=J.rv2el(r,v)
    if el['e']>=0.999 or el['a']<=0: return el['a']*(1-el['e'])-rmin if el['a']>0 else np.linalg.norm(r)-rmin
    return J.predicted_min_radius_general(r,v,N=32,M=2048)-rmin
def elim(rho,corr):
    B,C=J.B_C(rho,A); D=B*B-2*C-(2*J.dE(rho,A) if corr else 0)
    return None if D<=0 else (-B-np.sqrt(D),-B+np.sqrt(D))
def intervals(g,rho,lim,n=160):
    if lim is None: return []
    lo,hi=lim; xs=np.linspace(lo,hi,n)[1:-1]; gs=np.array([g(rho,x) for x in xs])
    pts=[lo]
    for k in np.where(np.diff(np.sign(gs))!=0)[0]:
        pts.append(brentq(lambda x:g(rho,x),xs[k],xs[k+1],xtol=1e-9))
    pts.append(hi); I=[]
    for a,b in zip(pts[:-1],pts[1:]):
        if g(rho,0.5*(a+b))>=0: I.append([a,b])
    return I
def row(rho):
    L0=elim(rho,False); L1=elim(rho,True)
    return dict(rho=rho,L0=L0,L1=L1,I_kep=intervals(g_kep,rho,L0),I_pred=intervals(g_pred,rho,L1),
                I_kepE=intervals(g_kep,rho,L1))
if __name__=='__main__':
    rhos=np.arange(400.0,988.0,1.0)
    with Pool(2) as p: out=p.map(row,rhos,chunksize=4)
    json.dump(out,open('worked2.json','w')); print('done')
