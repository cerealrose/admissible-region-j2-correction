"""Worked example (Sec. 6.1): Keplerian vs J2-corrected admissible region."""
import numpy as np, json, j2ar as J
from scipy.optimize import brentq
rmin=J.RE+100.0
def el_at(rho,rd): r,v=J.state(rho,rd); return J.rv2el(r,v)
def g_kep(rho,rd): el=el_at(rho,rd); return el['a']*(1-el['e'])-rmin
def g_pred(rho,rd): return J.predicted_min_radius(el_at(rho,rd))-rmin
def g_pad(rho,rd):
    el=el_at(rho,rd); v=J.delta_rp(J._UGRID,el['a'],el['e'],el['i'],el['w'])
    return el['a']*(1-el['e'])-(v.max()-v.min())-rmin
def g_unanch(rho,rd):   # submitted Eq. (32) with corrected sign, for comparison
    el=el_at(rho,rd); return el['a']*(1-el['e'])+J.min_drp(el['a'],el['e'],el['i'],el['w'])-rmin
def energy_lims(rho,corr):
    B,C=J.B_C(rho); D=B*B-2*C-(2*J.dE(rho) if corr else 0)
    if D<=0: return None
    return -B-np.sqrt(D),-B+np.sqrt(D)
def root(g,rho,lo,hi):
    xs=np.linspace(lo,hi,200)[1:-1]; gs=np.array([g(rho,x) for x in xs])
    k=np.where(np.diff(np.sign(gs))!=0)[0]
    if len(k)==0: return None if gs[-1]<0 else -np.inf
    if len(k)>1: print('multiple roots at',rho,len(k))
    return brentq(lambda x:g(rho,x),xs[k[0]],xs[k[0]+1],xtol=1e-10)
if __name__=="__main__":
  rhos=np.arange(4000,8750,2.0); out=[]
  for rho in rhos:
      E0=energy_lims(rho,False); E1=energy_lims(rho,True)
      if E0 is None: continue
      rec=dict(rho=rho,lo0=E0[0],hi0=E0[1])
      if E1: rec.update(lo1=E1[0],hi1=E1[1])
      for nm,g in [('kep',g_kep),('pred',g_pred),('pad',g_pad),('unanch',g_unanch)]:
          lim=E0 if nm=='kep' else (E1 if E1 else E0)
          rec[nm]=root(g,rho,*lim)
      out.append(rec)
  json.dump(out,open('worked.json','w'),default=lambda x: None if x is None else float(x))
