import numpy as np, json, j2ar as J
from scipy.optimize import brentq
from worked import g_kep,g_pred,g_pad,g_unanch,energy_lims
G=dict(kep=g_kep,pred=g_pred,pad=g_pad,unanch=g_unanch)
def intervals(g,rho,lo,hi,n=400):
    xs=np.linspace(lo,hi,n)[1:-1]; gs=np.array([g(rho,x) for x in xs])
    pts=[lo]; 
    for k in np.where(np.diff(np.sign(gs))!=0)[0]:
        pts.append(brentq(lambda x:g(rho,x),xs[k],xs[k+1],xtol=1e-10))
    pts.append(hi); ints=[]
    for a,b in zip(pts[:-1],pts[1:]):
        if g(rho,0.5*(a+b))>=0: ints.append([a,b])
    return ints
d=json.load(open('worked.json'))
for r in d:
    rho=r['rho']; E0=(r['lo0'],r['hi0']); E1=(r.get('lo1'),r.get('hi1'))
    if rho<5140: 
        for k in G: r['I_'+k]=[]
        continue
    if 5140<=rho<=5420:
        for k,g in G.items():
            lim=E0 if k=='kep' else E1
            r['I_'+k]=intervals(g,rho,*lim)
        continue
    for k in G:
        lim=E0 if k=='kep' else E1
        if lim[0] is None: r['I_'+k]=[]; continue
        b=r.get(k)
        if rho>8000: b=-np.inf          # perigee constraint inactive; hyperbolic-osculating sliver
        if b is None: r['I_'+k]=[]
        elif b==-np.inf: r['I_'+k]=[[lim[0],lim[1]]]
        else: r['I_'+k]=[[max(lim[0],b),lim[1]]] if b<lim[1] else []
json.dump(d,open('worked_intervals.json','w'))
