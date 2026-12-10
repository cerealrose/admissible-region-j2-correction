"""Shared boundary analysis: two-body perigee boundary located by root-finding at given rho;
one-step shifts for J2 dynamics (sphere), ellipsoid surface (two-body) and both."""
import numpy as np, j2ar as J
from scipy.optimize import brentq
H=100.0; RMIN=J.RE+H; CAP=10*J.RE
def rp_fun(A):
    return lambda rho,x:(lambda el:el['a']*(1-el['e']))(J.rv2el(*J.state(rho,x,A)))
def roots_at(A,rho,nscan=60):
    B,C=J.B_C(rho,A); D=B*B-2*C
    if D<=0: return [],None
    lo,hi=-B-np.sqrt(D),-B+np.sqrt(D); rp=rp_fun(A)
    xs=np.linspace(lo,hi,nscan)[1:-1]; gs=np.array([rp(rho,x)-RMIN for x in xs])
    out=[]
    for k in np.where(np.diff(np.sign(gs))!=0)[0]:
        x=brentq(lambda y:rp(rho,y)-RMIN,xs[k],xs[k+1],xtol=1e-11)
        out.append((x,np.sign(gs[k+1]-gs[k])))   # +1: admissible above
    return out,(lo,hi)
def point(A,rho,x,side):
    """All quantities at a two-body boundary point. Shifts in km/s, positive = tightening."""
    r0,v0=J.state(rho,x,A); el=J.rv2el(r0,v0); rp=rp_fun(A); h=1e-5
    d=(rp(rho,x+h)-rp(rho,x-h))/(2*h)
    ra=el['a']*(1+el['e']) if el['e']<1 else np.inf
    res=dict(rho=rho,x=x,side=side,e=el['e'],ra=ra,lat=float(np.degrees(np.arcsin(r0[2]/np.linalg.norm(r0)))),drp=d)
    if el['e']>=0.999: return res
    phi,rad,rhat=J.predicted_track(r0,v0); phi2,rad2,rhat2=J.predicted_track(r0,v0,dyn=False)
    Rs=J.surface_radius(rhat[:,2]); Rs2=J.surface_radius(rhat2[:,2])
    g={'j2':J._parab_min(rad)-RMIN,'ell':J._parab_min(rad2-Rs2)-H,'both':J._parab_min(rad-Rs)-H}
    for k,v in g.items():
        s=-v/d                       # rho-dot shift of the root
        res['g_'+k]=v; res['t_'+k]=s*side   # >0 tightening (moves into admissible side)
    return res
