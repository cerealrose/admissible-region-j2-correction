"""Population study: perigee-boundary correction across LEO attributables built from true objects."""
import numpy as np, json, sys, j2ar as J
from scipy.optimize import brentq
from multiprocessing import Pool
WE=7.2921159e-5; rmin=J.RE+100
def station(lat):
    q=J.RE*np.array([np.cos(lat),0,np.sin(lat)]); qd=np.cross([0,0,WE],q); return q,qd
def make_att(h,i0,elev,branch,lat):
    q,qd=station(lat); a=J.RE+h; i=np.radians(i0); best=None
    for Om in np.radians(np.arange(-90,91,1.0)):
        for u in np.radians(np.arange(-90,91,1.0)) + (0 if branch==0 else np.pi):
            r,v=J.coe2rv(a,0.001,i,0.0,u,Om=Om); rv=r-q
            el=np.degrees(np.arcsin(rv@q/np.linalg.norm(rv)/J.RE))
            if abs(el-elev)<0.5:
                best=(Om,u,r,v); break
        if best: break
    if best is None: return None
    Om,u,r,v=best; rv=r-q; rho=np.linalg.norm(rv); uh=rv/rho; rvd=v-qd; rhod=uh@rvd; duh=(rvd-rhod*uh)/rho
    de=np.arcsin(uh[2]); al=np.arctan2(uh[1],uh[0])
    ua=np.array([-np.cos(de)*np.sin(al),np.cos(de)*np.cos(al),0]); ud=np.array([-np.sin(de)*np.cos(al),-np.sin(de)*np.sin(al),np.cos(de)])
    return dict(q=q,qd=qd,al=al,de=de,ald=duh@ua/np.cos(de)**2,ded=duh@ud), dict(rho=rho,rhod=rhod,r=r,v=v)
def analyse(args):
    h,i0,elev,branch,lat=args
    m=make_att(h,i0,elev,branch,lat)
    if m is None: return None
    A,tru=m
    rp=lambda rho,x:(lambda el:el['a']*(1-el['e']))(J.rv2el(*J.state(rho,x,A)))
    xs_=np.linspace(0.5,6000,1200); D=np.array([(lambda B,C:B*B-2*C)(*J.B_C(x,A)) for x in xs_]); rmax=xs_[D>0].max()
    rhos=np.linspace(1,rmax-0.5,80); area=0; dA=0; loos=0; tight=0; ecc=[]; dr=rhos[1]-rhos[0]; shifts=[]
    for rho in rhos:
        B,C=J.B_C(rho,A); Dd=B*B-2*C; lo,hi=-B-np.sqrt(Dd),-B+np.sqrt(Dd)
        xs=np.linspace(lo,hi,120)[1:-1]; gs=np.array([rp(rho,x)-rmin for x in xs]); area+=np.mean(gs>=0)*(hi-lo)*dr
        for k in np.where(np.diff(np.sign(gs))!=0)[0]:
            x=brentq(lambda y:rp(rho,y)-rmin,xs[k],xs[k+1],xtol=1e-10)
            r0,v0=J.state(rho,x,A); el=J.rv2el(r0,v0); ecc.append(el['e'])
            if el['e']>=0.999: continue
            dlt=J.predicted_min_radius_general(r0,v0,N=32,M=2048)-rmin
            hh=1e-5; drp=(rp(rho,x+hh)-rp(rho,x-hh))/(2*hh)
            s=-dlt/drp                      # shift of boundary in rho-dot
            inside_dir=np.sign(gs[k+1]-gs[k])  # admissible side: +1 above, -1 below
            tighter = (s*inside_dir)>0
            tight+=tighter; loos+=(not tighter); dA+=abs(s)*dr*(1 if tighter else -1); shifts.append(abs(s)*1e3)
    r0,v0=tru['r'],tru['v']; el=J.rv2el(r0,v0)
    return dict(h=h,i=i0,elev=elev,branch=branch,lat=float(np.degrees(lat)),area=area,net_excluded_pct=100*dA/area if area>0 else None,
                n_tight=int(tight),n_loose=int(loos),e_min=float(min(ecc)) if ecc else None,e_med=float(np.median(ecc)) if ecc else None,
                shift_med=float(np.median(shifts)) if shifts else None,
                true_kep=el['a']*(1-el['e'])-J.RE,true_pred=J.predicted_min_radius_general(r0,v0)-J.RE)
if __name__=='__main__':
    args=[(h,i,el,b,lat) for h in (400,600,900,1200,1500) for i in (28.5,51.6,75.0,98.0) for el in (30.0,60.0) for b in (0,1) for lat in (0.0,np.radians(-17.83))]
    with Pool(2) as p: out=p.map(analyse,args,chunksize=2)
    out=[o for o in out if o]; json.dump(out,open('population.json','w'),indent=1,default=float); print('done',len(out))
