import numpy as np, json, j2ar as J, bnd
from scipy.optimize import brentq
from multiprocessing import Pool
WE=7.2921159e-5
def station(lat):
    q=J.RE*np.array([np.cos(lat),0,np.sin(lat)]); return q,np.cross([0,0,WE],q)
def make_att(hp,e,i0,elev,branch,lat):
    q,qd=station(lat); a=(J.RE+hp)/(1-e); i=np.radians(i0)
    for Om in np.radians(np.arange(-120,121,1.0)):
        for u in np.radians(np.arange(-90,91,1.0))+(0 if branch==0 else np.pi):
            nu=u-0.3   # omega fixed at 0.3 rad for eccentric objects
            r,v=J.coe2rv(a,e,i,0.3,nu,Om=Om); rv=r-q
            el=np.degrees(np.arcsin(rv@q/np.linalg.norm(rv)/J.RE))
            if abs(el-elev)<0.5:
                rho=np.linalg.norm(rv); uh=rv/rho; rvd=v-qd; rhod=uh@rvd; duh=(rvd-rhod*uh)/rho
                de=np.arcsin(uh[2]); al=np.arctan2(uh[1],uh[0])
                ua=np.array([-np.cos(de)*np.sin(al),np.cos(de)*np.cos(al),0]); ud=np.array([-np.sin(de)*np.cos(al),-np.sin(de)*np.sin(al),np.cos(de)])
                return dict(q=q,qd=qd,al=al,de=de,ald=duh@ua/np.cos(de)**2,ded=duh@ud),(r,v)
    return None
def analyse(args):
    hp,e,i0,elev,branch,latd=args
    m=make_att(hp,e,i0,elev,branch,np.radians(latd))
    if m is None: return None
    A,(rt,vt)=m
    xs_=np.linspace(0.5,8000,1600); D=np.array([(lambda B,C:B*B-2*C)(*J.B_C(x,A)) for x in xs_]); rmax=xs_[D>0].max()
    rhos=np.linspace(1,rmax-0.5,80); dr=rhos[1]-rhos[0]; pts=[]; area=0; areacap=0
    rp=bnd.rp_fun(A)
    for rho in rhos:
        R,lim=bnd.roots_at(A,rho)
        if lim is None: continue
        lo,hi=lim; xs=np.linspace(lo,hi,100)[1:-1]
        ok=[];okc=[]
        for x in xs:
            el=J.rv2el(*J.state(rho,x,A)); good=el['a']*(1-el['e'])>=bnd.RMIN; ok.append(good); okc.append(good and el['e']<1 and el['a']*(1+el['e'])<=bnd.CAP)
        area+=np.mean(ok)*(hi-lo)*dr; areacap+=np.mean(okc)*(hi-lo)*dr
        for x,side in R: pts.append(bnd.point(A,rho,x,side))
    # one-step validation: exact root of the J2-sphere predictor at 3 points
    val=[]
    good=[p for p in pts if 'g_j2' in p]
    for p in good[::max(1,len(good)//3)][:3]:
        f=lambda y:J.predicted_min_radius_general(*J.state(p['rho'],y,A),N=32,M=2048)-bnd.RMIN
        x0=p['x']; s=p['t_j2']*p['side']
        try:
            xe=brentq(f,x0+s-abs(s)*0.5-1e-4,x0+s+abs(s)*0.5+1e-4,xtol=1e-12); val.append((s,xe-x0))
        except ValueError: pass
    el=J.rv2el(rt,vt)
    return dict(hp=hp,e=e,i=i0,elev=elev,branch=branch,lat=latd,dr=dr,area=area,areacap=areacap,pts=pts,val=val,
                true=dict(kep=el['a']*(1-el['e'])-J.RE))
if __name__=='__main__':
    args=[(h,e,i,45.0,b,lat) for h in (400,600,900,1200,1500) for e in (0.001,0.1) for i in (28.5,51.6,75.0,98.0) for b in (0,1) for lat in (0.0,-17.83,60.0)]
    with Pool(2) as p: out=p.map(analyse,args,chunksize=2)
    out=[o for o in out if o]; json.dump(out,open('population2.json','w'),default=float); print('done',len(out))
