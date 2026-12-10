import numpy as np, json, time, j2ar as J
from scipy.optimize import brentq
A0=json.load(open('att_leo.json')); tr=A0['truth']
def att(**kw):
    A={k:(np.array(v) if isinstance(v,list) else v) for k,v in A0.items() if k!='truth'}; A.update(kw); return A
A=att(); rmin=J.RE+100; out={}
d=json.load(open('worked2.json')); b=json.load(open('worked2_boundary.json'))
sh=np.array(b['sh']); bp=np.array(b['bp']); ecc=np.array(b['ecc'])
# (a) distribution and scaled normal displacement
a_=np.abs(sh[:,2]); out['shift_pct']=dict(p10=float(np.percentile(a_,10)),p50=float(np.median(a_)),p90=float(np.percentile(a_,90)))
rho_ext=[min(r['rho'] for r in d if r['I_kep']),987.87]; L=rho_ext[1]-rho_ext[0]
yr=[iv for r in d for I in r['I_kep'] for iv in I]; V=max(yr)-min(yr)
dn=[]
for j in (0,1):
    m=sh[:,1]==j; x=sh[m,0]; y=bp[m,1]; o=np.argsort(x); x,y,dy=x[o],y[o],sh[m,2][o]/1e3
    slope=np.gradient(y,x)*(L/V)
    dn.append(np.abs(dy/V)/np.sqrt(1+slope**2))
dn=np.concatenate(dn); out['normal']=dict(L=L,V=V,max=float(dn.max()),p50=float(np.median(dn)),max_km_equiv=float(dn.max()*L))
# energy: scaled normal displacement at edge = drho_edge/L
out['energy_edge_scaled']=0.2075/L
# one-step boundary update vs root-found; timing
def rp(rho,x):
    el=J.rv2el(*J.state(rho,x,A)); return el['a']*(1-el['e'])
def g_pred(rho,x):
    r,v=J.state(rho,x,A); return J.predicted_min_radius_general(r,v,N=32,M=2048)
idx=np.arange(0,len(bp),max(1,len(bp)//40)); errs=[]
for k in idx:
    rho,x=bp[k]; h=1e-4
    drp=(rp(rho,x+h)-rp(rho,x-h))/(2*h)
    step=-(g_pred(rho,x)-rmin)/drp
    exact=sh[k,2]/1e3
    errs.append(step-exact)
out['onestep_err_ms']=float(np.max(np.abs(errs))*1e3)
# timings for a 300-step trace
rhos=np.linspace(700,960,300)
def kep_root(rho):
    B,C=J.B_C(rho,A); D=B*B-2*C; lo,hi=-B-np.sqrt(D),-B+np.sqrt(D)
    xs=np.linspace(lo,hi,40)[1:-1]; gs=np.array([rp(rho,x)-rmin for x in xs]); k=np.where(np.diff(np.sign(gs))!=0)[0]
    return [brentq(lambda x:rp(rho,x)-rmin,xs[i],xs[i+1],xtol=1e-9) for i in k]
t=time.time(); roots=[kep_root(r) for r in rhos]; tk=time.time()-t
t=time.time()
for r,R in zip(rhos,roots):
    for x in R:
        h=1e-4; drp=(rp(r,x+h)-rp(r,x-h))/(2*h); _=-(g_pred(r,x)-rmin)/drp
t1=time.time()-t
t=time.time()
for r,R in zip(rhos[:30],roots[:30]):
    for x in R:
        try: brentq(lambda y:g_pred(r,y)-rmin,x-0.05,x+0.05,xtol=1e-9)
        except ValueError: pass
t2=(time.time()-t)*10
out['timing_s']=dict(kepler_trace=tk,onestep=t1,rootfind=t2,nroots=sum(len(R) for R in roots))
print(out['timing_s'],out['onestep_err_ms'])
# (b) noise comparison
arc_cases=[('10 s, 11 obs, 1 arcsec',1.0,11,1.0),('5 s, 6 obs, 2 arcsec',2.0,6,1.0)]
nz=[]
for lab,sig_as,Nobs,dt in arc_cases:
    s=np.radians(sig_as/3600); sa=s/np.sqrt(Nobs); sr=s*np.sqrt(12/(Nobs*(Nobs**2-1)))/dt
    de=A['de']
    pert={'al':sa/np.cos(de),'de':sa,'ald':sr/np.cos(de),'ded':sr}
    sig=[]
    for k in idx[::2]:
        rho,x=bp[k]; j=int(sh[k,1]); var=0
        for key,dv in pert.items():
            Ap=att(**{key:A[key]+dv})
            B,C=J.B_C(rho,Ap); D=B*B-2*C
            if D<=0: var=np.nan; break
            f=lambda y:(lambda el:el['a']*(1-el['e'])-rmin)(J.rv2el(*J.state(rho,y,Ap)))
            try: xn=brentq(f,x-0.3,x+0.3,xtol=1e-10)
            except ValueError: var=np.nan; break
            var+=(xn-x)**2
        sig.append(np.sqrt(var)*1e3)
    sig=np.array(sig); sig=sig[np.isfinite(sig)]
    nz.append(dict(case=lab,sig_rate_rad_s=float(sr),med=float(np.median(sig)),p10=float(np.percentile(sig,10)),p90=float(np.percentile(sig,90))))
    print(nz[-1])
out['noise']=nz
# energy term noise: 1-sigma change of E at true point for case 1
# (c) raise r_min
def area_with(rm):
    tot=0
    for r in d:
        if r['L0'] is None: continue
        rho=r['rho']; lo,hi=r['L0']; xs=np.linspace(lo,hi,200)[1:-1]
        gs=np.array([rp(rho,x)-rm for x in xs]); tot+=np.mean(gs>=0)*(hi-lo)
    return tot
base=area_with(rmin)
out['raise']={str(dh):float((base-area_with(rmin+dh))/base*100) for dh in (6.0,12.2)}
print('raise',out['raise'])
# (g) apogee along boundary
ra=[]
for rho,x in bp:
    el=J.rv2el(*J.state(rho,x,A)); ra.append(el['a']*(1+el['e']))
ra=np.array(ra); out['apogee']=dict(frac_gt_1e5=float(np.mean(ra>1e5)),frac_gt_lunar=float(np.mean(ra>384400)),max=float(ra.max()))
# (i) J3-J6 in delta E
import sympy as sp
x,y,z=sp.symbols('x y z'); r_=sp.sqrt(x*x+y*y+z*z); s_=z/r_
U=0
for n,Jn in J.JN.items():
    if n>2: U+= J.MU/r_*Jn*(J.RE/r_)**n*sp.legendre(n,s_)
Uh=sp.lambdify((x,y,z),U)
rat=[]
for rho in np.linspace(680,987,50):
    rv=J.state(rho,0,A)[0]; rat.append(abs(Uh(*rv))/abs(J.dE(rho,A)))
out['J36_over_J2_dE']=float(max(rat)); print('J3-6/J2 in dE max',max(rat))
json.dump(out,open('review3_worked.json','w'),indent=1)
print(json.dumps(out,indent=1))
