import numpy as np, json, j2ar as J, bnd
A0=json.load(open('att_leo.json')); A={k:(np.array(v) if isinstance(v,list) else v) for k,v in A0.items() if k!='truth'}
out={}
d=json.load(open('worked2.json')); b=json.load(open('worked2_boundary.json'))
bp=np.array(b['bp']); sh=np.array(b['sh'])
# points with all three shifts
P=[]
for (rho,x),(r_,side_,s_) in zip(bp,sh):
    side = 1 if side_==0 else -1     # lower branch: admissible above
    p=bnd.point(A,rho,x,side); p['exact_j2']=abs(s_)/1e3*np.sign(p.get('t_j2',0)); P.append(p)
json.dump(P,open('worked3_points.json','w'),default=float)
def stats(sel,key):
    t=np.array([p[key] for p in sel if key in p])*1e3
    return dict(n=len(t),med_abs=float(np.median(np.abs(t))),p10=float(np.percentile(np.abs(t),10)),p90=float(np.percentile(np.abs(t),90)),
                tight=int(np.sum(t>0)),loose=int(np.sum(t<0)),net_area=float(np.sum(t)/1e3*1.0))
# region areas, uncapped and capped, and (a,e) prior mass
AK=0; AKc=0; mass=0
def ae(rho,x):
    el=J.rv2el(*J.state(rho,x,A)); return el['a'],el['e']
for r in d:
    for lo,hi in r['I_kep']:
        xs=np.linspace(lo,hi,42)[1:-1]; w=(hi-lo)/40
        for x in xs:
            a,e=ae(r['rho'],x); AK+=w
            if e<1 and a*(1+e)<=bnd.CAP:
                AKc+=w; h=1e-4
                a1,e1=ae(r['rho']+h,x); a2,e2=ae(r['rho']-h,x); a3,e3=ae(r['rho'],x+h); a4,e4=ae(r['rho'],x-h)
                Jac=abs(((a1-a2)*(e3-e4)-(a3-a4)*(e1-e2))/(4*h*h)); mass+=Jac*w
out['A_K']=AK; out['A_Kcap']=AKc
capped=[p for p in P if p['ra']<=bnd.CAP]
for key in ('t_j2','t_ell','t_both'):
    s_all=stats(P,key); s_cap=stats(capped,key)
    s_all['net_pct']=100*s_all['net_area']/AK; s_cap['net_pct']=100*s_cap['net_area']/AKc
    out[key]=dict(all=s_all,cap=s_cap)
# prior-weighted (uniform in a,e) reclassified mass, capped region
wm=0
for p in capped:
    rho,x=p['rho'],p['x']; h=1e-4
    a1,e1=ae(rho+h,x); a2,e2=ae(rho-h,x); a3,e3=ae(rho,x+h); a4,e4=ae(rho,x-h)
    Jac=abs(((a1-a2)*(e3-e4)-(a3-a4)*(e1-e2))/(4*h*h)); wm+=p['t_j2']*1.0*Jac
out['prior_ae_net_pct']=100*wm/mass
# e split
for lab,lo,hi in [('e<0.1',0,0.1),('0.1-0.5',0.1,0.5),('0.5-cap',0.5,1.0)]:
    sel=[p for p in capped if lo<=p['e']<hi]
    if sel: out['split_'+lab]=stats(sel,'t_j2')
# like-for-like raise and per-km rate (one-step)
dinv=np.array([1/abs(p['drp']) for p in capped])
out['rate_pct_per_km']=float(100*np.sum(dinv)/AKc)
kep_over=np.array([p['g_j2'] for p in capped])   # predictor minus rmin = r*-rp0 at boundary
out['kep_overestimate_km']=[float(-kep_over.max()),float(-kep_over.min())]
out['raise_cover_pct']=float(100*(-kep_over.min())*np.sum(dinv)/AKc)
out['equiv_raise_km']=float(out['t_j2']['cap']['net_area']/(np.sum(dinv)))
# conservative variants
eps=0.13
out['eps_pct']=float(100*eps*np.sum(dinv)/AKc)
# latitude
lat=np.array([p['lat'] for p in P]); out['lat_range']=[float(lat.min()),float(lat.max())]
print(json.dumps(out,indent=1))
json.dump(out,open('worked3.json','w'),indent=1,default=float)
