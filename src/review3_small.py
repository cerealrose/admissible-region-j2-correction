import numpy as np, json, j2ar as J
out={}
# (f) Sigma' max over omega across inclinations
u=np.linspace(0,2*np.pi,1441); rows=[]
for a in (6800,7000,7500):
    for i0 in range(0,181,15):
        i=np.radians(i0); best=0
        for w in np.radians(np.arange(0,360,5.0)):
            e=0.01; rp=J.rp_vector_form(u,a,e*np.cos(w),e*np.sin(w),i); rr=J.radius_curve(u,a,e*np.cos(w),e*np.sin(w),i)
            best=max(best,rp.max()-rr.min())
        rows.append((a,i0,best))
out['sigp']=rows
for a in (6800,7000,7500): print(a,[round(b,1) for aa,i,b in rows if aa==a])
# (h) near-circular predictor with secular omega-dot; shortcut vs r*
d=json.load(open('sweep.json')); res={}
for r in d:
    if r['e']>0.06: continue
    a0,e0,i0=r['a'],r['e'],np.radians(r['i'])
    rv=J.coe2rv(a0,e0,i0,r['w'],r['nu']); el=J.rv2el(*rv)
    abar,ek,eh=J.mean_from_epoch(el); u0=el['u']
    p=abar*(1-ek**2-eh**2); n=np.sqrt(J.MU/abar**3)
    wdot_n=0.75*J.J2*(J.RE/p)**2*(5*np.cos(i0)**2-1)   # d omega / d u
    uu=u0+np.linspace(0,2.2*np.pi,3001); dw=wdot_n*(uu-u0)
    ekr=ek*np.cos(dw)-eh*np.sin(dw); ehr=ek*np.sin(dw)+eh*np.cos(dw)
    dk,dh=J.delta_evec(uu,abar,i0); Ek,Eh=ekr+dk,ehr+dh
    rad=(abar+J.delta_a(uu,abar,i0))*(1-Ek**2-Eh**2)/(1+Ek*np.cos(uu)+Eh*np.sin(uu))
    pw=rad.min()
    sc=el['a']*(1-el['e'])+J.min_drp(el['a'],el['e'],i0,el['w'])   # shortcut
    key=(r['a'],r['e'],r['i']); res.setdefault(key,[]).append((r['predvec']-r['rstar'],pw-r['rstar'],sc-r['rstar']))
sm=[]
for k,v in res.items():
    v=np.array(v); sm.append(dict(case=k,nc=float(abs(v[:,0]).max()),nc_wdot=float(abs(v[:,1]).max()),short_lo=float(v[:,2].min()),short_hi=float(v[:,2].max())))
    print(k,'nc %.3f  nc+wdot %.3f  shortcut-r* [%.2f, %.2f]'%(sm[-1]['nc'],sm[-1]['nc_wdot'],sm[-1]['short_lo'],sm[-1]['short_hi']))
out['wdot']=sm
json.dump(out,open('review3_small.json','w'),indent=1)
