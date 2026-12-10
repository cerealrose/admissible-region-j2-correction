import numpy as np, json, j2ar as J
rng=np.random.default_rng(11); rows=[]
cases=[(7000,.01,45),(7000,.02,63.4),(7000,.03,98),(7000,.05,63.4),(7000,.001,90),(7000,.0003,51.6),(6800,1e-5,51.6),(7200,.015,98),(26560,.01,55),(42164,.01,5),(42164,.0002,0.1)]
for a0,e0,i0 in cases:
  for rep in range(4):
    i=np.radians(i0); w=rng.uniform(0,2*np.pi); nu0=rng.uniform(0,2*np.pi)
    r,v=J.coe2rv(a0,e0,i,w,nu0,Om=rng.uniform(0,2*np.pi)); T=2*np.pi*np.sqrt(a0**3/J.MU)
    t,Y=J.propagate(r,v,T,6001); el=J.elements_series(Y)
    rn=np.linalg.norm(Y[:3],axis=0); rpt=el['a']*(1-el['e'])
    e0d={k:el[k][0] for k in el}
    pr=J.predicted_min_radius(e0d); pp=J.predicted_min_rp(e0d)
    kep=rpt[0]
    rows.append(dict(a=a0,e=e0,i=i0,minr=rn.min(),pred_r=pr,minrp=rpt.min(),pred_rp=pp,kep=kep))
    print(f"a={a0:<6} e={e0:<7} i={i0:<5} | min r err {pr-rn.min():+6.3f} | min rp err {pp-rpt.min():+6.3f} | Kepler rp0 - min r {kep-rn.min():+7.2f} | pred_rp - min r {pp-rn.min():+7.2f}")
json.dump(rows,open('minr.json','w'),indent=1,default=float)
e=np.array([[r['pred_r']-r['minr'],r['kep']-r['minr'],r['pred_rp']-r['minr']] for r in rows])
print('max|pred r err|',abs(e[:,0]).max(),' Kepler err range',e[:,1].min(),e[:,1].max(),' pred_rp - minr range',e[:,2].min(),e[:,2].max())
