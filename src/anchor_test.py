"""Validate epoch-anchored prediction of the minimum osculating perigee radius and of
min r(t) over one orbital period after the tracklet epoch, at random epoch phases."""
import numpy as np, json, j2ar as J
rng=np.random.default_rng(7); rows=[]
cases=[(7000,.01,45),(7000,.02,63.4),(7000,.03,98),(7000,.001,90),(7000,.0003,51.6),(7200,.015,98),(26560,.01,55),(42164,.01,5)]
for a0,e0,i0 in cases:
  for rep in range(3):
    i=np.radians(i0); w=rng.uniform(0,2*np.pi); nu0=rng.uniform(0,2*np.pi)
    r,v=J.coe2rv(a0,e0,i,w,nu0); T=2*np.pi*np.sqrt(a0**3/J.MU)
    t,Y=J.propagate(r,v,T,4001); el=J.elements_series(Y)
    rn=np.linalg.norm(Y[:3],axis=0); rp_t=el['a']*(1-el['e'])
    o=el; u0=o['u'][0]; a_=o['a'][0]
    # vector-form anchored prediction
    abar=a_-J.delta_a(u0,a_,i); dk0,dh0=J.delta_evec(u0,a_,i)
    ek=o['ek'][0]-dk0; eh=o['eh'][0]-dh0
    pred_vec=J.rp_vector_form(J._UGRID,abar,ek,eh,i).min()
    # scalar anchored
    rp0=rp_t[0]; ww=o['w'][0]; ee=o['e'][0]
    pred_sca=rp0-J.delta_rp(u0,a_,ee,i,ww)+J.min_drp(a_,ee,i,ww)
    old=rp0+J.min_drp(a_,ee,i,ww)            # unanchored worst case (corrected sign)
    row=dict(a=a0,e=e0,i=i0,w=np.degrees(w),u0=np.degrees(u0),rp0=rp0,num_min_rp=rp_t.min(),num_min_r=rn.min(),
             pred_vec=pred_vec,pred_sca=pred_sca,old=old)
    rows.append(row)
    print(f"a={a0} e={e0:<6} i={i0:<5} u0={np.degrees(u0):6.1f} | minr-rp0 {rn.min()-rp0:7.2f} | minrp-rp0 {rp_t.min()-rp0:7.2f} | vec err {pred_vec-rp_t.min():6.2f} sca err {pred_sca-rp_t.min():6.2f} unanch err {old-rp_t.min():6.2f} | minr-minrp {rn.min()-rp_t.min():6.2f}")
json.dump(rows,open('anchor.json','w'),indent=1,default=float)
