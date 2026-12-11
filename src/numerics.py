"""Cases T3, T4 and T5 feed Tables B2, B3 and S1 of the revised manuscript. Initial osculating state: Omega=omega=nu0=0.
Measurement: peak-to-peak of r_p(t)=a(1-e) over the 2nd of 3 integrated orbits."""
import numpy as np, json, j2ar as J
def run(a,e,i0,field='j2',w=0.0):
    i=np.radians(i0); r,v=J.coe2rv(a,e,i,w,0.0); T=2*np.pi*np.sqrt(a**3/J.MU)
    t,Y=J.propagate(r,v,3*T,6001,field); el=J.elements_series(Y); m=(t>=T)&(t<=2*T)
    return t,el,m,T
def ana_pp(a,e,i0,w=0.0):
    v=J.delta_rp(J._UGRID,a,e,np.radians(i0),w); return v.max()-v.min()
out={}
cases=[('T3',7000,.010,45.0),('T3',7000,.050,63.4),('T3',7000,.001,90.0),
       ('T4',26560,.010,55.0),('T4',26560,.020,55.0),('T4',20000,.010,63.4),('T4',42164,.010,5.0),('T4',42164,.050,10.0),
       ('T5',7000,.0005,90.0),('T5',7000,.001,90.0),('T5',7000,.002,90.0),('T5',7000,.005,90.0),('T5',7000,.010,90.0),('T5',7000,.020,90.0),('T5',7000,.050,90.0)]
rows=[]
for tab,a,e,i0 in cases:
    res={}
    for field in ('j2','zonal'):
        t,el,m,T=run(a,e,i0,field); rp=el['a'][m]*(1-el['e'][m]); res[field]=rp.max()-rp.min()
    an=ana_pp(a,e,i0)
    row=dict(tab=tab,a=a,e=e,i=i0,ana=an,num=res['j2'],err=100*(an-res['j2'])/res['j2'],
             num6=res['zonal'],err6=100*(an-res['zonal'])/res['zonal'],ratio=e/(J.J2*(J.RE/a)**2))
    rows.append(row); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in row.items()})
out['rows']=rows
# Sec 5.4: e(t) ranges and non-singular vector form
vec=[]
for e0 in [1e-2,5e-3,2e-3,1e-3,5e-4,1e-6]:
    a=7000; i=np.radians(90); t,el,m,T=run(a,e0,90.0)
    E=el['e'][m]; rp=el['a'][m]*E*0-el['a'][m]*E+el['a'][m]; U=el['u'][m]
    abar=a-J.delta_a(0.0,a,i); dk0,dh0=J.delta_evec(0.0,a,i)
    pv=J.rp_vector_form(U,abar,e0-dk0,0-dh0,i)
    ps=(a-J.delta_a(0.0,a,i)*(1-e0)+0)  # scalar: rpbar = rp0 - drp(u0)
    rp0=a*(1-e0); rpbar=rp0-J.delta_rp(0.0,a,e0,i,0.0)
    psc=rpbar+J.delta_rp(U,a,e0,i,0.0)
    d=dict(e0=e0,emin=E.min(),emax=E.max(),num_pp=rp.max()-rp.min(),
           vec_pp=pv.max()-pv.min(),sca_pp=psc.max()-psc.min(),
           vec_rms=float(np.sqrt(np.mean((pv-rp)**2))),sca_rms=float(np.sqrt(np.mean((psc-rp)**2))),
           num_min=rp.min(),vec_min=pv.min(),sca_min=psc.min())
    # e-vector short-period check: numeric (k,h) minus mean vs analytic
    dk,dh=J.delta_evec(U,a,i); ek=el['ek'][m]; eh=el['eh'][m]
    d['evec_rms_resid']=float(np.sqrt(np.mean((ek-ek.mean()-dk)**2+(eh-eh.mean()-dh)**2)))
    d['evec_rms_signal']=float(np.sqrt(np.mean(dk**2+dh**2)))
    vec.append(d); print({k:(f'{v:.4g}') for k,v in d.items()})
out['vec']=vec
json.dump(out,open('numerics.json','w'),indent=1)
