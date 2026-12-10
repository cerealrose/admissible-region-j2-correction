import numpy as np, json, j2ar as J
u=np.linspace(0,2*np.pi,3601); out=[]
for a,e,i0 in [(7000,.010,45.0),(7000,.020,45.0),(7000,.010,63.4),(7200,.015,98.0),(26560,.010,55.0),(42164,.010,5.0)]:
    i=np.radians(i0); S=[];Sp=[]
    for w in np.radians(np.arange(0,360,2.0)):
        rp=J.rp_vector_form(u,a,e*np.cos(w),e*np.sin(w),i); rr=J.radius_curve(u,a,e*np.cos(w),e*np.sin(w),i)
        Sp.append(rp.max()-rr.min())
        v=J.delta_rp(u,a,e,i,w); S.append(v.max()-v.min())
    out.append(dict(a=a,e=e,i=i0,S0=S[0],Smin=min(S),Smax=max(S),Sp0=Sp[0],Spmin=min(Sp),Spmax=max(Sp)))
    print({k:round(v,2) for k,v in out[-1].items()})
json.dump(out,open('padding.json','w'),indent=1)
