import numpy as np, j2ar as J, json
out=[]
for e0 in [1e-4,1e-5,1e-6]:
    a=7000;i=np.radians(90); r,v=J.coe2rv(a,e0,i,0,0); T=2*np.pi*np.sqrt(a**3/J.MU)
    t,Y=J.propagate(r,v,3*T,6001); el=J.elements_series(Y); m=(t>=T)&(t<=2*T)
    rp=el['a'][m]*(1-el['e'][m])
    abar=a-J.delta_a(0,a,i); dk,dh=J.delta_evec(0,a,i)
    pv=J.rp_vector_form(J._UGRID,abar,e0-dk,-dh,i); num=rp.max()-rp.min(); vp=pv.max()-pv.min()
    sc=J.delta_rp(J._UGRID,a,e0,i,0); sp=sc.max()-sc.min()
    out.append(dict(e0=e0,ratio=e0/(J.J2*(J.RE/a)**2),num=num,sca=sp,sca_err=100*(sp-num)/num,vec_err=100*(vp-num)/num))
    print(out[-1])
json.dump(out,open('t5extra.json','w'))
