import numpy as np, j2ar as J
cases=[(7000,.01,45),(7000,.05,63.4),(7000,.02,90),(7000,.01,90),(26560,.02,55),(42164,.05,10)]
for a,e,i0 in cases:
    i=np.radians(i0); r,v=J.coe2rv(a,e,i,0,0); T=2*np.pi*np.sqrt(a**3/J.MU)
    t,Y=J.propagate(r,v,3*T,6001); el=J.elements_series(Y); m=(t>=T)&(t<=2*T)
    rp=el['a'][m]*(1-el['e'][m]); num=rp.max()-rp.min()
    v1=J.delta_rp(J._UGRID,a,e,i,0); pp1=v1.max()-v1.min()
    v2=J.delta_a(J._UGRID,a,i)*(1-e)-a*J.delta_e(J._UGRID,a,i,0); pp2=v2.max()-v2.min()
    print(a,e,i0,f"num {num:.2f}  O(e0) {pp1:.2f} ({100*(pp1-num)/num:+.1f}%)  with(1-e) {pp2:.2f} ({100*(pp2-num)/num:+.1f}%)")
