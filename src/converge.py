import numpy as np, json, j2ar as J, bnd
A0=json.load(open('att_leo.json')); A={k:(np.array(v) if isinstance(v,list) else v) for k,v in A0.items() if k!='truth'}
w=json.load(open('worked3.json')); AKc=w['A_Kcap']; res={}
for step in (8.0,4.0,2.0,1.0,0.5):
    rhos=np.arange(679.0,987.8,step); tot={'t_j2':0,'t_ell':0,'t_both':0}
    for rho in rhos:
        R,lim=bnd.roots_at(A,rho)
        for x,side in R:
            p=bnd.point(A,rho,x,side)
            if 'g_j2' not in p or p['ra']>bnd.CAP: continue
            for k in tot: tot[k]+=p[k]*step
    res[step]={k:100*v/AKc for k,v in tot.items()}; print(step,{k:'%.4f%%'%v for k,v in res[step].items()})
json.dump(res,open('converge.json','w'),indent=1)
