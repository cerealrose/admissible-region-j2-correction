import numpy as np, json, j2ar as J
from scipy.optimize import brentq
A=json.load(open('att_leo.json')); A={k:(np.array(v) if isinstance(v,list) else v) for k,v in A.items() if k!='truth'}
D0=lambda r:(lambda B,C:B*B-2*C)(*J.B_C(r,A)); dE=lambda r:J.dE(r,A)
res={}
e0=brentq(D0,900,1000,xtol=1e-13); e1=brentq(lambda r:D0(r)-2*dE(r),900,1000,xtol=1e-13)
h=1e-4; dD=(D0(e0+h)-D0(e0-h))/(2*h)
res['edge']=dict(rho0=e0,rho1=e1,exact=e1-e0,pred=2*dE(e0)/dD,dE=dE(e0),dD=dD)
print(res['edge'])
# Table A1 convergence at interior rho
rho=693.0; B,C=J.B_C(rho,A); D=B*B-2*C; dEv=dE(rho); rows=[]
for lam in [1,0.5,0.25,0.125]:
    ex=-B+np.sqrt(D-2*lam*dEv); fo=-B+np.sqrt(D)-lam*dEv/np.sqrt(D); rows.append((lam,abs(ex-fo)))
res['conv']=[(l,r,(rows[k-1][1]/r if k else None)) for k,(l,r) in enumerate(rows)]
print(res['conv'], 'Delta0',D,'dE',dEv)
# Table A2 approach to edge
tab=[]
for d in [100,30,10,3,1,0.3,0.1]:
    r=e0-d; B,C=J.B_C(r,A); D=B*B-2*C; de=dE(r)
    ex=-B+np.sqrt(D-2*de); fo=-B+np.sqrt(D)-de/np.sqrt(D); res_=ex-fo
    tab.append(dict(rho=r,D=D,dE=de,resid=res_,ratio=res_/D**-1.5,x=2*de/D,dE2=-de**2/2))
    print({k:float('%.4g'%v) for k,v in tab[-1].items()})
res['edge_table']=tab
# energy boundary shift across region
rr=np.linspace(1,e0-1,400); sh=[]
for r in rr:
    B,C=J.B_C(r,A); D=B*B-2*C; sh.append((np.sqrt(D-2*dE(r))-np.sqrt(D))*1e3)
res['eshift_ms']=[float(min(sh)),float(max(sh))]; print('energy shift m/s',res['eshift_ms'])
json.dump(res,open('energy.json','w'),indent=1,default=float)
