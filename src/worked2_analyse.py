import numpy as np, json, j2ar as J
A=json.load(open('att_leo.json')); tr=A['truth']; A={k:(np.array(v) if isinstance(v,list) else v) for k,v in A.items() if k!='truth'}
d=json.load(open('worked2.json')); dr=1.0
def meas(I): return sum(b-a for a,b in I)
def inter(I,K): return sum(max(0,min(b,e)-max(a,c)) for a,b in I for c,e in K)
res={}
AK=sum(meas(r['I_kep']) for r in d)*dr; res['A_K']=AK
for k in ['I_pred','I_kepE']:
    lost=sum(meas(r['I_kep'])-inter(r['I_kep'],r[k]) for r in d)*dr; gain=sum(meas(r[k])-inter(r[k],r['I_kep']) for r in d)*dr
    res[k]=dict(lost=lost/AK*100,gain=gain/AK*100)
# perigee-only effect: compare I_pred with I_kepE (same corrected energy limits)
lost=sum(meas(r['I_kepE'])-inter(r['I_kepE'],r['I_pred']) for r in d)*dr; gain=sum(meas(r['I_pred'])-inter(r['I_pred'],r['I_kepE']) for r in d)*dr
res['perigee_only']=dict(lost=lost/AK*100,gain=gain/AK*100)
# boundary points: endpoints of I_kep not on energy curve
bp=[];sh=[]
for r in d:
    if not r['I_kep'] or r['L0'] is None: continue
    for iv,ivp in zip(r['I_kep'],r['I_pred']) if len(r['I_kep'])==len(r['I_pred']) else []:
        for j in (0,1):
            x=iv[j]; edge=r['L0'][j]
            if abs(x-edge)>1e-6:
                bp.append((r['rho'],x)); sh.append((r['rho'],j,(ivp[j]-x)*1e3))
bp=np.array(bp); sh=np.array(sh)
ecc=[];rad=[]
for rho,x in bp:
    el=J.rv2el(*J.state(rho,x,A)); ecc.append(el['e']); rad.append(np.linalg.norm(J.state(rho,x,A)[0]))
ecc=np.array(ecc); res['boundary']=dict(n=len(bp),rho=[float(bp[:,0].min()),float(bp[:,0].max())],e=[float(ecc.min()),float(ecc.max())],r=[float(min(rad)),float(max(rad))],
   shift=[float(sh[:,2].min()),float(sh[:,2].max()),float(np.median(sh[:,2]))],shift_abs_max=float(abs(sh[:,2]).max()),
   frac_tighter=float(np.mean(sh[:,2]*np.where(sh[:,1]==0,1,-1)>0)))
# fraction of Kepler AR with e<0.02/0.05 by sampling
rng=np.random.default_rng(1); n=c2=c5=0
while n<20000:
    r=d[rng.integers(len(d))]
    if not r['I_kep']: continue
    L=[b-a for a,b in r['I_kep']]; tot=sum(L)
    if tot<=0: continue
    if rng.uniform()>tot/16: continue
    k=rng.choice(len(L),p=np.array(L)/tot); a_,b_=r['I_kep'][k]; x=rng.uniform(a_,b_)
    el=J.rv2el(*J.state(r['rho'],x,A)); n+=1; c2+=el['e']<0.02; c5+=el['e']<0.05
res['frac_e002']=c2/n; res['frac_e005']=c5/n
# true object classification
r0,v0=J.state(tr['rho'],tr['rhod'],A); el=J.rv2el(r0,v0)
res['truth']=dict(rp_kep=el['a']*(1-el['e'])-J.RE,e=el['e'],pred=J.predicted_min_radius_general(r0,v0)-J.RE,true=J.true_min_radius(r0,v0)[0]-J.RE)
print(json.dumps(res,indent=1))
# spot validation at 12 boundary points
idx=np.linspace(0,len(bp)-1,12).astype(int); val=[]
for k in idx:
    rho,x=bp[k]; r0,v0=J.state(rho,x,A); rs,_=J.true_min_radius(r0,v0); pg=J.predicted_min_radius_general(r0,v0); el=J.rv2el(r0,v0)
    val.append(dict(rho=rho,rd=x,e=el['e'],kep=el['a']*(1-el['e'])-rs,pred=pg-rs)); print(val[-1])
res['spot']=val
json.dump(res,open('worked2_summary.json','w'),indent=1,default=float)
json.dump(dict(sh=sh.tolist(),bp=bp.tolist(),ecc=ecc.tolist()),open('worked2_boundary.json','w'))
