import numpy as np, json
d=json.load(open('worked_intervals.json')); dr=2.0
def meas(I): return sum(b-a for a,b in I)
def inter(I,K):
    s=0
    for a,b in I:
        for c,e in K: s+=max(0,min(b,e)-max(a,c))
    return s
res={}
A_K=sum(meas(r['I_kep']) for r in d)*dr; res['A_K']=A_K; res['A_E']=sum(r['hi0']-r['lo0'] for r in d)*dr
act=[r['rho'] for r in d if r['I_kep'] and (len(r['I_kep'])>1 or r['I_kep'][0][0]>r['lo0']+1e-9 or r['I_kep'][-1][1]<r['hi0']-1e-9)]
res['active']=[min(act),max(act)]
for k in ['pred','pad','unanch']:
    lost=sum(meas(r['I_kep'])-inter(r['I_kep'],r['I_'+k]) for r in d)*dr
    gain=sum(meas(r['I_'+k])-inter(r['I_'+k],r['I_kep']) for r in d)*dr
    # perigee-only reclassification: compare against Kepler perigee but corrected energy (isolate)
    sh=[]
    for r in d:
        if 5420<r['rho']<=7540 and r.get(k) not in (None,) and r.get('kep') not in (None,) and np.isfinite(r[k]) and np.isfinite(r['kep']):
            sh.append((r[k]-r['kep'])*1e3)
    sh=np.array(sh)
    res[k]=dict(lost_pct=lost/A_K*100,gain_pct=gain/A_K*100,shift_ms=[float(sh.min()),float(sh.max()),float(np.median(sh))])
    print(k,res[k])
# energy shift on the admissible (upper) branch, rho in active range and beyond
es=[(r['hi1']-r['hi0'])*1e3 for r in d if r.get('hi1') and r['rho']<=8600]
res['eshift_ms']=[float(min(es)),float(max(es))]
# onset of fold
on=[r['rho'] for r in d if r['I_kep']]; res['onset_kep']=min(on)
on=[r['rho'] for r in d if r['I_pred']]; res['onset_pred']=min(on)
print(res)
json.dump(res,open('worked_summary.json','w'),indent=1)
