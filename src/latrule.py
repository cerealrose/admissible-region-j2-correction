import json, numpy as np, j2ar as J
from population2 import make_att
from multiprocessing import Pool
d=json.load(open('population2.json'))
def job(r):
    m=make_att(r['hp'],r['e'],r['i'],r['elev'],r['branch'],np.radians(r['lat'])); A,_=m; res=[]
    for p in r['pts']:
        if 't_j2' not in p: continue
        r0,v0=J.state(p['rho'],p['x'],A); el=J.rv2el(r0,v0)
        res.append((np.sin(np.radians(p['lat']))**2, np.sin(el['i'])**2, p['t_j2'], el['e']))
    return res
with Pool(2) as pool: R=[x for rr in pool.map(job,d) for x in rr]
R=np.array(R); pred_tight=R[:,0]<0.5*R[:,1]; act=R[:,2]>0
print('rule sin^2 phi0 < sin^2 i /2 agrees with sign at %.2f%% of %d points'%(100*np.mean(pred_tight==act),len(R)))
for lo,hi in [(0,0.1),(0.1,0.3),(0.3,0.9)]:
    m=(R[:,3]>=lo)&(R[:,3]<hi); print('e %g-%g: n=%d agree %.2f%%'%(lo,hi,m.sum(),100*np.mean(pred_tight[m]==act[m])))
json.dump(dict(agree=float(np.mean(pred_tight==act)),n=len(R)),open('latrule.json','w'))
