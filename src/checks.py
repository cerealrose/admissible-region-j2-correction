import numpy as np, json, j2ar as J
from scipy.optimize import brentq
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.3,'font.family':'serif','mathtext.fontset':'dejavuserif'})
res={}
# --- energy edge: exact edge shift vs 2 dE / Delta0'
D0=lambda rho: (lambda B,C: B*B-2*C)(*J.B_C(rho))
e0=brentq(D0,8000,8800,xtol=1e-12); e1=brentq(lambda r: D0(r)-2*J.dE(r),8000,8800,xtol=1e-12)
h=1e-3; dD=(D0(e0+h)-D0(e0-h))/(2*h)
res['edge']=dict(rho_edge0=e0,rho_edge1=e1,shift_exact_km=e1-e0,shift_pred_km=2*J.dE(e0)/dD,dE=J.dE(e0),dDelta=dD)
print('edge',res['edge'])
# --- sextic check with corrected coefficients
def sextic(a,e,i,w):
    s=np.sin(i)**2; c,sn=np.cos(w),np.sin(w)
    return [sn, 2*(4*s*(1-e)+4*s*c+c), -(28*s-1)*sn, -4*(10*s-1)*c, (28*s-1)*sn, 2*(-4*s*(1-e)+4*s*c+c), -sn]
worst=0
for a,e,i0,w0 in [(7000,.01,45,30),(7000,.03,63.4,110),(7200,.015,98,250),(26560,.02,55,10)]:
    i,w=np.radians(i0),np.radians(w0)
    rts=np.roots(sextic(a,e,i,w)); rts=rts[np.abs(rts.imag)<1e-9].real
    us=2*np.arctan(rts); hh=1e-6
    der=[(J.delta_rp(u+hh,a,e,i,w)-J.delta_rp(u-hh,a,e,i,w))/(2*hh) for u in us]
    # compare extrema from roots (+ u=pi) with grid
    cand=np.r_[J.delta_rp(us,a,e,i,w),J.delta_rp(np.pi,a,e,i,w)]
    gmin,gmax=J.drp_extremes(a,e,i,w)
    worst=max(worst,max(abs(np.array(der))),abs(cand.min()-gmin),abs(cand.max()-gmax))
    print('sextic',a,e,i0,w0,'nreal',len(rts),'max|d drp/du| at roots',max(abs(np.array(der))),'min diff',cand.min()-gmin,'max diff',cand.max()-gmax)
res['sextic_worst']=float(worst)
# --- min-r validation summary
m=json.load(open('minr.json'))
def grp(r):
    if r['a']<8000: return 'LEO, e>=0.01' if r['e']>=0.01 else 'LEO, e<0.01'
    return 'MEO' if r['a']<30000 else 'GEO'
tab={}
for r in m:
    g=grp(r); tab.setdefault(g,[]).append(r)
summ=[]
for g in ['LEO, e>=0.01','LEO, e<0.01','MEO','GEO']:
    R=tab[g]; pe=np.array([x['pred_r']-x['minr'] for x in R]); ke=np.array([x['kep']-x['minr'] for x in R]); be=np.array([x['pred_rp']-x['minr'] for x in R])
    summ.append(dict(group=g,n=len(R),pred_max=float(abs(pe).max()),pred_rms=float(np.sqrt(np.mean(pe**2))),kep_lo=float(ke.min()),kep_hi=float(ke.max()),bound_lo=float(be.min()),bound_hi=float(be.max())))
    print(summ[-1])
res['minr']=summ
# --- Fig 4
d=json.load(open('worked_intervals.json')); w=json.load(open('worked.json'))
rho=np.array([r['rho'] for r in d])
fig,ax=plt.subplots(1,2,figsize=(10,4))
rr=np.linspace(1,8731.9,3000); BC=np.array([J.B_C(x) for x in rr]); Dd=BC[:,0]**2-2*BC[:,1]; ok=Dd>0
ax[0].plot(rr[ok],-BC[ok,0]-np.sqrt(Dd[ok]),'k',lw=1.2,label='energy boundary (two-body)'); ax[0].plot(rr[ok],-BC[ok,0]+np.sqrt(Dd[ok]),'k',lw=1.2)
L=np.array([r['I_kep'][0][0] if r['I_kep'] else np.nan for r in d]); H=np.array([r['I_kep'][-1][1] if r['I_kep'] else np.nan for r in d])
ax[0].fill_between(rho,L,H,color='C0',alpha=.3,lw=0,label='Keplerian admissible region')
m_=np.array([bool(r['I_kep']) and r['I_kep'][0][0]>r['lo0']+1e-9 for r in d])
ax[0].plot(rho[m_],L[m_],color='C0',lw=1.8,label=r'perigee boundary, $r_p(t_0)=r_{\min}$')
fold=np.array([bool(r['I_kep']) and r['I_kep'][-1][1]<r['hi0']-1e-9 for r in d]); ax[0].plot(rho[fold],H[fold],color='C0',lw=1.8)
ax[0].set_xlabel(r'$\rho$ (km)'); ax[0].set_ylabel(r'$\dot\rho$ (km/s)'); ax[0].legend(fontsize=8,loc='lower left')
ax[0].set_title('(a) synthetic LEO attributable, $r_{\\min}=R_\\oplus+100$ km',fontsize=10,loc='left')
sel=[r for r in w if 5420<r['rho']<=7540 and r.get('kep') is not None and np.isfinite(r['kep'])]
x=np.array([r['rho'] for r in sel])
for k,c,lab in [('pred','C3',r'min-radius predictor, $\hat r_{\min}=r_{\min}$'),('pad','C1',r'epoch-free padding, $r_p-\Sigma=r_{\min}$'),('unanch','C7',r'unanchored rule, $r_p(t_0)+\min_u\delta r_p=r_{\min}$')]:
    ax[1].plot(x,1e3*np.array([r[k]-r['kep'] for r in sel]),color=c,label=lab)
xe=np.array([r['rho'] for r in w if r.get('hi1') and r['rho']<=8600]); ye=np.array([1e3*(r['hi1']-r['hi0']) for r in w if r.get('hi1') and r['rho']<=8600])
ax[1].plot(xe,ye,'k--',lw=1,label=r'energy boundary shift, upper branch')
ax[1].set_xlabel(r'$\rho$ (km)'); ax[1].set_ylabel(r'$\Delta\dot\rho$ (m/s)'); ax[1].legend(fontsize=7.5,loc='center right',bbox_to_anchor=(1,0.62))
ax[1].set_title(r'(b) boundary shift relative to two-body',fontsize=10,loc='left')
fig.tight_layout(); fig.savefig('../figures/worked_example_boundaries.png',dpi=200)
json.dump(res,open('checks.json','w'),indent=1,default=float)
