import numpy as np, json, j2ar as J
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.3,'font.family':'serif','mathtext.fontset':'dejavuserif'})
A=json.load(open('att_leo.json')); tr=A['truth']; A={k:(np.array(v) if isinstance(v,list) else v) for k,v in A.items() if k!='truth'}
d=json.load(open('worked2.json')); b=json.load(open('worked2_boundary.json'))
sh=np.array(b['sh']); bp=np.array(b['bp']); ecc=np.array(b['ecc'])
fig,ax=plt.subplots(1,2,figsize=(10,4))
rr=np.linspace(0.5,987.8,2000); BC=np.array([J.B_C(x,A) for x in rr]); D=BC[:,0]**2-2*BC[:,1]; ok=D>0
ax[0].plot(rr[ok],-BC[ok,0]-np.sqrt(D[ok]),'k',lw=1.1,label='energy boundary'); ax[0].plot(rr[ok],-BC[ok,0]+np.sqrt(D[ok]),'k',lw=1.1)
for r in d:
    for a_,b_ in r['I_kep']: ax[0].plot([r['rho']]*2,[a_,b_],color='C0',alpha=.25,lw=1.2)
sc=ax[0].scatter(bp[:,0],bp[:,1],c=ecc,s=4,cmap='plasma',norm=LogNorm(0.02,1),zorder=3)
cb=fig.colorbar(sc,ax=ax[0]); cb.set_label('osculating $e$ on perigee boundary')
ax[0].plot(tr['rho'],tr['rhod'],'*',color='lime',mec='k',ms=12,zorder=4,label='true object')
ax[0].set_xlabel(r'$\rho$ (km)'); ax[0].set_ylabel(r'$\dot\rho$ (km/s)'); ax[0].legend(fontsize=8,loc='lower left')
ax[0].set_title('(a) admissible region (shaded) and perigee boundary',fontsize=10,loc='left')
lo=sh[:,1]==0; hi=sh[:,1]==1
ax[1].semilogy(sh[lo,0],np.abs(sh[lo,2]),'.',ms=3,color='C3',label=r'perigee boundary, lower branch')
ax[1].semilogy(sh[hi,0],np.abs(sh[hi,2]),'.',ms=3,color='C1',label=r'perigee boundary, upper branch')
xe=[];ye=[]
for r in d:
    if r['L1'] and r['L0'] and r['I_kep']:
        xe.append(r['rho']); ye.append(1e3*(r['L1'][1]-r['L0'][1]))
ax[1].semilogy(xe,ye,'k--',lw=1,label='energy boundary, upper branch')
ax[1].set_xlabel(r'$\rho$ (km)'); ax[1].set_ylabel(r'$|\Delta\dot\rho|$ (m/s)'); ax[1].legend(fontsize=8)
ax[1].set_title('(b) boundary shift relative to two-body',fontsize=10,loc='left')
fig.tight_layout(); fig.savefig('../figures/worked_example_boundaries.png',dpi=200)
print('median |shift|',np.median(np.abs(sh[:,2])),'energy shift on admissible part',min(ye),max(ye))
