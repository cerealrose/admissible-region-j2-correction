import numpy as np, json, j2ar as J
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.3,'font.family':'serif','mathtext.fontset':'dejavuserif'})
OUT='../figures'; res={}
# ---------------- Fig 3 (new) ----------------
def orbit2(a,e,i0):
    i=np.radians(i0); r,v=J.coe2rv(a,e,i,0,0); T=2*np.pi*np.sqrt(a**3/J.MU)
    t,Y=J.propagate(r,v,3*T,9001); el=J.elements_series(Y); m=(t>=T)&(t<=2*T)
    U=np.mod(el['u'][m],2*np.pi); o=np.argsort(U)
    sel={k:el[k][m][o] for k in el}; sel['U']=U[o]; return sel
fig,ax=plt.subplots(3,1,figsize=(7,8.6),sharex=True,gridspec_kw=dict(height_ratios=[1.5,.8,1.3]))
a,e,i0=7000,0.01,45.0; i=np.radians(i0); s=orbit2(a,e,i0); U=s['U']; ud=np.degrees(U)
rp=s['a']*(1-s['e']); num=rp-rp.mean()
an=J.delta_rp(U,a,e,i,0); anv=an-an.mean()
c_a=J.delta_a(U,a,i)*(1-e); c_e=-a*J.delta_e(U,a,i,0)
abar=a-J.delta_a(0,a,i); dk0,dh0=J.delta_evec(0,a,i)
pv=J.rp_vector_form(U,abar,e-dk0,-dh0,i)
ax[0].plot(ud,num,'k',lw=2.2,label='numerical (RK, $J_2$)')
ax[0].plot(ud,anv,color='C3',ls='--',lw=1.6,label=r'analytic $\delta r_p(u)$ (scalar form)')
ax[0].plot(ud,c_a,color='C0',ls=':',lw=1.3,label=r'$\delta a\,(1-e)$ term')
ax[0].plot(ud,c_e,color='C2',ls=':',lw=1.3,label=r'$-a\,\delta e$ term')
k=np.argmin(num); ax[0].plot(ud[k],num[k],'v',color='C3',ms=8)
ax[0].annotate(f'min {num[k]:.2f} km',(ud[k],num[k]),xytext=(8,-4),textcoords='offset points',fontsize=9)
k2=np.argmax(num); ax[0].annotate(f'max {num[k2]:+.2f} km',(ud[k2],num[k2]),xytext=(10,-6),textcoords='offset points',fontsize=9)
ax[0].set_ylabel(r'$r_p-\langle r_p\rangle$ (km)'); ax[0].legend(fontsize=7.5,loc='upper left',ncol=4,handlelength=1.8); ax[0].set_ylim(-7.5,15)
ax[0].set_title(r'(a) $a=7000$ km, $e_0=0.01$, $i=45^\circ$: signed short-period response of $r_p$',fontsize=10,loc='left')
ax[1].plot(ud,num-anv,color='C3',label='numerical $-$ scalar form')
ax[1].plot(ud,(rp-pv),color='C4',label='numerical $-$ vector form')
ax[1].axhline(0,color='k',lw=.6); ax[1].set_ylabel('residual (km)'); ax[1].legend(fontsize=8,loc='upper left')
ax[1].set_title('(b) residuals: $O(eJ_2)$ truncation, no phase or sign error',fontsize=10,loc='left')
res['fig3a']=dict(min=float(num.min()),max=float(num.max()),pp=float(num.max()-num.min()),
  rms_s=float(np.sqrt(np.mean((num-anv)**2))),rms_v=float(np.sqrt(np.mean((rp-pv)**2))))
a,e,i0=7000,0.001,90.0; i=np.radians(i0); s=orbit2(a,e,i0); U=s['U']; ud2=np.degrees(U)
rp=s['a']*(1-s['e']); rp0=a*(1-e)
abar=a-J.delta_a(0,a,i); dk0,dh0=J.delta_evec(0,a,i)
pv=J.rp_vector_form(U,abar,e-dk0,-dh0,i)
psc=rp0-J.delta_rp(0,a,e,i,0)+J.delta_rp(U,a,e,i,0)
ax[2].plot(ud2,rp-rp0,'k',lw=2.2,label='numerical')
ax[2].plot(ud2,psc-rp0,color='C3',ls='--',lw=1.6,label='scalar form, epoch-anchored')
ax[2].plot(ud2,pv-rp0,color='C4',ls='-.',lw=1.6,label='vector form, epoch-anchored')
ax[2].set_ylabel(r'$r_p-r_{p}(t_0)$ (km)'); ax[2].set_xlabel(r'argument of latitude $u$ (deg)')
ax[2].legend(fontsize=8,loc='lower right'); ax[2].set_xlim(0,360); ax[2].set_xticks(range(0,361,45))
ax[2].set_title(r'(c) $e_0=0.001$, $i=90^\circ$ , below the scalar-form threshold',fontsize=10,loc='left')
res['fig3c']=dict(rms_s=float(np.sqrt(np.mean((psc-rp)**2))),rms_v=float(np.sqrt(np.mean((pv-rp)**2))))
fig.tight_layout(); fig.savefig(f'{OUT}/rp_signed_comparison.png',dpi=200); plt.close(fig)
print('fig3',res['fig3a'],res['fig3c'])
# ---------------- Fig 1 ----------------
ws=np.arange(0,361,1.0)
fig,ax=plt.subplots(1,2,figsize=(9,3.5))
ext=np.array([[*J.drp_extremes(7000,.01,np.radians(45),np.radians(w))] for w in ws])
ax[0].plot(ws,ext[:,1],'C3',label=r'$\max_u\delta r_p$'); ax[0].plot(ws,ext[:,0],'C0',label=r'$\min_u\delta r_p$')
ax[0].fill_between(ws,ext[:,0],ext[:,1],color='grey',alpha=.15)
ax[0].set_xlabel(r'$\omega$ (deg)'); ax[0].set_ylabel('km'); ax[0].legend(fontsize=8); ax[0].set_xticks(range(0,361,90))
ax[0].set_title(r'(a) extrema, $a=7000$ km, $e=0.01$, $i=45^\circ$',fontsize=10,loc='left')
spans={}
for ii,c in [(45,'C0'),(63.4,'C1'),(98,'C2')]:
    sp_=np.array([np.subtract(*J.drp_extremes(7000,.01,np.radians(ii),np.radians(w))[::-1]) for w in ws]); spans[ii]=sp_
    ax[1].plot(ws,sp_,c,label=f'$i={ii}^\\circ$')
ax[1].set_xlabel(r'$\omega$ (deg)'); ax[1].set_ylabel(r'span $\Sigma$ (km)'); ax[1].legend(fontsize=8,loc='center',bbox_to_anchor=(0.5,0.45)); ax[1].set_xticks(range(0,361,90))
ax[1].set_title(r'(b) span $\Sigma=\max_u\delta r_p-\min_u\delta r_p$',fontsize=10,loc='left')
fig.tight_layout(); fig.savefig(f'{OUT}/margin_vs_omega.png',dpi=200); plt.close(fig)
res['fig1']=dict(min_range=[float(ext[:,0].min()),float(ext[:,0].max())],max_range=[float(ext[:,1].min()),float(ext[:,1].max())],
  span={str(k):[float(v.min()),float(v.max()),float(v[0]),float(ws[np.argmin(v)]),float(ws[np.argmax(v)])] for k,v in spans.items()})
print('fig1',res['fig1'])
# ---------------- v1 Table 7 (omega dependence) ----------------
t7=[]
wq=np.radians(np.arange(0,180,1.0))
for a,e,ii in [(7000,.010,45.0),(7000,.020,45.0),(7000,.010,63.4),(7200,.015,98.0),(26560,.010,55.0),(42164,.010,5.0)]:
    sp_=np.array([np.subtract(*J.drp_extremes(a,e,np.radians(ii),w)[::-1]) for w in wq])
    mn=np.array([J.drp_extremes(a,e,np.radians(ii),w)[0] for w in wq])
    t7.append(dict(a=a,e=e,i=ii,span0=float(sp_[0]),spanmin=float(sp_.min()),spanmax=float(sp_.max()),minmin=float(mn.min()),minmax=float(mn.max())))
    print('T7',t7[-1])
res['t7']=t7
# ---------------- Fig 5 ----------------
def span_maxw(A,E,I,nw=36):
    A=np.asarray(A)[...,None];E=np.asarray(E)[...,None];I=np.asarray(I)[...,None]
    u=np.linspace(0,2*np.pi,721)[None,:]; best=np.zeros(A.shape[0])
    for w in np.linspace(0,np.pi,nw,endpoint=False):
        v=J.delta_rp(u,A,E,I,w); best=np.maximum(best,v.max(1)-v.min(1))
    return best
n=60; panels=[]
e_=np.linspace(.01,.05,n); i_=np.linspace(.1,179.9,n); a_=np.linspace(6600,8000,n)
EE,II=np.meshgrid(e_,i_); Z1=span_maxw(np.full(EE.size,7000.),EE.ravel(),np.radians(II.ravel())).reshape(EE.shape)
AA,EE2=np.meshgrid(a_,e_); Z2=span_maxw(AA.ravel(),EE2.ravel(),np.full(AA.size,np.radians(45))).reshape(AA.shape)
AA3,II3=np.meshgrid(a_,i_); Z3=span_maxw(AA3.ravel(),np.full(AA3.size,.02),np.radians(II3.ravel())).reshape(AA3.shape)
fig,ax=plt.subplots(1,3,figsize=(13,3.8))
for k,(X,Y,Z,xl,yl,tt) in enumerate([(EE,II,Z1,'$e$','$i$ (deg)','$a=7000$ km'),(AA,EE2,Z2,'$a$ (km)','$e$',r'$i=45^\circ$'),(AA3,II3,Z3,'$a$ (km)','$i$ (deg)','$e=0.02$')]):
    pc=ax[k].pcolormesh(X,Y,Z,shading='auto',cmap='viridis'); cb=fig.colorbar(pc,ax=ax[k]); cb.set_label(r'$\max_\omega\Sigma$ (km)')
    ax[k].set_xlabel(xl); ax[k].set_ylabel(yl); ax[k].grid(False)
    ax[k].set_title(f'({"abc"[k]}) {tt}: range [{Z.min():.1f}, {Z.max():.1f}] km',fontsize=10,loc='left')
fig.tight_layout(); fig.savefig(f'{OUT}/margin_sweep_panels.png',dpi=200); plt.close(fig)
res['fig5']=dict(z1=[float(Z1.min()),float(Z1.max())],z2=[float(Z2.min()),float(Z2.max())],z3=[float(Z3.min()),float(Z3.max())],
  e_flat=float(np.max(Z1.max(1)-Z1.min(1))))
print('fig5',res['fig5'])
json.dump(res,open('figs.json','w'),indent=1)
