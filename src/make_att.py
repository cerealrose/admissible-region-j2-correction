import numpy as np, json, j2ar as J
q=np.array([J.RE,0,0.]); qd=np.array([0,0.4651,0.])
# true object: a=6900 km (522 km altitude), e=0.002, i=51.6 deg, near zenith-ish pass
a,e,i=6900.0,0.002,np.radians(51.6)
best=None
for Om in np.radians(np.arange(-60,61,1.0)):
  for u in np.radians(np.arange(-60,61,1.0)):
    r,v=J.coe2rv(a,e,i,0.0,u,Om=Om)
    rho=r-q; el=np.degrees(np.arcsin(rho@q/np.linalg.norm(rho)/J.RE))
    if abs(el-45)<0.5 and (best is None or abs(np.degrees(u))<abs(np.degrees(best[1]))):
        best=(Om,u,r,v,el)
Om,u,r,v,el=best
rv=r-q; rho=np.linalg.norm(rv); uh=rv/rho; rvd=v-qd
rhod=uh@rvd; duh=(rvd-rhod*uh)/rho
de=np.arcsin(uh[2]); al=np.arctan2(uh[1],uh[0])
ua=np.array([-np.cos(de)*np.sin(al),np.cos(de)*np.cos(al),0]); ud=np.array([-np.sin(de)*np.cos(al),-np.sin(de)*np.sin(al),np.cos(de)])
ald=duh@ua/np.cos(de)**2; ded=duh@ud
att=dict(q=q.tolist(),qd=qd.tolist(),al=float(al),de=float(de),ald=float(ald),ded=float(ded),
         truth=dict(rho=float(rho),rhod=float(rhod),Om=float(np.degrees(Om)),u=float(np.degrees(u)),elev=float(el)))
print(att)
A=dict(q=q,qd=qd,al=al,de=de,ald=ald,ded=ded)
r2,v2=J.state(rho,rhod,A); print('reconstruct err',np.linalg.norm(r2-r),np.linalg.norm(v2-v))
_,w=J.attributable_geometry(A); print('eta mrad/s',np.linalg.norm(w)*1e3)
json.dump(att,open('att_leo.json','w'),indent=1)
