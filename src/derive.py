import sympy as sp
u,w,i,a,mu,J,R,e,t=sp.symbols('u omega i a mu J_2 R e t',real=True)
s=sp.sin(i)**2
fr=3*mu*J*R**2/(2*a**4)*(3*s*sp.sin(u)**2-1)          # -dPhi/dr
ft=-3*mu*J*R**2/a**4*s*sp.sin(u)*sp.cos(u)             # -(1/r) dPhi/du
# Gauss: delta a
da=sp.integrate(2*a**3/mu*ft,u); da=sp.simplify(da-sp.integrate(da,(u,0,2*sp.pi))/(2*sp.pi))
print('delta a (Gauss) =',sp.simplify(sp.expand_trig(da)), ' check vs +3/2 g s cos2u:',
      sp.simplify(da-sp.Rational(3,2)*J*R**2/a*s*sp.cos(2*u)))
# e-vector
rh=sp.Matrix([sp.cos(u),sp.sin(u)]); th=sp.Matrix([-sp.sin(u),sp.cos(u)])
integrand=a**2/mu*(2*ft*rh-fr*th)
dev=[]
for c in range(2):
    I=sp.integrate(sp.expand(sp.expand_trig(integrand[c])),u)
    I=I-sp.integrate(I,(u,0,2*sp.pi))/(2*sp.pi)
    dev.append(sp.simplify(sp.fu(I)))
print('dk =',dev[0]); print('dh =',dev[1])
de_proj=dev[0]*sp.cos(w)+dev[1]*sp.sin(w)
de26=J*R**2/(2*a**2)*(3*sp.cos(w-u)-2*s*sp.cos(w)*sp.cos(u)-7*s*sp.sin(u)**2*sp.cos(w-u))
diff=sp.simplify(sp.expand(sp.expand_trig(de_proj-de26)))
print('projection - Eq26 =',diff)
# Fourier form of dk, dh
g=J*R**2/a**2
for nm,d in zip(['dk','dh'],dev):
    co={}
    for k in (1,3):
        co[f'cos{k}u']=sp.simplify(sp.integrate(d*sp.cos(k*u),(u,0,2*sp.pi))/sp.pi/g)
        co[f'sin{k}u']=sp.simplify(sp.integrate(d*sp.sin(k*u),(u,0,2*sp.pi))/sp.pi/g)
    print(nm,'/ (J2 R^2/a^2):',co)
# Sextic, corrected A, consistent O(e^0)
A2=sp.Rational(3,2)*J*R**2/a*s
drp=A2*sp.cos(2*u)-a*de26
d=sp.diff(drp,u)
d=sp.expand(sp.expand_trig(d))
d=d.subs({sp.sin(u):2*t/(1+t**2),sp.cos(u):(1-t**2)/(1+t**2)})
P=sp.factor(sp.together(d)); num,den=sp.fraction(P)
num=sp.expand(num)
Pp=sp.Poly(num,t)
print('den =',den); 
cf=[sp.factor(sp.simplify(c)) for c in Pp.all_coeffs()]
print('degree',Pp.degree())
for k,c in zip(range(Pp.degree(),-1,-1),cf): print(f' t^{k}:',c)
import pickle; pickle.dump((dev,cf),open('derive.pkl','wb'))
