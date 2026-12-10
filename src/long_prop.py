"""Long propagation for Fig. B1 (Reviewer 2, comment 5): a0 = 7000 km, e0 = 0.01, i = 45 deg,
Omega = omega = nu0 = 0, J2 only, DOP853 rtol = atol = 1e-12, over 1100 revolutions
(about 1.1 periods of perigee rotation). Averages are taken over each revolution between successive
ascending-node crossings, with 64 equally spaced samples (trapezoidal rule, exact for a periodic integrand)."""
import numpy as np, json, j2ar as J
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
a0, e0, i0, NP, K = 7000.0, 0.01, 45.0, 1100, 64
i = np.radians(i0); r, v = J.coe2rv(a0, e0, i, 0, 0); T = 2 * np.pi * np.sqrt(a0**3 / J.MU)
f = lambda t, y: np.r_[y[3:], J.acc_j2(y[:3])]
s = solve_ivp(f, (0, (NP + 1.5) * T), np.r_[r, v], method='DOP853', rtol=1e-12, atol=1e-12, dense_output=True)
z = lambda t: s.sol(t)[2]
tg = np.arange(0, (NP + 1.4) * T, T / 16); zg = s.sol(tg)[2]
nodes = [0.0] + [brentq(z, tg[k], tg[k + 1], xtol=1e-9) for k in range(1, len(tg) - 1) if zg[k] < 0 <= zg[k + 1]]
nodes = np.array(nodes[:NP + 1])
A, E, EX, EY, RP, TD = [], [], [], [], [], []
for t0, t1 in zip(nodes[:-1], nodes[1:]):
    t = t0 + (t1 - t0) * np.arange(K) / K; el = J.elements_series(s.sol(t))
    A.append(el['a'].mean()); E.append(el['e'].mean()); EX.append(el['ek'].mean()); EY.append(el['eh'].mean())
    RP.append((el['a'] * (1 - el['e'])).mean()); TD.append(t1 - t0)
A, E, EX, EY, RP = map(np.array, (A, E, EX, EY, RP)); W = np.unwrap(np.arctan2(EY, EX)); n = np.arange(NP) + 0.5
p = a0 * (1 - e0**2); wdot_th = 0.75 * np.sqrt(J.MU / a0**3) * J.J2 * (J.RE / p)**2 * (5 * np.cos(i)**2 - 1)
tt = np.linspace(T, 2 * T, K + 1); el2 = J.elements_series(s.sol(tt))
res = dict(n_orbits=NP, apsidal_orbits=float(2 * np.pi / (wdot_th * T)), nodal_period_ratio=float(np.mean(TD) / T),
           a_slope_km_per_orbit=float(np.polyfit(n, A, 1)[0]), a_span_km=float(np.ptp(A)),
           e_slope_per_orbit=float(np.polyfit(n, E, 1)[0]), e_span=float(np.ptp(E)), e_mean=float(E.mean()),
           rp_span_km=float(np.ptp(RP)), rp_slope_km_per_orbit=float(np.polyfit(n, RP, 1)[0]),
           wdot_deg_per_orbit=float(np.degrees(np.polyfit(n, W, 1)[0])), wdot_theory_deg_per_orbit=float(np.degrees(wdot_th * T)),
           osc_e_pp=float(np.ptp(el2['e'])), osc_a_pp=float(np.ptp(el2['a'])), nfev=int(s.nfev))
json.dump(dict(res=res, A=A.tolist(), E=E.tolist(), W=W.tolist(), RP=RP.tolist()), open('long_prop.json', 'w'))
print(json.dumps(res, indent=1))
