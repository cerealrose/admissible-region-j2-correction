"""Checks behind three statements of the revised manuscript -> review4_checks.json.
(a) Sec. 3.2: energy shift of the worked attributable over the admissible range of rho (from worked2.json).
(b) Sec. B.7: largest and rms residuals of the scalar and vector forms in Fig. B2(b) (same setup as figs.py).
(c) Sec. 5.3: for the e = 0.001 case of Table 2 (twelve phases, seed 11, as lam.py, and each lambda): whether the
    minimum radius lies inside the 1.1-period window, the largest pointwise error of the predictor against the
    integration over the window (at equal swept angle), and where along the orbit the predicted minimum falls;
(d) how far the predicted minimum moves with lambda in the other three cases of Table 2."""
import numpy as np, json, j2ar as J
from scipy.integrate import solve_ivp
out = {}
# (a)
d = json.load(open('worked2.json'))
rho = np.array([r['rho'] for r in d]); sh = np.array([(r['L1'][1] - r['L0'][1]) * 1e3 for r in d])
adm = np.array([bool(r['I_pred'] or r['I_kep']) for r in d])
out['energy_shift_ms'] = dict(all_rho=[float(sh.min()), float(sh.max())], admissible_rho=[float(rho[adm].min()), float(rho[adm].max())],
                              admissible_shift_min=float(sh[adm].min()), at_693=float(sh[np.argmin(abs(rho - 693))]),
                              two_body_range_680_987p9_shift_min=float(sh[(rho >= 680) & (rho <= 987.9)].min()))
# (b)
def orbit2(a, e, i0):
    i = np.radians(i0); r, v = J.coe2rv(a, e, i, 0, 0); T = 2 * np.pi * np.sqrt(a**3 / J.MU)
    t, Y = J.propagate(r, v, 3 * T, 9001); el = J.elements_series(Y); m = (t >= T) & (t <= 2 * T)
    U = np.mod(el['u'][m], 2 * np.pi); o = np.argsort(U)
    sel = {k: el[k][m][o] for k in el}; sel['U'] = U[o]; return sel
a, e, i0 = 7000, 0.01, 45.0; i = np.radians(i0); s = orbit2(a, e, i0); U = s['U']
rp = s['a'] * (1 - s['e']); num = rp - rp.mean(); an = J.delta_rp(U, a, e, i, 0); anv = an - an.mean()
abar = a - J.delta_a(0, a, i); dk0, dh0 = J.delta_evec(0, a, i); pv = J.rp_vector_form(U, abar, e - dk0, -dh0, i)
r1, r2 = num - anv, rp - pv
out['figB2_residuals_km'] = dict(scalar_max=float(abs(r1).max()), scalar_rms=float(np.sqrt(np.mean(r1**2))),
                                 vector_max=float(abs(r2).max()), vector_rms=float(np.sqrt(np.mean(r2**2))))
# (c)
J2_0 = 1.08262668e-3; rng = np.random.default_rng(11); ph = [tuple(rng.uniform(0, 2 * np.pi, 2)) for _ in range(12)]
def truth_curve(r0, v0):
    """Integrated |r| against the in-plane angle swept from r0, over 1.25 osculating periods."""
    a0 = 1 / (2 / np.linalg.norm(r0) - v0 @ v0 / J.MU); P = 2 * np.pi * np.sqrt(a0**3 / J.MU)
    fun = lambda t, y: np.r_[y[3:], J.acc_j2(y[:3])]; ev = lambda t, y: y[:3] @ y[3:]; ev.direction = 1
    sol = solve_ivp(fun, (0, 1.25 * P), np.r_[r0, v0], method='DOP853', rtol=1e-12, atol=1e-12, dense_output=True, events=ev)
    tt = np.linspace(0, 1.25 * P, 50001); Y = sol.sol(tt); R = Y[:3].T
    c = np.cross(R[:-1], R[1:]); hk = np.cross(Y[:3, 1:].T, Y[3:, 1:].T)
    d = np.sign(np.sum(c * hk, 1)) * np.arctan2(np.linalg.norm(c, axis=1), np.sum(R[:-1] * R[1:], 1))
    T11 = 1.1 * P; ends = {'start': np.linalg.norm(r0), 'end': np.linalg.norm(sol.sol(T11)[:3])}
    inner = [np.linalg.norm(ye[:3]) for te, ye in zip(sol.t_events[0], sol.y_events[0]) if te <= T11]
    where = 'interior' if inner and min(inner) < min(ends.values()) else 'end'
    return np.r_[0, np.cumsum(d)], np.linalg.norm(R, axis=1), where
rows = []
for lam in (1, 0.5, 0.25, 0.125):
    J.J2 = lam * J2_0
    for k, (w, nu) in enumerate(ph):
        r0, v0 = J.coe2rv(7000, 0.001, np.radians(90.0), w, nu)
        o = J.first_order_orbit(r0, v0, 32, 2048); phi, rp = o['phi'], o['r']
        ang, rt, where = truth_curve(r0, v0); err = rp - np.interp(phi, ang, rt); m = int(np.argmin(rp))
        rows.append(dict(lam=lam, phase=k, minimum=where, sup_err=float(abs(err).max()), psi_min_deg=float(np.degrees(phi[m]))))
J.J2 = J2_0
sup = [float(np.sqrt(np.mean([r['sup_err']**2 for r in rows if r['lam'] == l]))) for l in (1, 0.5, 0.25, 0.125)]
per_phase = [[r['sup_err'] for r in rows if r['phase'] == k] for k in range(12)]
ratios = [x[i] / x[i + 1] for x in per_phase for i in range(3)]
shift = [max(r['psi_min_deg'] for r in rows if r['phase'] == k) - min(r['psi_min_deg'] for r in rows if r['phase'] == k) for k in range(12)]
out['table2_e0001'] = dict(n=len(rows), interior=sum(r['minimum'] == 'interior' for r in rows),
                           rms_sup_err_by_lam=sup, sup_ratio_by_halving=[sup[i] / sup[i + 1] for i in range(3)],
                           per_phase_sup_ratio_range=[min(ratios), max(ratios)], min_shift_deg_max=max(shift),
                           min_shift_deg_by_phase=shift, rows=rows)
# (d) the same shift of the predicted minimum for the other three cases of Table 2
other = {}
for a, e, i0 in [(7000, 0.01, 45.0), (9000, 0.28, 51.6), (24400, 0.73, 28.5)]:
    sh = []
    for w, nu in ph:
        ps = []
        for lam in (1, 0.5, 0.25, 0.125):
            J.J2 = lam * J2_0; r0, v0 = J.coe2rv(a, e, np.radians(i0), w, nu)
            o = J.first_order_orbit(r0, v0, 32, 2048); ps.append(float(np.degrees(o['phi'][np.argmin(o['r'])])))
        sh.append(max(ps) - min(ps))
    other['%g,%g,%g' % (a, e, i0)] = max(sh)
J.J2 = J2_0
out['table2_other_min_shift_deg_max'] = other
t = out['table2_e0001']; print(json.dumps({k: v for k, v in out.items() if k != 'table2_e0001'}, indent=1)); print({k: v for k, v in t.items() if k != 'rows'})
json.dump(out, open('review4_checks.json', 'w'), indent=1)
