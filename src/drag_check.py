"""One-revolution effect of drag on the minimum altitude of near-threshold candidates.
J2 + drag (co-rotating atmosphere, density interpolated log-linearly in the U.S. Standard
Atmosphere 1976 table) against J2 only; same 1.1-period horizon as the paper."""
import numpy as np, json, j2ar as J
from scipy.integrate import solve_ivp
from multiprocessing import Pool
WE = 7.2921159e-5
ALT = np.array([60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 180, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000.])
RHO = np.array([3.097e-4, 8.283e-5, 1.846e-5, 3.416e-6, 5.604e-7, 9.708e-8, 2.222e-8, 8.152e-9, 3.831e-9, 2.076e-9, 1.233e-9,
                5.194e-10, 2.541e-10, 6.073e-11, 1.916e-11, 2.803e-12, 5.215e-13, 1.137e-13, 3.070e-14, 1.136e-14, 5.759e-15, 3.561e-15])
LR = np.log(RHO)
CDAM = 0.022          # C_D A/m, m^2/kg  (A/m = 0.01 m^2/kg, C_D = 2.2)
def density(alt):     # kg/m^3
    return np.exp(np.interp(alt, ALT, LR))
def min_alt(r0, v0, drag, span=1.1):
    a0 = 1 / (2 / np.linalg.norm(r0) - v0 @ v0 / J.MU); T = span * 2 * np.pi * np.sqrt(a0**3 / J.MU)
    def f(t, y):
        r = y[:3]; v = y[3:]; acc = J.acc_j2(r)
        if drag:
            rn = np.linalg.norm(r); alt = rn - J.surface_radius(r[2] / rn)
            vr = v - np.cross([0, 0, WE], r); acc = acc - 0.5 * CDAM * density(alt) * 1e3 * np.linalg.norm(vr) * vr   # km units
        return np.r_[v, acc]
    hit = lambda t, y: np.linalg.norm(y[:3]) - J.surface_radius(y[2] / np.linalg.norm(y[:3])) - 60.0
    hit.terminal = True
    s = solve_ivp(f, (0, T), np.r_[r0, v0], method='DOP853', rtol=1e-11, atol=1e-11, dense_output=True, events=hit)
    tt = np.linspace(0, s.t[-1], 20001); Y = s.sol(tt)[:3]; rn = np.linalg.norm(Y, axis=0)
    return float((rn - J.surface_radius(Y[2] / rn)).min())
def job(args):
    e, seed, HT = args; rng = np.random.default_rng(seed)
    i = np.arccos(rng.uniform(-1, 1)); w, nu, Om = rng.uniform(0, 2 * np.pi, 3)
    # perigee altitude chosen so that the J2-only minimum altitude is close to the 100 km threshold
    hp = HT
    for _ in range(3):
        a = (J.RE + hp) / (1 - e); r0, v0 = J.coe2rv(a, e, i, w, nu, Om=Om); h0 = min_alt(r0, v0, False); hp += HT - h0
    a = (J.RE + hp) / (1 - e); r0, v0 = J.coe2rv(a, e, i, w, nu, Om=Om)
    h0 = min_alt(r0, v0, False); h1 = min_alt(r0, v0, True)
    return dict(e=e, thr=HT, h_j2=h0, h_drag=h1, kep=hp, alt0=float(np.linalg.norm(r0) - J.RE))
if __name__ == '__main__':
    ES = (0.03, 0.1, 0.3, 0.7); THR = (100.0, 150.0, 200.0)
    args = [(e, 100 * k + s, ht) for ht in THR for k, e in enumerate(ES) for s in range(40 if ht == 100.0 else 20)]
    with Pool(2) as p: out = p.map(job, args, chunksize=4)
    json.dump(out, open('drag_check.json', 'w'), indent=1)
    for ht in THR:
        for e in ES:
            R = [o for o in out if o['e'] == e and o['thr'] == ht]; d = np.array([o['h_j2'] - o['h_drag'] for o in R]); k = np.array([o['kep'] - o['h_j2'] for o in R])
            print('h=%g e=%.2f n=%d  drag lowers h* by median %.3f km (p90 %.3f, max %.3f), re-entered %d | two-body minus J2-ellipsoid h*: %.1f..%.1f km, median |.| %.1f' % (ht, e, len(R), np.median(d), np.percentile(d, 90), d.max(), int(np.sum(np.array([o['h_drag'] for o in R]) < 61)), k.min(), k.max(), np.median(np.abs(k))))
