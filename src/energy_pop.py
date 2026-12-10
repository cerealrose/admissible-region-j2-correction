"""Energy-boundary correction across the 204 population attributables (Reviewer 2, comment 1).
For each geometry and range rho inside the region:
 (i)  the perturbed boundary found by root-finding on the full energy, evaluated from the Cartesian
      state and the J2 potential, is compared with Eq. (exact), -B + sqrt(D0 - 2 dE);
 (ii) the remainder of the first-order shift, Eq. (deltarhodot), is computed for lambda*dE with
      lambda = 1, 1/2, 1/4, 1/8, and compared with -dE^2/(2 D0^{3/2}) and with the bound
      dE^2 / (2 D0^{3/2} (1 - |x|)^{3/2}), x = 2 dE / D0, which follows from Taylor's theorem."""
import numpy as np, json, j2ar as J
from scipy.optimize import brentq
from multiprocessing import Pool
from population3 import make_att

def phi_j2(r):
    rn = np.linalg.norm(r); return J.MU * J.J2 * J.RE**2 / (2 * rn**3) * (3 * (r[2] / rn)**2 - 1)

def energy(rho, rhod, A):
    r, v = J.state(rho, rhod, A); return 0.5 * v @ v - J.MU / np.linalg.norm(r) + phi_j2(r)

def rem(D, dE):
    """exact minus first-order shift of the upper branch, computed stably: sqrt(D) [sqrt(1-x) - 1 + x/2]."""
    x = 2 * dE / D; return np.sqrt(D) * (np.expm1(0.5 * np.log1p(-x)) + x / 2)

def geometry(args):
    hp, e, i0, elev, branch, latd = args
    m = make_att(hp, e, i0, elev, branch, np.radians(latd))
    if m is None: return None
    A, _ = m
    D0 = lambda rho: (lambda B, C: B * B - 2 * C)(*J.B_C(rho, A))
    xs = np.linspace(0.5, 8000, 1600); D = np.array([D0(x) for x in xs]); k = np.where(D > 0)[0].max()
    edge = brentq(D0, xs[k], xs[k + 1], xtol=1e-12)
    rhos = np.r_[np.linspace(0.5, edge - 100, 40), edge - np.array([100, 30, 10, 3, 1, 0.3, 0.1])]
    pts = []
    for rho in rhos:
        B, C = J.B_C(rho, A); D = B * B - 2 * C; dE = J.dE(rho, A)
        if D <= 2 * abs(dE): continue
        up = -B + np.sqrt(D - 2 * dE)
        rt = brentq(lambda y: energy(rho, y, A), -B, -B + 2 * np.sqrt(D) + 1, xtol=1e-14, rtol=1e-15)
        R = [rem(D, lam * dE) for lam in (1, .5, .25, .125)]
        x = 2 * dE / D
        pts.append(dict(rho=rho, D0=D, dE=dE, x=x, root_diff=rt - up, shift=-dE / np.sqrt(D), R=R,
                        ratios=[R[j] / R[j + 1] for j in range(3)], lead=R[0] / (-dE**2 / (2 * D**1.5)),
                        bound=abs(R[0]) / (dE**2 / (2 * D**1.5 * (1 - abs(x))**1.5))))
    return dict(args=args, edge=edge, pts=pts)

if __name__ == '__main__':
    STATIONS = (0.0, -17.83, -32.38, 45.0, 60.0)
    args = [(h, e, i, 45.0, b, lat) for h in (400, 600, 900, 1200, 1500) for e in (0.001, 0.1) for i in (28.5, 51.6, 75.0, 98.0) for b in (0, 1) for lat in STATIONS]
    with Pool(2) as p: out = [o for o in p.map(geometry, args, chunksize=4) if o]
    P = [p for o in out for p in o['pts']]; X = np.abs([p['x'] for p in P])
    small = X <= 0.07; rat = np.array([p['ratios'] for p in P]); lead = np.array([p['lead'] for p in P])
    S = dict(n_geo=len(out), n_pts=len(P),
             max_root_diff_kms=float(max(abs(p['root_diff']) for p in P)),
             ratio_range_small_x=[float(rat[small].min()), float(rat[small].max())],
             lead_dev_small_x=float(np.abs(lead[small] - 1).max()),
             max_bound_ratio=float(max(p['bound'] for p in P)),
             D0_range=[float(min(p['D0'] for p in P)), float(max(p['D0'] for p in P))],
             dE_range=[float(min(p['dE'] for p in P)), float(max(p['dE'] for p in P))],
             interior_shift_ms=[float(1e3 * min(abs(p['shift']) for p in P if abs(p['x']) <= 0.07)),
                                float(1e3 * max(abs(p['shift']) for p in P if abs(p['x']) <= 0.07))],
             interior_rem_ms_max=float(1e3 * max(abs(p['R'][0]) for p in P if abs(p['x']) <= 0.07)),
             n_small=int(small.sum()), x_max=float(X.max()))
    json.dump(dict(summary=S, geos=out), open('energy_pop.json', 'w'), default=float)
    json.dump(S, open('energy_pop_summary.json', 'w'), indent=1); print(json.dumps(S, indent=1))
