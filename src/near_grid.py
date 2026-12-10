"""Near-circular forms on an (a, e, i) grid (Reviewer 2, comments 6-9).
Same method as Tables B3-B4 and S1: initial osculating state Omega = omega = nu0 = 0,
J2-only DOP853 integration over three orbits, peak-to-peak of r_p(t) = a(1-e) over the second orbit.
Reports, per case: scalar form (Eq. B10) peak-to-peak and its error; largest error of the scalar
and vector forms (Eq. B15) anchored at the epoch along the second orbit; error of the
near-circular minimum-radius predictor (Eq. B17) against the integrated minimum over 1.1 periods."""
import numpy as np, json, j2ar as J
from multiprocessing import Pool
A_LIST = (6778.137, 7000.0, 8378.137, 12000.0, 26560.0, 42164.0)
E_LIST = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
I_LIST = (0.0, 15.0, 30.0, 45.0, 63.4, 75.0, 90.0)

def case(args):
    a, e, i0 = args; i = np.radians(i0)
    r, v = J.coe2rv(a, e, i, 0.0, 0.0); T = 2 * np.pi * np.sqrt(a**3 / J.MU)
    t, Y = J.propagate(r, v, 3 * T, 6001); el = J.elements_series(Y); m = (t >= T) & (t <= 2 * T)
    rp = el['a'][m] * (1 - el['e'][m]); num = rp.max() - rp.min()
    sc = J.delta_rp(J._UGRID, a, e, i, 0.0); ana = sc.max() - sc.min()
    # argument of latitude along the second orbit, from the integrated position (node on the x axis)
    R = Y[:3, m]; rn = np.linalg.norm(R, axis=0)
    U = np.arctan2(R[1] / rn, R[0] / rn) if i0 == 0 else np.arctan2(R[2] / (rn * np.sin(i)), R[0] / rn)
    rp0 = a * (1 - e)
    psc = rp0 - J.delta_rp(0.0, a, e, i, 0.0) + J.delta_rp(U, a, e, i, 0.0)
    dk0, dh0 = J.delta_evec(0.0, a, i)
    pv = J.rp_vector_form(U, a - J.delta_a(0.0, a, i), e - dk0, -dh0, i)
    rn = np.linalg.norm(Y[:3], axis=0); w = t <= 1.1 * T; rstar = rn[w].min()
    el0 = J.rv2el(r, v); nc = J.predicted_min_radius(el0) - rstar
    return dict(a=a, e=e, i=i0, ratio=e / (J.J2 * (J.RE / a)**2), num=num, ana=ana, err=100 * (ana - num) / num,
                abs_err=ana - num, sca_max=float(np.abs(psc - rp).max()), vec_max=float(np.abs(pv - rp).max()),
                vec_pp_err=100 * ((pv.max() - pv.min()) - num) / num, nc_err=float(nc))

if __name__ == '__main__':
    args = [(a, e, i) for a in A_LIST for e in E_LIST for i in I_LIST]
    with Pool(2) as p: out = p.map(case, args, chunksize=4)
    json.dump(out, open('near_grid.json', 'w'), indent=1); print('done', len(out))
