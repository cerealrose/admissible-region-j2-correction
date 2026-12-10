"""Sect. S1: dependence of the short-period perigee response on omega, by direct integration.

a = 7000 km, e = 0.01, i = 45, 63.4, 98 deg, omega = 0 to 180 deg in 15 deg steps.
Each run starts from Omega = 0, the given omega and nu0 = 0, J2 only, DOP853 at rtol = atol = 1e-12.
Osculating r_p = a(1 - e) is sampled over the second of three orbits and its orbit mean removed;
the minimum, maximum and span are compared with the closed form, Eq. (S4).
Output: omega_sim.json
"""
import json
import numpy as np
import j2ar as J

A, E = 7000.0, 0.01
INCS = [45.0, 63.4, 98.0]
OMEGAS = np.arange(0, 181, 15)


def run(i0, w0):
    i, w = np.radians(i0), np.radians(w0)
    r, v = J.coe2rv(A, E, i, w, 0.0)
    T = 2 * np.pi * np.sqrt(A**3 / J.MU)
    t, Y = J.propagate(r, v, 3 * T, 9001)
    el = J.elements_series(Y)
    m = (t >= T) & (t <= 2 * T)
    rp = el['a'][m] * (1 - el['e'][m])
    d = rp - rp.mean()
    cmin, cmax = J.drp_extremes(A, E, i, w)
    return dict(i=i0, w=float(w0), num_min=float(d.min()), num_max=float(d.max()),
                num_span=float(d.max() - d.min()), cf_min=float(cmin), cf_max=float(cmax),
                cf_span=float(cmax - cmin))


if __name__ == '__main__':
    rows = [run(i0, w0) for i0 in INCS for w0 in OMEGAS]
    json.dump(rows, open('omega_sim.json', 'w'), indent=1)
    for r in rows:
        print(f"i={r['i']:5.1f} w={r['w']:5.1f}  num min {r['num_min']:7.2f} max {r['num_max']:6.2f} "
              f"span {r['num_span']:6.2f} | cf min {r['cf_min']:7.2f} max {r['cf_max']:6.2f} span {r['cf_span']:6.2f}")
