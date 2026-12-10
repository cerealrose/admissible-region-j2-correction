"""Sec. 6.2: one optical attributable whose true object the two-body perigee constraint rejects
and the J2 constraint admits.

The object is number 1105 of the classification sample (classify.py, seed 1105). It is observed
at its epoch from a station at Sutherland's geodetic latitude, -32.38 deg, on the reference ellipsoid.
Because J2 and the ellipsoid are axially symmetric, rotating the state about the polar axis only
chooses the sidereal time of the observation; the rotation puts the object on the station meridian.
The attributable (alpha, delta, alpha-dot, delta-dot) is formed from the topocentric line of sight,
the state is rebuilt from it at the true (rho, rho-dot) and both constraints are evaluated there.
A scan over Sun directions checks that the pass can be seen optically: station Sun elevation below
-12 deg with the object outside the Earth's cylindrical shadow.
Output: opt_case.json
"""
import json
import numpy as np
import j2ar as J
import bnd
from population3 import station

SEED = 1105
H = 100.0
LAT = np.radians(-32.38)


def obj(seed):
    rng = np.random.default_rng(seed)          # same draw sequence as classify.job
    e = np.exp(rng.uniform(np.log(0.003), np.log(0.7))); i = np.arccos(rng.uniform(-1, 1))
    w, nu, Om = rng.uniform(0, 2 * np.pi, 3)
    hp = rng.uniform(80, 120); a = (J.RE + hp) / (1 - e)
    return J.coe2rv(a, e, i, w, nu, Om=Om)


def rotz(x, lam):
    c, s = np.cos(lam), np.sin(lam)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ x


if __name__ == '__main__':
    r0, v0 = obj(SEED)
    lam = -np.arctan2(r0[1], r0[0])                  # object onto the station meridian (longitude 0)
    r, v = rotz(r0, lam), rotz(v0, lam)
    q, qd, up = station(LAT)
    rv = r - q; rho = np.linalg.norm(rv); uh = rv / rho; rvd = v - qd
    rhod = uh @ rvd; duh = (rvd - rhod * uh) / rho
    de = np.arcsin(uh[2]); al = np.arctan2(uh[1], uh[0])
    ua = np.array([-np.cos(de) * np.sin(al), np.cos(de) * np.cos(al), 0.0])
    ud = np.array([-np.sin(de) * np.cos(al), -np.sin(de) * np.sin(al), np.cos(de)])
    A = dict(q=q, qd=qd, al=al, de=de, ald=duh @ ua / np.cos(de)**2, ded=duh @ ud)
    elev = np.degrees(np.arcsin(uh @ up))

    rs, vs = J.state(rho, rhod, A)
    recon = (float(np.linalg.norm(rs - r)), float(np.linalg.norm(vs - v)))
    el = J.rv2el(rs, vs)
    kep_sph = el['a'] * (1 - el['e']) - J.RE
    kep_ell = J.predicted_min_alt(rs, vs, dyn=False)
    j2_ell = J.predicted_min_alt(rs, vs)
    truth = J.true_min_alt(rs, vs)

    # two-body perigee boundary at the true range: admissible range-rate intervals
    roots, lim = bnd.roots_at(A, rho)

    # optical visibility: Sun directions in the station's meridian plane and out of it
    east = np.array([0, 1.0, 0]); north = np.cross(up, east); deepest = None
    for az in np.radians(np.arange(0, 360, 1.0)):
        for elv in np.radians(np.arange(-12, -60, -0.1)):
            s = np.cos(elv) * (np.cos(az) * north + np.sin(az) * east) + np.sin(elv) * up
            proj = r @ s
            if proj > 0 or np.linalg.norm(r - proj * s) > J.RE:
                if deepest is None or elv < deepest[0]: deepest = (elv, az)
    best = None if deepest is None else dict(deepest_sun_elev_object_lit=float(np.degrees(deepest[0])),
                                            sun_az=float(np.degrees(deepest[1])))

    # J2 boundary at the true range: range-rate where the predicted minimum altitude equals h
    from scipy.optimize import brentq
    g = lambda x: J.predicted_min_alt(*J.state(rho, x, A)) - H
    x2b = roots[0][0]; xs = np.linspace(x2b, x2b + 0.05, 26); gs = [g(x) for x in xs]
    k = next(k for k in range(25) if np.sign(gs[k]) != np.sign(gs[k + 1]))
    j2_root = brentq(g, xs[k], xs[k + 1], xtol=1e-10)

    out = dict(seed=SEED, e=float(el['e']), i=float(np.degrees(el['i'])), alt_epoch=float(np.linalg.norm(r) - J.RE),
               lat_epoch=float(np.degrees(np.arcsin(r[2] / np.linalg.norm(r)))), elev=float(elev),
               att=dict(al=float(al), de=float(de), ald=float(A['ald']), ded=float(A['ded'])),
               rho=float(rho), rhod=float(rhod), recon_err=recon,
               kep_sph=float(kep_sph), kep_ell=float(kep_ell), j2_ell=float(j2_ell), true_ell=float(truth['alt']),
               twobody_rhod_roots=[[float(x), int(sg)] for x, sg in roots], twobody_rhod_limits=[float(x) for x in lim],
               visibility=best, j2_rhod_root=float(j2_root))
    json.dump(out, open('opt_case.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
