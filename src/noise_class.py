"""Sec. 6.2: near-threshold classification from simulated noisy optical tracklets.

Objects: the 2000-object sample of classify.py (same seeds, same integrated truth). An object is kept if,
at its epoch, it is at least 300 km above the ellipsoid, it is seen at 20 deg elevation or more from the
nearest of the five population stations (by latitude) once the station longitude is chosen to put it on the
meridian, and some Sun direction leaves the station in nautical darkness (Sun below -12 deg) with the
object outside the Earth's cylindrical shadow. J2 and the ellipsoid are axially symmetric, so the choice
of longitude only fixes the sidereal time and leaves the truth unchanged.

Tracklets: the object is integrated with J2 over the arc and the station rotates with the Earth.
Topocentric right ascension and declination are sampled every 1 s and Gaussian noise is added
(sigma/cos(delta) in alpha, sigma in delta). A cubic in time is fitted to each angle and evaluated at the
epoch, the middle of the arc, to give the attributable; a quadratic leaves truncation errors of up to
92 m/s (fit_order_check.py) in the rebuilt velocity on fast passes. Lines of sight within 15 deg of the celestial pole, where
right ascension is singular, are excluded. Cases: 10 s, 11 obs, 1 arcsec; 5 s, 6 obs,
2 arcsec; K draws each, plus the noise-free fit.

Test: with the attributable from the tracklet, the candidate at the object's true (rho, rho-dot) is
admitted or rejected by the two-body perigee constraint (r_p - R >= h) and by the J2 constraint above the
ellipsoid, Eq. (26), plain and with the inclusive margin of 0.25 km, and compared with the integrated
truth (minimum altitude above the ellipsoid over 1.1 periods >= h, h = 100 km).
Output: noise_class.json
"""
import json
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp
import j2ar as J
from population3 import station, WE

H = 100.0
EPS = 0.25
K = 40
ST = np.radians([0.0, -17.83, -32.38, 45.0, 60.0])
CASES = [('10 s, 11 obs, 1 arcsec', 1.0, 11), ('5 s, 6 obs, 2 arcsec', 2.0, 6)]
TRUTH = json.load(open('classify.json'))


def obj(seed):
    rng = np.random.default_rng(seed)          # same draw sequence as classify.job
    e = np.exp(rng.uniform(np.log(0.003), np.log(0.7))); i = np.arccos(rng.uniform(-1, 1))
    w, nu, Om = rng.uniform(0, 2 * np.pi, 3)
    hp = rng.uniform(80, 120); a = (J.RE + hp) / (1 - e)
    return J.coe2rv(a, e, i, w, nu, Om=Om)


def rotz(lam):
    c, s = np.cos(lam), np.sin(lam)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def lit_possible(r, up):
    east = np.array([0, 1.0, 0]); north = np.cross(up, east)
    az = np.radians(np.arange(0, 360, 5.0))[:, None]; el = np.radians(np.arange(-12, -60, -1.0))[None, :]
    S = (np.cos(el) * np.cos(az))[..., None] * north + (np.cos(el) * np.sin(az))[..., None] * east + np.sin(el)[..., None] * up
    proj = S @ r
    perp = np.linalg.norm(r[None, None, :] - proj[..., None] * S, axis=-1)
    return bool(np.any((proj > 0) | (perp > J.RE)))


def angles(R, Q):
    L = R - Q; L /= np.linalg.norm(L, axis=1)[:, None]
    return np.unwrap(np.arctan2(L[:, 1], L[:, 0])), np.arcsin(L[:, 2])


def attributable(t, al, de):
    pa = np.polyfit(t, al, 3); pd = np.polyfit(t, de, 3)
    return pa[3], pd[3], pa[2], pd[2]


def job(seed):
    r0, v0 = obj(seed)
    alt = np.linalg.norm(r0) - J.surface_radius(r0[2] / np.linalg.norm(r0))
    if alt < 300:
        return None
    lat = np.arcsin(r0[2] / np.linalg.norm(r0)); s = ST[np.argmin(np.abs(ST - lat))]
    Rz = rotz(-np.arctan2(r0[1], r0[0])); r, v = Rz @ r0, Rz @ v0
    q, qd, up = station(s)
    los = r - q; elev = np.degrees(np.arcsin(los @ up / np.linalg.norm(los)))
    if elev < 20 or abs(los[2] / np.linalg.norm(los)) > np.sin(np.radians(75)) or not lit_possible(r, up):
        return None
    rho = np.linalg.norm(los); uh = los / rho; rhod = uh @ (v - qd)
    sol = solve_ivp(lambda t, y: np.r_[y[3:], J.acc_j2(y[:3])], (0, 5.0), np.r_[r, v], method='DOP853',
                    rtol=1e-12, atol=1e-12, dense_output=True)
    solb = solve_ivp(lambda t, y: np.r_[y[3:], J.acc_j2(y[:3])], (0, -5.0), np.r_[r, v], method='DOP853',
                     rtol=1e-12, atol=1e-12, dense_output=True)
    pos = lambda t: sol.sol(t)[:3] if t >= 0 else solb.sol(t)[:3]
    tru = TRUTH[seed]
    out = dict(seed=seed, e=tru['e'], i=tru['i'], alt=float(alt), elev=float(elev), station=float(np.degrees(s)),
               true=tru['true_ell'], cases=[])
    rng = np.random.default_rng(10_000 + seed)
    for lab, sig_as, N in CASES:
        t = np.arange(N) - (N - 1) / 2.0
        R = np.array([pos(tk) for tk in t]); Q = np.array([rotz(WE * tk) @ q for tk in t])
        al0, de0 = angles(R, Q)
        sig = np.radians(sig_as / 3600)
        res = dict(case=lab, kep=[], j2=[])
        for k in range(K + 1):
            if k == 0:
                al, de = al0, de0
            else:
                al = al0 + rng.normal(0, sig, N) / np.cos(de0); de = de0 + rng.normal(0, sig, N)
            a_, d_, ad_, dd_ = attributable(t, al, de)
            A = dict(q=q, qd=qd, al=a_, de=d_, ald=ad_, ded=dd_)
            rs, vs = J.state(rho, rhod, A)
            el = J.rv2el(rs, vs)
            res['kep'].append(float(el['a'] * (1 - el['e']) - J.RE))
            res['j2'].append(float(J.predicted_min_alt(rs, vs)))
            if k == 0:
                res['fit_state_err_m'] = [float(np.linalg.norm(rs - r) * 1e3), float(np.linalg.norm(vs - v) * 1e6)]
        out['cases'].append(res)
    return out


if __name__ == '__main__':
    with Pool(2) as pool:
        res = [x for x in pool.map(job, range(2000), chunksize=8) if x is not None]
    summ = dict(n=len(res), n_admissible=int(sum(x['true'] >= H for x in res)))
    for ci, (lab, *_r) in enumerate(CASES):
        tr = np.array([x['true'] >= H for x in res])
        def rates(key, idx, eps=0.0):
            v = np.array([x['cases'][ci][key][kk] for x in res for kk in idx]) + eps
            t = np.repeat(tr, len(idx))
            adm = v >= H
            return dict(err=float(np.mean(adm != t)), false_reject=float(np.mean(~adm[t])),
                        false_admit=float(np.mean(adm[~t])))
        noisy = list(range(1, K + 1))
        dj = np.array([x['cases'][ci]['j2'][kk] - x['cases'][ci]['j2'][0] for x in res for kk in noisy])
        dk = np.array([x['cases'][ci]['kep'][kk] - x['cases'][ci]['kep'][0] for x in res for kk in noisy])
        fe = np.array([x['cases'][ci]['fit_state_err_m'] for x in res])
        summ[lab] = dict(noise_free=dict(kep=rates('kep', [0]), j2=rates('j2', [0]), j2_incl=rates('j2', [0], EPS)),
                         noisy=dict(kep=rates('kep', noisy), j2=rates('j2', noisy), j2_incl=rates('j2', noisy, EPS)),
                         dh_j2=dict(med_abs=float(np.median(np.abs(dj))), p90_abs=float(np.percentile(np.abs(dj), 90)),
                                    p99_abs=float(np.percentile(np.abs(dj), 99)), max_abs=float(np.abs(dj).max())),
                         dh_kep=dict(med_abs=float(np.median(np.abs(dk))), p90_abs=float(np.percentile(np.abs(dk), 90))),
                         fit_err_max=dict(pos_m=float(fe[:, 0].max()), vel_mm_s=float(fe[:, 1].max())))
    json.dump(dict(summary=summ, objects=res), open('noise_class.json', 'w'))
    print(json.dumps(summ, indent=1))
