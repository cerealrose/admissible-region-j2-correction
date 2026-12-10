"""Sec. 6.4: astrometric noise against the J2 boundary shift over the 204 population attributables.

Noise model: a tracklet of N equally spaced observations, 1 s apart, with angular noise sigma per
coordinate, fitted by a polynomial in time evaluated at the middle of the arc. The 1-sigma attributable
errors follow from the least-squares covariance (alpha terms divided by cos(delta)). A linear fit gives
the model of review3_worked.py (Sec. 6.3); a cubic fit is what fast LEO passes need to keep the
truncation bias of the rates below the noise (noise_class.py), and raises the rate errors by 2.6 (N = 11)
and 2.8 (N = 6).
Each 1-sigma error is propagated through the two-body perigee boundary at every capped boundary point,
linearly: d(rho-dot) = -[r_p(A + d) - r_min] / (d r_p / d rho-dot), and the four shifts are added in
quadrature. A sample of points is checked against root-finding on the perturbed boundary.
Cases: 10 s, 11 obs, 1 arcsec; 5 s, 6 obs, 2 arcsec.
Output: noise_pop.json
"""
import json
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
import bnd
import j2ar as J
from population3 import load, make_att

CASES = [('10 s, 11 obs, 1 arcsec, linear fit', 1.0, 11, 1.0, 1), ('10 s, 11 obs, 1 arcsec, cubic fit', 1.0, 11, 1.0, 3),
         ('5 s, 6 obs, 2 arcsec, linear fit', 2.0, 6, 1.0, 1), ('5 s, 6 obs, 2 arcsec, cubic fit', 2.0, 6, 1.0, 3)]


def perts(A, sig_as, N, dt, deg):
    t = (np.arange(N) - (N - 1) / 2.0) * dt
    X = np.vander(t, deg + 1, increasing=True); C = np.linalg.inv(X.T @ X)
    s = np.radians(sig_as / 3600); sa = s * np.sqrt(C[0, 0]); sr = s * np.sqrt(C[1, 1])
    c = np.cos(A['de'])
    return {'al': sa / c, 'de': sa, 'ald': sr / c, 'ded': sr}


def job(k):
    r = D[k]
    A, _ = make_att(r['hp'], r['e'], r['i'], r['elev'], r['branch'], np.radians(r['lat']))
    P = [p for p in r['pts'] if p['ra'] <= bnd.CAP]
    out = dict(k=k, lat=r['lat'], pts=[])
    rng = np.random.default_rng(k)
    check = set(rng.choice(len(P), size=min(2, len(P)), replace=False).tolist())
    for j, p in enumerate(P):
        row = dict(tj2=p['t_j2'] * 1e3, tboth=p['t_both'] * 1e3, sig=[], chk=[])
        for lab, sa, N, dt, deg in CASES:
            var = 0.0; varr = 0.0
            for key, dv in perts(A, sa, N, dt, deg).items():
                Ap = dict(A); Ap[key] = A[key] + dv
                f = lambda y: (lambda el: el['a'] * (1 - el['e']) - bnd.RMIN)(J.rv2el(*J.state(p['rho'], y, Ap)))
                dx = -f(p['x']) / p['drp']
                var += dx**2
                if j in check:
                    try:
                        xr = brentq(f, p['x'] - 0.05, p['x'] + 0.05, xtol=1e-12); varr += (xr - p['x'])**2
                    except ValueError:
                        varr = np.nan
            row['sig'].append(float(np.sqrt(var) * 1e3))
            if j in check:
                row['chk'].append(float(np.sqrt(varr) * 1e3))
        out['pts'].append(row)
    return out


D = load()

if __name__ == '__main__':
    with Pool(2) as pool:
        res = pool.map(job, range(len(D)), chunksize=4)
    summ = {}
    for ci, (lab, *_rest) in enumerate(CASES):
        def stats(sel):
            sig = np.array([p['sig'][ci] for r in sel for p in r['pts']])
            tj = np.abs(np.array([p['tj2'] for r in sel for p in r['pts']]))
            tb = np.abs(np.array([p['tboth'] for r in sel for p in r['pts']]))
            return dict(n=int(sig.size), sig_med=float(np.median(sig)), sig_p10=float(np.percentile(sig, 10)),
                        sig_p90=float(np.percentile(sig, 90)), sig_max=float(sig.max()),
                        ratio_j2_med=float(np.median(tj / sig)), ratio_both_med=float(np.median(tb / sig)),
                        j2_gt_1sig=float(np.mean(tj > sig)), j2_gt_3sig=float(np.mean(tj > 3 * sig)),
                        both_gt_1sig=float(np.mean(tb > sig)), both_gt_3sig=float(np.mean(tb > 3 * sig)))
        s = dict(all=stats(res))
        for lat in sorted({r['lat'] for r in res}):
            s[str(lat)] = stats([r for r in res if r['lat'] == lat])
        lin = [(p['sig'][ci], p['chk'][ci]) for r in res for p in r['pts'] if p['chk'] and np.isfinite(p['chk'][ci])]
        lin = np.array(lin)
        s['linear_check'] = dict(n=int(len(lin)), max_rel=float(np.max(np.abs(lin[:, 0] - lin[:, 1]) / lin[:, 1])),
                                 med_rel=float(np.median(np.abs(lin[:, 0] - lin[:, 1]) / lin[:, 1])))
        summ[lab] = s
    json.dump(dict(summary=summ), open('noise_pop.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))
