"""Hold-out and higher-threshold versions of the classification test of Sec. 6.2 (Table 4).
Same generator as classify.py with fresh seeds: (i) h = 100 km, seeds 2000-3999, a draw not used to set
the margin epsilon = 0.25 km; (ii) h = 200 km, seeds 4000-5999, perigee altitudes 180 to 220 km, where
drag moves the minimum altitude by at most 0.03 km (Sec. 6.1) -> classify_holdout.json."""
import numpy as np, json, j2ar as J
from multiprocessing import Pool
EPS = 0.25
def job(args):
    seed, H = args
    rng = np.random.default_rng(seed)
    e = np.exp(rng.uniform(np.log(0.003), np.log(0.7))); i = np.arccos(rng.uniform(-1, 1)); w, nu, Om = rng.uniform(0, 2 * np.pi, 3)
    hp = rng.uniform(H - 20, H + 20); a = (J.RE + hp) / (1 - e)
    r0, v0 = J.coe2rv(a, e, i, w, nu, Om=Om)
    t = J.true_min_alt(r0, v0)
    phi, rad, rhat = J.predicted_track(r0, v0); phi2, rad2, rhat2 = J.predicted_track(r0, v0, dyn=False)
    el = J.rv2el(r0, v0)
    return dict(seed=seed, H=H, e=e, i=float(np.degrees(i)), hp=hp, true_sph=t['r'] - J.RE, true_ell=t['alt'],
                kep_sph=el['a'] * (1 - el['e']) - J.RE, j2_sph=J._parab_min(rad) - J.RE,
                kep_ell=J._parab_min(rad2 - J.surface_radius(rhat2[:, 2])),
                j2_ell=J._parab_min(rad - J.surface_radius(rhat[:, 2])))
def rates(rows, H):
    ts, te = np.array([r['true_sph'] for r in rows]) >= H, np.array([r['true_ell'] for r in rows]) >= H
    f = lambda k, d=0.0: np.array([r[k] for r in rows]) + d >= H
    mis = lambda c, t: float(100 * np.mean(c != t))
    j2 = np.array([r['j2_ell'] for r in rows]); err = np.abs(j2 - np.array([r['true_ell'] for r in rows]))
    return dict(n=len(rows), admissible=int(te.sum()),
                standard=[mis(f('kep_sph'), ts), mis(f('kep_sph'), te)], j2_sph=[mis(f('j2_sph'), ts), mis(f('j2_sph'), te)],
                kep_ell=[mis(f('kep_ell'), ts), mis(f('kep_ell'), te)], j2_ell=[mis(f('j2_ell'), ts), mis(f('j2_ell'), te)],
                std_rejects_admissible=int(np.sum(te & ~f('kep_sph'))), std_admits_inadmissible=int(np.sum(~te & f('kep_sph'))),
                max_pred_err=float(err.max()),
                inclusive_rejects_admissible=int(np.sum(te & ~f('j2_ell', EPS))), inclusive_admits_inadmissible=int(np.sum(~te & f('j2_ell', EPS))),
                safety_rejects_admissible=int(np.sum(te & ~f('j2_ell', -EPS))), safety_admits_inadmissible=int(np.sum(~te & f('j2_ell', -EPS))))
if __name__ == '__main__':
    args = [(s, 100.0) for s in range(2000, 4000)] + [(s, 200.0) for s in range(4000, 6000)]
    with Pool(2) as p: out = p.map(job, args, chunksize=10)
    res = {str(int(H)): rates([o for o in out if o['H'] == H], H) for H in (100.0, 200.0)}
    for H, r in res.items(): print(H, json.dumps(r))
    json.dump(dict(summary=res, rows=out), open('classify_holdout.json', 'w'), default=float)
