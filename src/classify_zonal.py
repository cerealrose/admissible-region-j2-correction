"""Classification test of Sec. 6.2 (Table 4) against a J2-J6 truth: the same 2000 objects as classify.py
(seeds 0-1999, h = 100 km), with the minimum altitude integrated under zonal harmonics J2 to J6 while the
predictor keeps J2 only. Tests whether the 0.25 km margin also covers J3-J6 -> classify_zonal.json."""
import numpy as np, json, j2ar as J
from multiprocessing import Pool
from classify_holdout import rates
def job(seed, H=100.0):
    rng = np.random.default_rng(seed)
    e = np.exp(rng.uniform(np.log(0.003), np.log(0.7))); i = np.arccos(rng.uniform(-1, 1)); w, nu, Om = rng.uniform(0, 2 * np.pi, 3)
    hp = rng.uniform(H - 20, H + 20); a = (J.RE + hp) / (1 - e)
    r0, v0 = J.coe2rv(a, e, i, w, nu, Om=Om)
    t = J.true_min_alt(r0, v0, field='zonal')
    phi, rad, rhat = J.predicted_track(r0, v0); phi2, rad2, rhat2 = J.predicted_track(r0, v0, dyn=False)
    el = J.rv2el(r0, v0)
    return dict(seed=seed, H=H, e=e, true_sph=t['r'] - J.RE, true_ell=t['alt'],
                kep_sph=el['a'] * (1 - el['e']) - J.RE, j2_sph=J._parab_min(rad) - J.RE,
                kep_ell=J._parab_min(rad2 - J.surface_radius(rhat2[:, 2])),
                j2_ell=J._parab_min(rad - J.surface_radius(rhat[:, 2])))
if __name__ == '__main__':
    with Pool(2) as p: out = p.map(job, range(2000), chunksize=10)
    res = rates(out, 100.0)
    old = {r['seed'] if 'seed' in r else k: r for k, r in enumerate(json.load(open('classify.json')))}
    d = [abs(o['true_ell'] - old[o['seed']]['true_ell']) for o in out if o['seed'] in old]
    res['max_J3J6_shift_of_hstar_km'] = float(max(d)) if d else None
    print(json.dumps(res))
    json.dump(dict(summary=res, rows=out), open('classify_zonal.json', 'w'), default=float)
