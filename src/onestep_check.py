"""Accuracy of the one-step boundary update against root-finding on the predictor,
at three randomly chosen capped boundary points per geometry of the population study (seed 3)."""
import numpy as np, json, j2ar as J, bnd
from scipy.optimize import brentq
from population3 import make_att, load
d = load(); rng = np.random.default_rng(3); rel = []; fail = 0
for r in d:
    A, _ = make_att(r['hp'], r['e'], r['i'], r['elev'], r['branch'], np.radians(r['lat']))
    good = [p for p in r['pts'] if p['ra'] <= bnd.CAP]
    for j in rng.choice(len(good), 3, replace=False):
        p = good[j]; f = lambda y: J.predicted_min_radius_general(*J.state(p['rho'], y, A), N=32, M=2048) - bnd.RMIN
        x0 = p['x']; s = p['t_j2'] * p['side']
        try:
            xe = brentq(f, x0 + s - abs(s) * 0.5 - 1e-4, x0 + s + abs(s) * 0.5 + 1e-4, xtol=1e-12); rel.append(abs(xe - x0 - s) / abs(xe - x0))
        except ValueError:
            fail += 1
rel = np.array(rel); out = dict(n=len(rel) + fail, bracket_fail=fail, med=float(np.median(rel)), p90=float(np.percentile(rel, 90)), p99=float(np.percentile(rel, 99)), max=float(rel.max()))
json.dump(out, open('onestep_check.json', 'w'), indent=1); print(out)
