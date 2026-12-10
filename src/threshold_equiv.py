"""Sec. 6.4: threshold equivalent of the dynamical correction for each population attributable.

For each of the 204 geometries of population3.py, the net capped area change of the J2 dynamics
(spherical surface) is divided by the area excluded per kilometre rise of the threshold, both to
first order along the two-body boundary: h_eq = sum(t_j2) / sum(1/|d r_p / d rho-dot|).
This is the definition used for the worked example in worked3.py (equiv_raise_km, 1.96 km).
Positive values act like a rise of the threshold. Output: threshold_equiv.json
"""
import json
import numpy as np
import bnd
from population3 import load

if __name__ == '__main__':
    d = load()
    rows = []
    for r in d:
        P = [p for p in r['pts'] if p['ra'] <= bnd.CAP]
        if not P:
            continue
        h = sum(p['t_j2'] for p in P) / sum(1 / abs(p['drp']) for p in P)
        rows.append(dict(lat=r['lat'], hp=r['hp'], e=r['e'], i=r['i'], branch=r['branch'], h_eq=float(h)))
    H = np.array([x['h_eq'] for x in rows])
    by = {}
    for lat in sorted({x['lat'] for x in rows}):
        s = np.array([x['h_eq'] for x in rows if x['lat'] == lat])
        by[str(lat)] = dict(n=len(s), min=float(s.min()), max=float(s.max()), median=float(np.median(s)))
    out = dict(n=len(rows), min=float(H.min()), max=float(H.max()), median=float(np.median(H)),
               by_station=by, rows=rows)
    json.dump(out, open('threshold_equiv.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
