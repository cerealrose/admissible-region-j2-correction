"""Checks of the population pipeline: (i) the worked-example attributable run through the same code
reproduces the converged area changes of Table 5; (ii) regression of three stored geometries."""
import numpy as np, json, j2ar as J, bnd, population3 as P3
A0 = json.load(open('att_leo.json')); A = {k: (np.array(v) if isinstance(v, list) else v) for k, v in A0.items() if k != 'truth'}
r = P3.analyse_att(A); C = [p for p in r['pts'] if p['ra'] <= bnd.CAP]; w = json.load(open('worked3.json')); cv = json.load(open('converge.json'))
out = dict(step=r['s'], n=len(C), areacap=r['areacap'], areacap_worked=w['A_Kcap'])
lim = {k: 2 * cv['0.5'][k] - cv['1.0'][k] for k in ('t_j2', 't_ell', 't_both')}
for k in ('t_j2', 't_ell', 't_both'):
    v = 100 * sum(p[k] for p in C) * r['s'] / r['areacap']; out[k] = dict(population_scheme=v, table5_limit=lim[k], rel_diff=abs(v / lim[k] - 1))
d = P3.load(); reg = []
for j in (3, 77, 150):
    q = d[j]; n = P3.analyse((q['hp'], q['e'], q['i'], q['elev'], q['branch'], q['lat']))
    reg.append(bool(len(n['pts']) == len(q['pts']) and abs(n['areacap'] - q['areacap']) < 1e-9 and max(abs(a['t_both'] - b['t_both']) for a, b in zip(n['pts'], q['pts'])) < 1e-12))
out['regression_ok'] = reg
json.dump(out, open('population3_check.json', 'w'), indent=1); print(json.dumps(out, indent=1))
