"""Integration check of the epoch-phase-free padding of Online Resource 1, Sect. S4.
For every near-circular orbit of Table 1 (e <= 0.02; 144 phases each, from sweep.json) the padded
two-body test r_p(t0) - Sigma' must not exceed the integrated minimum radius r_star. Sigma' is
max over omega of max_u r_p(u) - min_u r(u) from the vector closed forms, evaluated with the
osculating epoch a, e, i, which is what a candidate provides -> s4_check.json."""
import numpy as np, json, j2ar as J
rows = [r for r in json.load(open('sweep.json')) if r['e'] <= 0.02]
u = np.linspace(0, 2 * np.pi, 3601); W = np.radians(np.arange(0, 360, 2.0))
cache = {}
def sigma(a, e, i0):
    k = (a, e, i0)
    if k not in cache:
        i = np.radians(i0)
        cache[k] = max(J.rp_vector_form(u, a, e * np.cos(w), e * np.sin(w), i).max()
                       - J.radius_curve(u, a, e * np.cos(w), e * np.sin(w), i).min() for w in W)
    return cache[k]
out = []
for r in rows:
    S = sigma(r['a'], r['e'], r['i'])
    out.append(dict(a=r['a'], e=r['e'], i=r['i'], w=r['w'], nu=r['nu'], sigma=S,
                    slack=r['rstar'] - (r['kep'] - S)))   # >= 0 means the padding is conservative
summ = {}
for k in sorted(set((o['a'], o['e'], o['i']) for o in out)):
    s = [o['slack'] for o in out if (o['a'], o['e'], o['i']) == k]
    summ['%g,%g,%g' % k] = dict(n=len(s), sigma=cache[k], min_slack=min(s), max_slack=max(s))
    print(k, 'Sigma %.2f km  slack min %.3f max %.2f km' % (cache[k], min(s), max(s)))
print('orbits', len(out), 'violations', sum(o['slack'] < 0 for o in out))
json.dump(dict(rows=out, summary=summ), open('s4_check.json', 'w'), indent=1)
