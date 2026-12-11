"""Rows of Tables B2, B3, S1 and S2 with amplitudes to three decimals, from numerics.json and t5extra.json,
so that each printed percentage can be recomputed from the printed amplitudes -> tables3d.json."""
import json
d = json.load(open('numerics.json')); t = json.load(open('t5extra.json'))
R = {(r['tab'], r['a'], r['e'], r['i']): r for r in d['rows']}
f3 = lambda x: '$%.3f$' % x; f1 = lambda x: '$%.1f$' % x
out = {}
out['B2'] = [dict(e=k[2], i=k[3], ana=r['ana'], num=r['num'], err=r['err']) for k, r in R.items() if k[0] == 'T3']
out['B3'] = [dict(a=k[1], e=k[2], i=k[3], ana=r['ana'], num=r['num'], err=r['err']) for k, r in R.items() if k[0] == 'T4']
s1 = [dict(e0=x['e0'], num=x['num'], sca=x['sca'], err=x['sca_err']) for x in t]
s1 += [dict(e0=k[2], num=r['num'], sca=r['ana'], err=r['err']) for k, r in R.items() if k[0] == 'T5']
out['S1'] = sorted(s1, key=lambda x: x['e0'])
keys = [k for k in R if k[0] in ('T3',)] + [k for k in R if k[0] == 'T4' and k[1:] in ((26560, .01, 55.0), (42164, .01, 5.0), (42164, .05, 10.0))] \
     + [k for k in R if k[0] == 'T5' and k[2] in (.0005, .005, .01)]
out['S2'] = [dict(a=k[1], e=k[2], i=k[3], ana=R[k]['ana'], err=R[k]['err'], err6=R[k]['err6']) for k in keys]
for name, rows in out.items():
    print(name)
    for r in rows: print('  ', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
json.dump(out, open('tables3d.json', 'w'), indent=1)
