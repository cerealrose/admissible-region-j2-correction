"""Summary of the refined population study: Table 6, sign-rule statistics, one-step check."""
import numpy as np, json, bnd
from population3 import load
d = load(); out = {}
def cap(r): return [p for p in r['pts'] if p['ra'] <= bnd.CAP]
def summ(sel):
    P = [p for r in sel for p in cap(r)]; t = np.array([p['t_j2'] for p in P]); tb = np.array([p['t_both'] for p in P])
    net = np.array([100 * sum(p['t_j2'] for p in cap(r)) * r['s'] / r['areacap'] for r in sel])
    netb = np.array([100 * sum(p['t_both'] for p in cap(r)) * r['s'] / r['areacap'] for r in sel])
    return dict(n_geo=len(sel), n_pts=len(P), loose_frac=float(np.mean(t < 0)), med_shift=float(np.median(np.abs(t)) * 1e3),
                p10=float(np.percentile(np.abs(t), 10) * 1e3), p90=float(np.percentile(np.abs(t), 90) * 1e3),
                net_med=float(np.median(net)), net_min=float(net.min()), net_max=float(net.max()),
                netb_med=float(np.median(netb)), netb_min=float(netb.min()), netb_max=float(netb.max()), both_loose_frac=float(np.mean(tb < 0)),
                step=[float(min(r['s'] for r in sel)), float(max(r['s'] for r in sel))])
out['all'] = summ(d)
for lat in sorted(set(r['lat'] for r in d)): out['lat%g' % lat] = summ([r for r in d if r['lat'] == lat])
P = [p for r in d for p in cap(r)]
lat = np.abs([p['lat'] for p in P]); t = np.array([p['t_j2'] for p in P]); e = np.array([p['e'] for p in P]); inc = np.radians([p['inc'] for p in P])
pole = np.array([p['poleward'] for p in P]); outb = np.array([p['outbound'] for p in P]); tight = t > 0
rule = lat < 35.264; nc = np.sin(np.radians(lat))**2 < 0.5 * np.sin(inc)**2
out['e_range'] = [float(e.min()), float(e.max())]
out['rule'] = dict(agree=float(np.mean(tight == rule)), nc_agree=float(np.mean(tight == nc)), nc_agree_e01=float(np.mean((tight == nc)[e < 0.1])))
bins = [(0, 10), (10, 20), (20, 25), (25, 30), (30, 35.264), (35.264, 40), (40, 45), (45, 50), (50, 60), (60, 90)]
out['latbins'] = [dict(lo=lo, hi=hi, n=int(m.sum()), tight_frac=float(tight[m].mean()), agree=float(np.mean(tight[m] == rule[m])),
                       med_abs=float(np.median(np.abs(t[m])) * 1e3)) for lo, hi in bins for m in [(lat >= lo) & (lat < hi)] if m.sum()]
out['band_extent'] = dict(lowest_loosened=float(lat[~tight].min()), highest_tightened=float(lat[tight].max()))
for lo, hi in ((20, 45), (25, 40)):
    m = (lat >= lo) & (lat < hi); same = pole == outb
    out['band_%d_%d' % (lo, hi)] = dict(n=int(m.sum()), agree=float(np.mean(tight[m] == rule[m])), tight_frac=float(tight[m].mean()),
        tight_if_same=float(tight[m & same].mean()), n_same=int((m & same).sum()), tight_if_diff=float(tight[m & ~same].mean()), n_diff=int((m & ~same).sum()),
        refined_agree=float(np.mean(tight[m] == same[m])), exc_med=float(np.median(np.abs(t[m & (tight != rule)])) * 1e3), exc_max=float(np.abs(t[m & (tight != rule)]).max() * 1e3))
m = (lat < 20) | (lat >= 45); out['outside_20_45'] = dict(n=int(m.sum()), agree=float(np.mean(tight[m] == rule[m])))
exc = tight != rule; out['exceptions'] = dict(n=int(exc.sum()), lat=[float(lat[exc].min()), float(lat[exc].max())])
V = np.array([v for r in d for v in r['val']]); rel = np.abs(V[:, 1] - V[:, 0]) / np.abs(V[:, 1])
out['onestep'] = dict(n=len(V), med=float(np.median(rel)), p90=float(np.percentile(rel, 90)), max=float(rel.max()))
out['lat_range_by_station'] = {('%g' % la): [float(min(abs(p['lat']) for r in d if r['lat'] == la for p in cap(r))), float(max(abs(p['lat']) for r in d if r['lat'] == la for p in cap(r)))] for la in sorted(set(r['lat'] for r in d))}
out['tboth_range_ms'] = [float(min(p['t_both'] for p in P) * 1e3), float(max(p['t_both'] for p in P) * 1e3)]; out['tj2_range_ms'] = [float(t.min() * 1e3), float(t.max() * 1e3)]
json.dump(out, open('population3_summary.json', 'w'), indent=1); print(json.dumps(out, indent=1))
