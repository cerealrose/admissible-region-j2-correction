"""False exclusions and admissions, window dependence and error statistics of the classification test."""
import numpy as np, json
d = json.load(open('classify.json')); H = 100.0; g = lambda k: np.array([o[k] for o in d]); n = len(d)
ks, je, js, ts, te, hp = g('kep_sph'), g('j2_ell'), g('j2_sph'), g('true_sph'), g('true_ell'), g('hp'); out = {}
for name, pred in (('standard', ks), ('corrected', je)):
    out[name] = dict(false_exclusions=int(np.sum((pred < H) & (te >= H))), false_admissions=int(np.sum((pred >= H) & (te < H))))
out['admissible'] = int(np.sum(te >= H)); out['standard']['excluded_share_of_admissible'] = float(np.sum((ks < H) & (te >= H)) / np.sum(te >= H))
for w in (20, 10, 5):
    m = np.abs(hp - H) <= w; out['window_%d' % w] = dict(n=int(m.sum()), standard=float(100 * np.mean((ks[m] >= H) != (te[m] >= H))), corrected=float(100 * np.mean((je[m] >= H) != (te[m] >= H))))
e = ks - te; out['standard_minus_ell_truth'] = dict(min=float(e.min()), max=float(e.max()), rms=float(np.sqrt(np.mean(e**2))))
e = ks - ts; out['standard_minus_sph_truth'] = dict(min=float(e.min()), max=float(e.max()), rms=float(np.sqrt(np.mean(e**2))))
out['corrected_err'] = dict(h_max=float(np.abs(je - te).max()), h_rms=float(np.sqrt(np.mean((je - te)**2))), r_max=float(np.abs(js - ts).max()), r_rms=float(np.sqrt(np.mean((js - ts)**2))))
json.dump(out, open('classify_split.json', 'w'), indent=1); print(json.dumps(out, indent=1))
