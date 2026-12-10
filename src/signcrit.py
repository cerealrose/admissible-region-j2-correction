"""First-order closed form for the two-body perigee overestimate of an eccentric candidate,
  r_p(t0) - r_star = J2 R^2 / (2 e r_p) * G,
  G = (1 - x^3) - 3 x (1 - x^2) sin^2(phi0) - 3 r_p * Int_{t0}^{t_p} sin^2(phi) d(1/r),   x = r_p / r0,
with the integral taken along the reference conic from the epoch to the next perigee passage.
Checked against the predictor at the capped boundary points of the population study."""
import numpy as np, json, j2ar as J, bnd
def G_closed(r0, v0):
    rn = np.linalg.norm(r0); h = np.cross(r0, v0); hn = np.linalg.norm(h); ev = np.cross(v0, h) / J.MU - r0 / rn; e = np.linalg.norm(ev)
    p = hn**2 / J.MU; P = ev / e; Q = np.cross(h / hn, P); nu0 = np.arctan2(r0 @ Q, r0 @ P); c0, s0 = np.cos(nu0), np.sin(nu0)
    rp = p / (1 + e); x = rp / rn; sphi0 = r0[2] / rn; Pz, Qz = P[2], Q[2]
    I = (e / p) * (Pz**2 * (1 - c0**3) / 3 + (2 / 3) * Pz * Qz * s0**3 + Qz**2 * (2 / 3 - c0 + c0**3 / 3))   # Int sin^2(phi) d(1/r), epoch -> perigee
    G = (1 - x**3) - 3 * x * (1 - x**2) * sphi0**2 - 3 * rp * I
    return G, e, rp, x, sphi0**2, I / (1 / rp - 1 / rn)
if __name__ == '__main__':
    from population3 import make_att, load
    d = load(); rows = []
    for r in d:
        A, _ = make_att(r['hp'], r['e'], r['i'], r['elev'], r['branch'], np.radians(r['lat']))
        for p in r['pts']:
            if p['ra'] > bnd.CAP: continue
            G, e, rp, x, s2, sbar = G_closed(*J.state(p['rho'], p['x'], A))
            rows.append((abs(p['lat']), -p['g_j2'], J.J2 * J.RE**2 / (2 * e * rp) * G, e, x, s2, sbar, p['outbound']))
    R = np.array(rows, float); lat, tru, cf, e, x, s2, sbar, outb = R.T
    out = dict(n=len(R), sign_agree=float(np.mean(np.sign(tru) == np.sign(cf))), max_abs_diff_km=float(np.abs(tru - cf).max()), rms_diff_km=float(np.sqrt(np.mean((tru - cf)**2))),
               rms_true_km=float(np.sqrt(np.mean(tru**2))), range_true_km=[float(tru.min()), float(tru.max())])
    m = np.sign(tru) != np.sign(cf); out['disagree_max_abs_true_km'] = float(np.abs(tru[m]).max()) if m.any() else 0.0
    for lo, hi in ((0, 20), (20, 45), (45, 90)):
        mm = (lat >= lo) & (lat < hi); out['sign_agree_%d_%d' % (lo, hi)] = float(np.mean(np.sign(tru[mm]) == np.sign(cf[mm])))
    out['x_range'] = [float(x.min()), float(x.max())]
    inb = outb == 0; out['inbound_sbar_range'] = [float(sbar[inb].min()), float(sbar[inb].max())]
    # two limiting statements
    thr = (1 + x + x * x) / (3 * x * (1 + x)); out['sin2_guaranteed_loosen_range'] = [float(thr.min()), float(thr.max())]
    out['inbound_above_thr_all_loosen'] = bool(np.all(tru[inb & (s2 > thr)] < 0)); out['n_inbound_above_thr'] = int((inb & (s2 > thr)).sum())
    json.dump(out, open('signcrit.json', 'w'), indent=1); print(json.dumps(out, indent=1))
