"""Population study, refined: stations on the reference ellipsoid (geodetic latitude), rho grid
resolved along the capped perigee boundary, areas Richardson-extrapolated in the rho step.
Adds a mid-latitude station so that epoch latitudes between 20 and 45 deg are sampled."""
import numpy as np, json, sys, j2ar as J, bnd
from scipy.optimize import brentq
from multiprocessing import Pool
WE = 7.2921159e-5
E2 = J.FLAT * (2 - J.FLAT)
STATIONS = (0.0, -17.83, -32.38, 45.0, 60.0)     # geodetic latitude, deg
NFINE = 200                                       # rho values along the capped boundary (step s); every other one gives step 2s

def load(fn='population3.json'):
    """Stored output of this script; reads the gzipped copy if the plain file is absent."""
    import gzip, os
    return json.load(open(fn)) if os.path.exists(fn) else json.load(gzip.open(fn + '.gz', 'rt'))

def station(lat):
    """Station on the reference ellipsoid at geodetic latitude lat; returns q, qdot and the local vertical."""
    N = J.RE / np.sqrt(1 - E2 * np.sin(lat)**2)
    q = np.array([N * np.cos(lat), 0.0, N * (1 - E2) * np.sin(lat)])
    return q, np.cross([0, 0, WE], q), np.array([np.cos(lat), 0.0, np.sin(lat)])

def make_att(hp, e, i0, elev, branch, lat):
    q, qd, up = station(lat); a = (J.RE + hp) / (1 - e); i = np.radians(i0)
    for Om in np.radians(np.arange(-120, 121, 1.0)):
        for u in np.radians(np.arange(-90, 91, 1.0)) + (0 if branch == 0 else np.pi):
            nu = u - 0.3                               # omega fixed at 0.3 rad
            r, v = J.coe2rv(a, e, i, 0.3, nu, Om=Om); rv = r - q
            el = np.degrees(np.arcsin(rv @ up / np.linalg.norm(rv)))
            if abs(el - elev) < 0.5:
                rho = np.linalg.norm(rv); uh = rv / rho; rvd = v - qd; rhod = uh @ rvd; duh = (rvd - rhod * uh) / rho
                de = np.arcsin(uh[2]); al = np.arctan2(uh[1], uh[0])
                ua = np.array([-np.cos(de) * np.sin(al), np.cos(de) * np.cos(al), 0]); ud = np.array([-np.sin(de) * np.cos(al), -np.sin(de) * np.sin(al), np.cos(de)])
                return dict(q=q, qd=qd, al=al, de=de, ald=duh @ ua / np.cos(de)**2, ded=duh @ ud), (r, v)
    return None

def extra(A, p):
    """Heading and radial direction of a boundary candidate."""
    r0, v0 = J.state(p['rho'], p['x'], A); rn = np.linalg.norm(r0); rd = r0 @ v0 / rn
    sdot = (v0[2] * rn - r0[2] * rd) / rn**2           # d(sin phi)/dt
    el = J.rv2el(r0, v0)
    p['poleward'] = bool(np.sign(r0[2]) * sdot > 0); p['outbound'] = bool(rd > 0); p['inc'] = float(np.degrees(el['i'])); p['alt'] = float(rn - J.RE)
    return p

def analyse_att(A):
    """Capped two-body area, boundary points on the fine rho grid and one-step shifts for one attributable."""
    xs_ = np.linspace(0.5, 8000, 1600); D = np.array([(lambda B, C: B * B - 2 * C)(*J.B_C(x, A)) for x in xs_]); rmax = xs_[D > 0].max()
    # coarse pass: areas of the two-body region (smooth integrand) and extent of the capped boundary
    rhos = np.linspace(1, rmax - 0.5, 80); dr = rhos[1] - rhos[0]; area = 0; areacap = 0; lo_b = None; hi_b = None
    for rho in rhos:
        R, lim = bnd.roots_at(A, rho)
        if lim is None: continue
        lo, hi = lim; xs = np.linspace(lo, hi, 100)[1:-1]; ok = []; okc = []
        for x in xs:
            el = J.rv2el(*J.state(rho, x, A)); good = el['a'] * (1 - el['e']) >= bnd.RMIN; ok.append(good); okc.append(good and el['e'] < 1 and el['a'] * (1 + el['e']) <= bnd.CAP)
        area += np.mean(ok) * (hi - lo) * dr; areacap += np.mean(okc) * (hi - lo) * dr
        for x, side in R:
            el = J.rv2el(*J.state(rho, x, A))
            if el['e'] < 0.999 and el['a'] * (1 + el['e']) <= bnd.CAP:
                lo_b = rho if lo_b is None else min(lo_b, rho); hi_b = rho if hi_b is None else max(hi_b, rho)
    if lo_b is None: return None
    # fine pass along the capped boundary
    a_, b_ = max(lo_b - dr, 0.5), min(hi_b + dr, rmax - 0.25); s = (b_ - a_) / NFINE
    grid = a_ + s * (np.arange(NFINE) + 0.5); pts = []
    for k, rho in enumerate(grid):
        R, lim = bnd.roots_at(A, rho)
        for x, side in R:
            p = bnd.point(A, rho, x, side)
            if 'g_j2' not in p: continue
            p['k'] = k; pts.append(extra(A, p))
    # one-step validation against the exact root at three points
    val = []; good = [p for p in pts if p['ra'] <= bnd.CAP]
    for p in good[::max(1, len(good) // 3)][:3]:
        f = lambda y: J.predicted_min_radius_general(*J.state(p['rho'], y, A), N=32, M=2048) - bnd.RMIN
        x0 = p['x']; sft = p['t_j2'] * p['side']
        try:
            xe = brentq(f, x0 + sft - abs(sft) * 0.5 - 1e-4, x0 + sft + abs(sft) * 0.5 + 1e-4, xtol=1e-12); val.append((sft, xe - x0))
        except ValueError: pass
    return dict(dr=dr, s=s, area=area, areacap=areacap, pts=pts, val=val)

def analyse(args):
    hp, e, i0, elev, branch, latd = args
    m = make_att(hp, e, i0, elev, branch, np.radians(latd))
    if m is None: return None
    A, (rt, vt) = m; res = analyse_att(A)
    if res is None: return None
    el = J.rv2el(rt, vt)
    return dict(hp=hp, e=e, i=i0, elev=elev, branch=branch, lat=latd, true=dict(kep=el['a'] * (1 - el['e']) - J.RE), **res)

if __name__ == '__main__':
    args = [(h, e, i, 45.0, b, lat) for h in (400, 600, 900, 1200, 1500) for e in (0.001, 0.1) for i in (28.5, 51.6, 75.0, 98.0) for b in (0, 1) for lat in STATIONS]
    if len(sys.argv) > 1:                          # timing test on a few geometries
        import time; t = time.time(); o = [analyse(a) for a in args[:int(sys.argv[1])]]; print(time.time() - t, [len(x['pts']) if x else None for x in o]); sys.exit()
    with Pool(2) as p: out = p.map(analyse, args, chunksize=2)
    out = [o for o in out if o]; json.dump(out, open('population3.json', 'w'), default=float); print('done', len(out))
