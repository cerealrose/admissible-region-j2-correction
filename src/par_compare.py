"""Sec. 6.5: the perigee constraint inside a probabilistic admissible region (PAR).

Particles: NP = 5000 per object; K = 100 retention draws; propagation and predictor costs are also
timed on NCOST = 10 random particles of each region.

Objects: the 619 observable near-threshold objects of noise_class.py, each observed once over a 10 s arc
of 11 observations with 1 arcsec noise (tracklet seed 20000 + object seed) and fitted by a cubic, which
gives the attributable A and its covariance (least-squares, uncorrelated between angles and rates).

PAR: a Monte Carlo representation in the style of Hussein et al. (2018) and DeMars and Jah (2013),
with the attributable uncertainty of Worthy and Holzinger (2015). Each particle draws an attributable from
N(A, Sigma) and a (rho, rho-dot) uniformly over the energy-bounded region of the observed attributable,
widened to cover the attributable spread and the J2 energy shift. Every variant applies the apogee cap
r_a <= 10 R (Sec. 6.1). Three samplers are compared on the same particles:
  two-body : E_2body < 0 and r_p - R >= h (sphere), the standard constraint;
  J2       : E_J2 < 0 and h_hat >= h, Eq. (26) (predictor, ellipsoid), and its inclusive form h_hat + 0.25 km;
  filter   : the two-body region with every particle propagated, i.e. E_J2 < 0 and integrated h_star >= h.
The filter is the reference: for each particle it is the truth, since the particle is a hypothetical object.
The predictor and the integration are run for particles whose two-body perigee altitude lies within
WIN = 80 km of h; a sample outside the window checks that all variants agree there.

True-object retention: K draws of the attributable from N(A, Sigma), each placed at the object's true
(rho, rho-dot), classified by the three variants; for admissible objects the share kept, for
inadmissible ones the share wrongly kept.
Output: par_compare.json
"""
import json
import time
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp
import j2ar as J
import noise_class as NC
from population3 import station, WE

H = 100.0
EPS = 0.25
NP = 5000
K = 100
NCOST = 10
WIN = 80.0
CAP = 10 * J.RE
SIG = np.radians(1.0 / 3600)
NOBS = 11
TRUTH = json.load(open('classify.json'))


def basis(al, de):
    ca, sa, cd, sd = np.cos(al), np.sin(al), np.cos(de), np.sin(de)
    u = np.stack([cd * ca, cd * sa, sd], -1)
    ua = np.stack([-cd * sa, cd * ca, np.zeros_like(al)], -1)
    ud = np.stack([-sd * ca, -sd * sa, cd], -1)
    return u, ua, ud


def states(rho, rhod, al, de, ald, ded, q, qd):
    u, ua, ud = basis(al, de)
    r = q + rho[:, None] * u
    v = qd + rhod[:, None] * u + rho[:, None] * (ald[:, None] * ua + ded[:, None] * ud)
    return r, v


def twobody(r, v):
    rn = np.linalg.norm(r, axis=1); v2 = np.einsum('ij,ij->i', v, v)
    E2 = v2 / 2 - J.MU / rn
    sphi = r[:, 2] / rn
    EJ = E2 + J.MU * J.J2 * J.RE**2 / (2 * rn**3) * (3 * sphi**2 - 1)
    h = np.cross(r, v); evec = np.cross(v, h) / J.MU - r / rn[:, None]
    e = np.linalg.norm(evec, axis=1); p = np.einsum('ij,ij->i', h, h) / J.MU
    rp = p / (1 + e)
    with np.errstate(divide='ignore', invalid='ignore'):
        ra = np.where(e < 1, p / (1 - e), np.inf)
    return E2, EJ, rp - J.RE, ra


def observe(seed):
    r0, v0 = NC.obj(seed)
    lat = np.arcsin(r0[2] / np.linalg.norm(r0)); s = NC.ST[np.argmin(np.abs(NC.ST - lat))]
    Rz = NC.rotz(-np.arctan2(r0[1], r0[0])); r, v = Rz @ r0, Rz @ v0
    q, qd, up = station(s)
    los = r - q; rho = np.linalg.norm(los); rhod = los / rho @ (v - qd)
    f = lambda t, y: np.r_[y[3:], J.acc_j2(y[:3])]
    sp = solve_ivp(f, (0, 5), np.r_[r, v], method='DOP853', rtol=1e-12, atol=1e-12, dense_output=True)
    sm = solve_ivp(f, (0, -5), np.r_[r, v], method='DOP853', rtol=1e-12, atol=1e-12, dense_output=True)
    t = np.arange(NOBS) - (NOBS - 1) / 2.0
    R = np.array([sp.sol(tk)[:3] if tk >= 0 else sm.sol(tk)[:3] for tk in t])
    Q = np.array([NC.rotz(WE * tk) @ q for tk in t])
    al0, de0 = NC.angles(R, Q)
    rng = np.random.default_rng(20_000 + seed)
    al = al0 + rng.normal(0, SIG, NOBS) / np.cos(de0); de = de0 + rng.normal(0, SIG, NOBS)
    pa = np.polyfit(t, al, 3); pd = np.polyfit(t, de, 3)
    A = np.array([pa[3], pd[3], pa[2], pd[2]])
    X = np.vander(t, 4, increasing=True); C = np.linalg.inv(X.T @ X)
    sd = np.array([SIG / np.cos(A[1]) * np.sqrt(C[0, 0]), SIG * np.sqrt(C[0, 0]),
                   SIG / np.cos(A[1]) * np.sqrt(C[1, 1]), SIG * np.sqrt(C[1, 1])])
    return q, qd, rho, rhod, A, sd


def region(A, q, qd, sd):
    """rho-dot interval of the two-body energy region of A along rho, widened."""
    u, ua, ud = (x[0] for x in basis(np.array([A[0]]), np.array([A[1]])))
    def interval(rho):
        w = qd + rho * (A[2] * ua + A[3] * ud); wu = w @ u
        D = wu**2 - w @ w + 2 * J.MU / np.linalg.norm(q + rho * u)
        return (-wu - np.sqrt(D), -wu + np.sqrt(D)) if D > 0 else None
    rmax = 1.0
    while interval(rmax * 2) is not None and rmax < 2e6:
        rmax *= 2
    lo, hi = rmax, 2 * rmax
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if interval(mid) is not None else (lo, mid)
    rho_g = np.linspace(0, 1.05 * lo, 4001)
    marg = 4 * np.hypot(sd[2] * np.cos(A[1]), sd[3]) * rho_g + 0.01
    L = np.full_like(rho_g, np.nan); U = np.full_like(rho_g, np.nan)
    for k, rr in enumerate(rho_g):
        iv = interval(min(rr, lo))
        if iv is not None:
            L[k], U[k] = iv
    L = L - marg; U = U + marg
    ok = np.isfinite(L)
    return rho_g[ok], L[ok], U[ok]


def sample(rng, rho_g, L, U, n):
    w = U - L; cdf = np.cumsum(w); cdf /= cdf[-1]
    k = np.searchsorted(cdf, rng.random(n))
    rho = rho_g[k] + (rng.random(n) - 0.5) * (rho_g[1] - rho_g[0])
    rho = np.clip(rho, rho_g[0], rho_g[-1])
    lo = np.interp(rho, rho_g, L); hi = np.interp(rho, rho_g, U)
    return rho, lo + rng.random(n) * (hi - lo), hi - lo


def job(seed):
    q, qd, rho_t, rhod_t, A, sd = observe(seed)
    rng = np.random.default_rng(30_000 + seed)
    rho_g, L, U = region(A, q, qd, sd)
    rho, rhod, width = sample(rng, rho_g, L, U, NP)
    Ak = A + rng.normal(size=(NP, 4)) * sd
    t0 = time.perf_counter()
    r, v = states(rho, rhod, *Ak.T, q, qd)
    E2, EJ, hp, ra = twobody(r, v)
    t_2b = time.perf_counter() - t0
    cap = ra <= CAP
    tb = (E2 < 0) & cap & (hp >= H)
    j2 = tb.copy(); j2i = tb.copy(); tr = tb.copy()
    base_j = (EJ < 0) & cap
    win = base_j & (np.abs(hp - H) <= WIN)
    hhat = np.full(NP, np.nan); hstar = np.full(NP, np.nan)
    t_pred = t_prop = 0.0
    for k in np.where(win)[0]:
        t0 = time.perf_counter(); hhat[k] = J.predicted_min_alt(r[k], v[k]); t_pred += time.perf_counter() - t0
        t0 = time.perf_counter(); hstar[k] = J.true_min_alt(r[k], v[k])['alt']; t_prop += time.perf_counter() - t0
    out_win = base_j & ~win
    j2[out_win] = hp[out_win] >= H; j2i[out_win] = j2[out_win]; tr[out_win] = j2[out_win]
    j2[win] = hhat[win] >= H; j2i[win] = hhat[win] + EPS >= H; tr[win] = hstar[win] >= H
    j2[~base_j] = False; j2i[~base_j] = False; tr[~base_j] = False
    # outside-window check: a few particles just beyond the window on each side
    chk = []
    for side in (+1, -1):
        idx = np.where(out_win & (side * (hp - H) > WIN) & (side * (hp - H) < WIN + 100))[0][:2]
        for k in idx:
            a_, b_ = J.predicted_min_alt(r[k], v[k]), J.true_min_alt(r[k], v[k])['alt']
            chk.append(int(((a_ >= H) == (hp[k] >= H)) and ((b_ >= H) == (hp[k] >= H))))
    # cost of the predictor and of propagation on random particles of the region (brute-force filter cost)
    pool = np.where((E2 < 0) & cap)[0]
    cs = rng.choice(pool, size=min(NCOST, len(pool)), replace=False)
    tc_pred = tc_prop = 0.0
    for k in cs:
        t0 = time.perf_counter(); J.predicted_min_alt(r[k], v[k]); tc_pred += time.perf_counter() - t0
        t0 = time.perf_counter(); J.true_min_alt(r[k], v[k]); tc_prop += time.perf_counter() - t0
    # true-object retention
    Aj = A + rng.normal(size=(K, 4)) * sd
    rT, vT = states(np.full(K, rho_t), np.full(K, rhod_t), *Aj.T, q, qd)
    E2T, EJT, hpT, raT = twobody(rT, vT)
    capT = raT <= CAP
    ret_tb = float(np.mean((E2T < 0) & capT & (hpT >= H)))
    hh = np.array([J.predicted_min_alt(rT[k], vT[k]) for k in range(K)])
    hs = np.array([J.true_min_alt(rT[k], vT[k])['alt'] for k in range(K)])
    ret_j2 = float(np.mean((EJT < 0) & capT & (hh >= H)))
    ret_j2i = float(np.mean((EJT < 0) & capT & (hh + EPS >= H)))
    ret_tr = float(np.mean((EJT < 0) & capT & (hs >= H)))
    # sampling-box check: excursion of kept particles beyond the observed energy interval, in units of the margin
    m = np.interp(rho, rho_g, 4 * np.hypot(sd[2] * np.cos(A[1]), sd[3]) * rho_g + 0.01)
    exc = np.maximum(np.interp(rho, rho_g, L) + m - rhod, rhod - np.interp(rho, rho_g, U) + m) / m
    edge = float(np.max(exc[tr | j2i | tb])) if (tr | j2i | tb).any() else 0.0
    return dict(seed=seed, admissible=bool(TRUTH[seed]['true_ell'] >= H),
                n=NP, n_tb=int(tb.sum()), n_j2=int(j2.sum()), n_j2i=int(j2i.sum()), n_tr=int(tr.sum()),
                n_win=int(win.sum()),
                tb_fr=int(np.sum(tr & ~tb)), tb_fa=int(np.sum(~tr & tb)),
                j2_fr=int(np.sum(tr & ~j2)), j2_fa=int(np.sum(~tr & j2)),
                j2i_fr=int(np.sum(tr & ~j2i)), j2i_fa=int(np.sum(~tr & j2i)),
                hhat_err_max=float(np.nanmax(np.abs(hhat - hstar))) if win.any() else 0.0,
                t_2b=t_2b, t_pred=t_pred, t_prop=t_prop, n_E2cap=int(np.sum((E2 < 0) & cap)),
                chk=chk, edge=edge, n_cost=len(cs), tc_pred=tc_pred, tc_prop=tc_prop,
                ret_tb=ret_tb, ret_j2=ret_j2, ret_j2i=ret_j2i, ret_tr=ret_tr)


if __name__ == '__main__':
    import sys
    seeds = [o['seed'] for o in json.load(open('noise_class.json'))['objects']]
    if len(sys.argv) > 1:
        seeds = seeds[:int(sys.argv[1])]
    with Pool(2) as pool:
        res = pool.map(job, seeds, chunksize=2)
    S = lambda k: sum(x[k] for x in res)
    adm = [x for x in res if x['admissible']]; ina = [x for x in res if not x['admissible']]
    summ = dict(objects=len(res), admissible=len(adm), particles=S('n'), window=S('n_win'),
                kept=dict(two_body=S('n_tb'), j2=S('n_j2'), j2_incl=S('n_j2i'), filter=S('n_tr')),
                wrongly_dropped=dict(two_body=S('tb_fr'), j2=S('j2_fr'), j2_incl=S('j2i_fr')),
                wrongly_kept=dict(two_body=S('tb_fa'), j2=S('j2_fa'), j2_incl=S('j2i_fa')),
                hhat_err_max=max(x['hhat_err_max'] for x in res),
                outside_window_check=dict(n=sum(len(x['chk']) for x in res), agree=sum(sum(x['chk']) for x in res)),
                largest_excursion_beyond_energy_interval_in_margins=max(x['edge'] for x in res),
                time_s=dict(two_body=S('t_2b'), predictor=S('t_pred'), propagation=S('t_prop')),
                per_call_ms=dict(predictor=1e3 * S('t_pred') / max(S('n_win'), 1),
                                 propagation=1e3 * S('t_prop') / max(S('n_win'), 1)),
                n_E2cap=S('n_E2cap'),
                random_particle_ms=dict(predictor=1e3 * S('tc_pred') / S('n_cost'), propagation=1e3 * S('tc_prop') / S('n_cost')),
                retention=dict(admissible=dict(two_body=float(np.mean([x['ret_tb'] for x in adm])),
                                               j2=float(np.mean([x['ret_j2'] for x in adm])),
                                               j2_incl=float(np.mean([x['ret_j2i'] for x in adm])),
                                               filter=float(np.mean([x['ret_tr'] for x in adm]))),
                               inadmissible=dict(two_body=float(np.mean([x['ret_tb'] for x in ina])),
                                                 j2=float(np.mean([x['ret_j2'] for x in ina])),
                                                 j2_incl=float(np.mean([x['ret_j2i'] for x in ina])),
                                                 filter=float(np.mean([x['ret_tr'] for x in ina]))),
                               admissible_lost_entirely=dict(
                                   two_body=int(sum(x['ret_tb'] == 0 for x in adm)),
                                   j2=int(sum(x['ret_j2'] == 0 for x in adm)),
                                   filter=int(sum(x['ret_tr'] == 0 for x in adm))))
                )
    json.dump(dict(summary=summ, objects=res), open('par_compare.json' if len(sys.argv) == 1 else 'par_compare_test.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))
