"""Sec. 6.2: truncation error of the tracklet fit without noise, quadratic against cubic.

For every object kept by noise_class.py, the noise-free 10 s tracklet of 11 observations and the 5 s
tracklet of 6 observations are fitted by a quadratic and by a cubic in time; the attributable at the
middle of the arc rebuilds the state at the true (rho, rho-dot), which is compared with the true state.
Output: fit_order_check.json
"""
import json
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp
import j2ar as J
import noise_class as N

f = lambda t, y: np.r_[y[3:], J.acc_j2(y[:3])]


def job(seed):
    r0, v0 = N.obj(seed)
    lat = np.arcsin(r0[2] / np.linalg.norm(r0)); s = N.ST[np.argmin(np.abs(N.ST - lat))]
    Rz = N.rotz(-np.arctan2(r0[1], r0[0])); r, v = Rz @ r0, Rz @ v0
    q, qd, up = N.station(s); los = r - q; rho = np.linalg.norm(los); rhod = los / rho @ (v - qd)
    sp = solve_ivp(f, (0, 5), np.r_[r, v], method='DOP853', rtol=1e-12, atol=1e-12, dense_output=True)
    sm = solve_ivp(f, (0, -5), np.r_[r, v], method='DOP853', rtol=1e-12, atol=1e-12, dense_output=True)
    out = {}
    for lab, n in (('10s', 11), ('5s', 6)):
        t = np.arange(n) - (n - 1) / 2.0
        R = np.array([sp.sol(tk)[:3] if tk >= 0 else sm.sol(tk)[:3] for tk in t])
        Q = np.array([N.rotz(N.WE * tk) @ q for tk in t])
        al, de = N.angles(R, Q)
        for deg in (2, 3):
            pa = np.polyfit(t, al, deg); pd = np.polyfit(t, de, deg)
            A = dict(q=q, qd=qd, al=pa[-1], de=pd[-1], ald=pa[-2], ded=pd[-2])
            rs, vs = J.state(rho, rhod, A)
            out[f'{lab}_deg{deg}'] = [float(np.linalg.norm(rs - r) * 1e3), float(np.linalg.norm(vs - v) * 1e3)]
    return out


if __name__ == '__main__':
    seeds = [o['seed'] for o in json.load(open('noise_class.json'))['objects']]
    with Pool(2) as pool:
        res = pool.map(job, seeds, chunksize=8)
    summ = {}
    for key in res[0]:
        e = np.array([r[key] for r in res])
        summ[key] = dict(pos_m_max=float(e[:, 0].max()), vel_ms_med=float(np.median(e[:, 1])),
                         vel_ms_p90=float(np.percentile(e[:, 1], 90)), vel_ms_max=float(e[:, 1].max()))
    json.dump(dict(n=len(res), summary=summ), open('fit_order_check.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))
