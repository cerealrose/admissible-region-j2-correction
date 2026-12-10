"""Core library for 'Perturbation-Aware Admissible Regions' (revised).

Conventions
-----------
Potential energy per unit mass:  Phi = -mu/r + dPhi,
    dPhi = mu J2 R^2 / (2 r^3) * (3 sin^2(phi) - 1),   sin(phi) = sin i sin u.
Disturbing function (Lagrange/Kaula convention): R = -dPhi.
Short-period corrections are normalised to zero average over u.
"""
import numpy as np
from scipy.integrate import solve_ivp

MU = 398600.4418          # km^3/s^2
RE = 6378.137             # km
J2 = 1.08262668e-3
JN = {2: 1.08262668e-3, 3: -2.53265648e-6, 4: -1.61962159e-6,
      5: -2.27296082e-7, 6: 5.40681239e-7}


# ---------------------------------------------------------------- dynamics
def acc_j2(r):
    rn = np.linalg.norm(r); z = r[2]
    k = 1.5 * J2 * MU * RE**2 / rn**5
    return (-MU * r / rn**3 + k * r * (5 * z * z / rn**2 - 1)
            - k * np.array([0.0, 0.0, 2 * z]))


def _build_zonal():
    import sympy as sp
    x, y, z = sp.symbols('x y z', real=True)
    r = sp.sqrt(x**2 + y**2 + z**2); s = z / r
    U = MU / r
    for n, Jn in JN.items():
        U -= MU / r * Jn * (RE / r)**n * sp.legendre(n, s)
    g = [sp.diff(U, v) for v in (x, y, z)]          # acceleration = grad(U)
    return sp.lambdify((x, y, z), g, 'numpy')


_ZON = None


def acc_zonal(r):
    global _ZON
    if _ZON is None:
        _ZON = _build_zonal()
    return np.array(_ZON(*r), dtype=float)


def propagate(r0, v0, tf, n_out, field='j2'):
    acc = acc_j2 if field == 'j2' else acc_zonal
    f = lambda t, y: np.r_[y[3:], acc(y[:3])]
    t = np.linspace(0, tf, n_out)
    s = solve_ivp(f, (0, tf), np.r_[r0, v0], t_eval=t, method='DOP853',
                  rtol=1e-12, atol=1e-12)
    return s.t, s.y


# ---------------------------------------------------------------- elements
def coe2rv(a, e, i, w, nu, Om=0.0):
    p = a * (1 - e * e); r = p / (1 + e * np.cos(nu))
    rp = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])
    vp = np.sqrt(MU / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])
    cO, sO, ci, si, cw, sw = np.cos(Om), np.sin(Om), np.cos(i), np.sin(i), np.cos(w), np.sin(w)
    Q = np.array([[cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
                  [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
                  [sw * si, cw * si, ci]])
    return Q @ rp, Q @ vp


def rv2el(r, v):
    """Osculating a, e, i, Omega, omega, u and in-plane eccentricity vector
    components (k along node line, h along in-plane normal to node)."""
    rn = np.linalg.norm(r)
    a = 1 / (2 / rn - v @ v / MU)
    h = np.cross(r, v); hn = np.linalg.norm(h)
    ev = np.cross(v, h) / MU - r / rn
    e = np.linalg.norm(ev)
    inc = np.arccos(np.clip(h[2] / hn, -1, 1))
    nvec = np.cross([0, 0, 1.0], h); nn = np.linalg.norm(nvec)
    if nn < 1e-12:
        nhat = np.array([1.0, 0, 0])
    else:
        nhat = nvec / nn
    mhat = np.cross(h / hn, nhat)
    Om = np.arctan2(nhat[1], nhat[0])
    u = np.arctan2(r @ mhat, r @ nhat)
    ek, eh = ev @ nhat, ev @ mhat
    w = np.arctan2(eh, ek)
    return dict(a=a, e=e, i=inc, Om=Om, w=w, u=u, ek=ek, eh=eh)


def elements_series(Y):
    out = [rv2el(Y[:3, k], Y[3:, k]) for k in range(Y.shape[1])]
    return {key: np.array([o[key] for o in out]) for key in out[0]}


# ---------------------------------------------------------------- analytics
def g_scale(a):
    return J2 * RE**2 / a


def delta_a(u, a, i):
    """Eq. (15), corrected sign."""
    return 1.5 * g_scale(a) * np.sin(i)**2 * np.cos(2 * u)


def delta_e(u, a, i, w):
    """Eq. (26): scalar short-period e, O(e^0), zero-mean in u."""
    s = np.sin(i)**2
    return g_scale(a) / (2 * a) * (3 * np.cos(w - u) - 2 * s * np.cos(w) * np.cos(u)
                                    - 7 * s * np.sin(u)**2 * np.cos(w - u))


def delta_rp(u, a, e, i, w):
    """Eq. (29): exact linearisation of r_p=a(1-e): delta a (1-e) - a delta e."""
    return delta_a(u, a, i) * (1 - e) - a * delta_e(u, a, i, w)


def coeffs(a, i, w):
    """Harmonic coefficients of Eq. (29): A2 cos2u + A1c cos u + A1s sin u + A3c cos3u + A3s sin3u."""
    g = g_scale(a); s = np.sin(i)**2
    return dict(A2=1.5 * g * s,  # multiply by (1-e) in delta_rp
                A1c=-3 / 8 * g * (4 - 5 * s) * np.cos(w),
                A1s=-3 / 8 * g * (4 - 7 * s) * np.sin(w),
                A3c=-7 / 8 * g * s * np.cos(w),
                A3s=-7 / 8 * g * s * np.sin(w))


def delta_evec(u, a, i):
    """Non-singular short-period eccentricity vector (k, h) components,
    O(e^0), zero-mean in u (k along node, h in-plane normal)."""
    g = g_scale(a) / a; s = np.sin(i)**2
    dk = g * ((1.5 - 15 / 8 * s) * np.cos(u) + 7 / 8 * s * np.cos(3 * u))
    dh = g * ((1.5 - 21 / 8 * s) * np.sin(u) + 7 / 8 * s * np.sin(3 * u))
    return dk, dh


def rp_vector_form(u, abar, ekbar, ehbar, i):
    """Non-singular osculating r_p: (abar + da)(1 - |ebar_vec + de_vec|)."""
    dk, dh = delta_evec(u, abar, i)
    return (abar + delta_a(u, abar, i)) * (1 - np.hypot(ekbar + dk, ehbar + dh))


_UGRID = np.linspace(0, 2 * np.pi, 7201)


def min_drp(a, e, i, w):
    return delta_rp(_UGRID, a, e, i, w).min()


def drp_extremes(a, e, i, w):
    v = delta_rp(_UGRID, a, e, i, w)
    return v.min(), v.max()


# ---------------------------------------------------------------- attributable
ATT = dict(q=np.array([RE, 0.0, 0.0]), qd=np.array([0.0, 0.4651, 0.0]),
           al=0.30, de=0.50, ald=8e-4, ded=4e-4)


def attributable_geometry(att=ATT):
    al, de = att['al'], att['de']
    u = np.array([np.cos(de) * np.cos(al), np.cos(de) * np.sin(al), np.sin(de)])
    ua = np.array([-np.cos(de) * np.sin(al), np.cos(de) * np.cos(al), 0.0])
    ud = np.array([-np.sin(de) * np.cos(al), -np.sin(de) * np.sin(al), np.cos(de)])
    w = att['ald'] * ua + att['ded'] * ud
    return u, w


def state(rho, rhod, att=ATT):
    u, w = attributable_geometry(att)
    r = att['q'] + rho * u
    v = att['qd'] + rhod * u + rho * w
    return r, v


def B_C(rho, att=ATT):
    u, w = attributable_geometry(att)
    q, qd = att['q'], att['qd']
    r = np.linalg.norm(q + rho * u)
    B = qd @ u
    C = 0.5 * rho**2 * (w @ w) + rho * (qd @ w) + 0.5 * qd @ qd - MU / r
    return B, C


def dE(rho, att=ATT):
    u, _ = attributable_geometry(att)
    r = att['q'] + rho * u; rn = np.linalg.norm(r)
    return MU * J2 * RE**2 / (2 * rn**3) * (3 * (r[2] / rn)**2 - 1)


def radius_curve(u, abar, ekbar, ehbar, i):
    """Geocentric radius along the orbit from first-order osculating elements:
    r(u) = a(u)(1-|E(u)|^2)/(1 + E(u).rhat(u)), exact identity for osculating elements."""
    dk, dh = delta_evec(u, abar, i)
    Ek, Eh = ekbar + dk, ehbar + dh
    au = abar + delta_a(u, abar, i)
    return au * (1 - Ek**2 - Eh**2) / (1 + Ek * np.cos(u) + Eh * np.sin(u))


def mean_from_epoch(el0, i=None):
    """Map an osculating epoch state (dict from rv2el) to mean abar, ebar vector."""
    i = el0['i'] if i is None else i
    u0, a0 = el0['u'], el0['a']
    dk0, dh0 = delta_evec(u0, a0, i)
    return a0 - delta_a(u0, a0, i), el0['ek'] - dk0, el0['eh'] - dh0


def predicted_min_radius(el0):
    abar, ek, eh = mean_from_epoch(el0)
    return radius_curve(_UGRID, abar, ek, eh, el0['i']).min()


def predicted_min_rp(el0):
    abar, ek, eh = mean_from_epoch(el0)
    return rp_vector_form(_UGRID, abar, ek, eh, el0['i']).min()


# ================================================================ arbitrary-e first-order theory
def kepler_ref(r0, v0, nu_rel):
    """Reference Kepler orbit through the epoch state, sampled at true-anomaly offsets nu_rel."""
    h = np.cross(r0, v0); hn = np.linalg.norm(h); hh = h / hn
    ev = np.cross(v0, h) / MU - r0 / np.linalg.norm(r0); e = np.linalg.norm(ev)
    p = hn**2 / MU
    if e > 1e-12:
        P = ev / e
    else:
        P = r0 / np.linalg.norm(r0)
    Q = np.cross(hh, P)
    nu0 = np.arctan2(r0 @ Q, r0 @ P)
    nu = nu0 + nu_rel
    c, s = np.cos(nu), np.sin(nu)
    rr = p / (1 + e * c)
    R = rr[:, None] * (c[:, None] * P + s[:, None] * Q)
    V = np.sqrt(MU / p) * (-s[:, None] * P + (e + c)[:, None] * Q)
    return R, V, rr, hn, e, p


def acc_j2_vec(R):
    rn = np.linalg.norm(R, axis=1); z = R[:, 2]
    k = 1.5 * J2 * MU * RE**2 / rn**5
    f = k[:, None] * R * (5 * z * z / rn**2 - 1)[:, None]
    f[:, 2] -= 2 * k * z
    return f


def _cumint(g, phi_eval, N):
    """Exact antiderivative from 0 of a trig polynomial sampled at N equispaced points,
    evaluated at phi_eval. g: (N, m)."""
    C = np.fft.rfft(g, axis=0) / N
    k = np.arange(C.shape[0])
    out = np.real(C[0])[None, :] * phi_eval[:, None]
    ph = phi_eval[:, None]
    for kk in range(1, C.shape[0]):
        w = 2.0 if (kk < N / 2) else 1.0
        ck = C[kk]
        # contribution of w*Re(ck e^{ik phi}) integrated: w*Re(ck (e^{ik phi}-1)/(ik))
        out += w * np.real(ck[None, :] * (np.exp(1j * kk * ph) - 1) / (1j * kk))
    return out


def first_order_orbit(r0, v0, N=64, M=4096, span=1.1):
    """First-order (in J2), all-eccentricity osculating h- and e-vectors over one revolution
    from the epoch, parametrised by true-anomaly offset phi in [0, 2pi]. Returns phi, r(phi)."""
    phiN = 2 * np.pi * np.arange(N) / N
    R, V, rr, hn, e, p = kepler_ref(r0, v0, phiN)
    f = acc_j2_vec(R)
    dtdnu = (rr**2 / hn)[:, None]
    hdot = np.cross(R, f)
    rv = np.sum(R * V, 1)[:, None]
    edot = (2 * np.sum(V * f, 1)[:, None] * R - np.sum(R * f, 1)[:, None] * V - rv * f) / MU
    g = np.hstack([hdot * dtdnu, edot * dtdnu])
    phi = np.linspace(0, 2 * np.pi * span, int(M * span))
    G = _cumint(g, phi, N)
    h0 = np.cross(r0, v0); e0 = np.cross(v0, h0) / MU - r0 / np.linalg.norm(r0)
    H = h0[None, :] + G[:, :3]; E = e0[None, :] + G[:, 3:]
    Rd, _, rrd, _, _, _ = kepler_ref(r0, v0, phi)
    rhat = Rd / rrd[:, None]
    hn2 = np.sum(H * H, 1)
    rad = (hn2 / MU) / (1 + np.sum(E * rhat, 1))
    return dict(phi=phi, r=rad, H=H, E=E, rkep=rrd, spec=np.abs(np.fft.rfft(g, axis=0)))


def predicted_min_radius_general(r0, v0, N=64, M=4096, span=1.1):
    o = first_order_orbit(r0, v0, N, M, span)
    k = np.argmin(o['r']); r = o['r']
    if 0 < k < len(r) - 1:   # parabolic refinement
        y0, y1, y2 = r[k - 1], r[k], r[k + 1]
        den = y0 - 2 * y1 + y2
        if den > 0:
            return y1 - (y0 - y2)**2 / (8 * den)
    return r[k]


def true_min_radius(r0, v0, field='j2', span=1.1):
    """Event-located minimum of |r(t)| over one osculating period from the epoch, plus
    the minimum osculating r_p sampled over the same span."""
    a0 = 1 / (2 / np.linalg.norm(r0) - v0 @ v0 / MU); T = span * 2 * np.pi * np.sqrt(a0**3 / MU)
    acc = acc_j2 if field == 'j2' else acc_zonal
    fun = lambda t, y: np.r_[y[3:], acc(y[:3])]
    ev = lambda t, y: y[:3] @ y[3:]
    ev.direction = 1
    s = solve_ivp(fun, (0, T), np.r_[r0, v0], method='DOP853', rtol=1e-12, atol=1e-12,
                  events=ev, dense_output=True)
    cands = [np.linalg.norm(r0), np.linalg.norm(s.y[:3, -1])]
    for ye in s.y_events[0]:
        cands.append(np.linalg.norm(ye[:3]))
    tt = np.linspace(0, T, 3001); Y = s.sol(tt)
    rp = []
    for k in range(Y.shape[1]):
        el = rv2el(Y[:3, k], Y[3:, k]); rp.append(el['a'] * (1 - el['e']))
    return min(cands), min(rp)


def predicted_min_radius_fast(r0, v0, N=12, M=128, span=1.1):
    """Same predictor; coarse grid then bounded scalar minimisation of the exact series."""
    from scipy.optimize import minimize_scalar
    phiN = 2 * np.pi * np.arange(N) / N
    R, V, rr, hn, e, p = kepler_ref(r0, v0, phiN)
    f = acc_j2_vec(R); dtdnu = (rr**2 / hn)[:, None]
    hdot = np.cross(R, f); rv = np.sum(R * V, 1)[:, None]
    edot = (2 * np.sum(V * f, 1)[:, None] * R - np.sum(R * f, 1)[:, None] * V - rv * f) / MU
    g = np.hstack([hdot * dtdnu, edot * dtdnu])
    h0 = np.cross(r0, v0); e0 = np.cross(v0, h0) / MU - r0 / np.linalg.norm(r0)
    def rad(phi):
        phi = np.atleast_1d(phi)
        G = _cumint(g, phi, N); H = h0 + G[:, :3]; E = e0 + G[:, 3:]
        Rd, _, rrd, _, _, _ = kepler_ref(r0, v0, phi)
        return (np.sum(H * H, 1) / MU) / (1 + np.sum(E * Rd / rrd[:, None], 1))
    ph = np.linspace(0, 2 * np.pi * span, int(M * span) + 1); rr_ = rad(ph); k = np.argmin(rr_)
    lo = ph[max(k - 1, 0)]; hi = ph[min(k + 1, len(ph) - 1)]
    res = minimize_scalar(lambda x: rad(x)[0], bounds=(lo, hi), method='bounded', options=dict(xatol=1e-9))
    return min(res.fun, rr_.min())


# ================================================================ altitude above the ellipsoid
FLAT = 1 / 298.257223563
RPOL = RE * (1 - FLAT)


def surface_radius(sinphi):
    """Geocentric radius of the reference ellipsoid at geocentric latitude phi."""
    c2 = 1 - sinphi**2
    return RE * RPOL / np.sqrt(RPOL**2 * c2 + RE**2 * sinphi**2)


def predicted_track(r0, v0, N=32, M=2048, span=1.1, dyn=True):
    """Radius and unit direction along the first-order (dyn) or two-body (not dyn) orbit."""
    phiN = 2 * np.pi * np.arange(N) / N
    R, V, rr, hn, e, p = kepler_ref(r0, v0, phiN)
    h0 = np.cross(r0, v0); e0 = np.cross(v0, h0) / MU - r0 / np.linalg.norm(r0)
    phi = np.linspace(0, 2 * np.pi * span, int(M * span))
    Rd, _, rrd, _, _, _ = kepler_ref(r0, v0, phi); rhat = Rd / rrd[:, None]
    if dyn:
        f = acc_j2_vec(R); dtdnu = (rr**2 / hn)[:, None]
        hdot = np.cross(R, f); rv = np.sum(R * V, 1)[:, None]
        edot = (2 * np.sum(V * f, 1)[:, None] * R - np.sum(R * f, 1)[:, None] * V - rv * f) / MU
        G = _cumint(np.hstack([hdot * dtdnu, edot * dtdnu]), phi, N)
        H = h0 + G[:, :3]; E = e0 + G[:, 3:]
        rad = (np.sum(H * H, 1) / MU) / (1 + np.sum(E * rhat, 1))
    else:
        rad = rrd
    return phi, rad, rhat


def _parab_min(y):
    k = np.argmin(y)
    if 0 < k < len(y) - 1:
        y0, y1, y2 = y[k - 1], y[k], y[k + 1]; den = y0 - 2 * y1 + y2
        if den > 0:
            return y1 - (y0 - y2)**2 / (8 * den)
    return y[k]


def predicted_min_alt(r0, v0, surface='ellipsoid', dyn=True, **kw):
    """Minimum altitude over the horizon: above the ellipsoid, or above the sphere of radius RE."""
    phi, rad, rhat = predicted_track(r0, v0, dyn=dyn, **kw)
    Rs = surface_radius(rhat[:, 2]) if surface == 'ellipsoid' else RE
    return _parab_min(rad - Rs)


def true_min_alt(r0, v0, span=1.1, field='j2', n=40001):
    """Integrated minimum radius and minimum altitude above the ellipsoid over span periods."""
    from scipy.optimize import minimize_scalar
    a0 = 1 / (2 / np.linalg.norm(r0) - v0 @ v0 / MU); T = span * 2 * np.pi * np.sqrt(a0**3 / MU)
    acc = acc_j2 if field == 'j2' else acc_zonal
    s = solve_ivp(lambda t, y: np.r_[y[3:], acc(y[:3])], (0, T), np.r_[r0, v0], method='DOP853',
                  rtol=1e-12, atol=1e-12, dense_output=True)
    tt = np.linspace(0, T, n); Y = s.sol(tt)[:3]; rn = np.linalg.norm(Y, axis=0)
    alt = rn - surface_radius(Y[2] / rn)
    out = {}
    for key, arr, fun in [('r', rn, lambda t: np.linalg.norm(s.sol(t)[:3])),
                          ('alt', alt, lambda t: (lambda y: np.linalg.norm(y) - surface_radius(y[2] / np.linalg.norm(y)))(s.sol(t)[:3]))]:
        k = np.argmin(arr); lo = tt[max(k - 1, 0)]; hi = tt[min(k + 1, n - 1)]
        out[key] = min(arr[k], minimize_scalar(fun, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-6)).fun)
    return out
