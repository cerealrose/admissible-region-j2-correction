"""Fig. B1. Left: osculating a, e and r_p over 20 periods (a0 = 7000 km, e0 = 0.01, i = 45 deg) with
orbit averages and the drift of their linear fits. Right: orbit averages of a, e and the argument of
perigee over 1100 periods from long_prop.py."""
import numpy as np, json, j2ar as J
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
_trapz = getattr(np, "trapezoid", None) or np.trapz
plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': .3, 'font.family': 'serif', 'mathtext.fontset': 'dejavuserif'})
a0, e0, i0, NP = 7000.0, 0.01, 45.0, 20
r, v = J.coe2rv(a0, e0, np.radians(i0), 0, 0); T = 2 * np.pi * np.sqrt(a0**3 / J.MU)
t, Y = J.propagate(r, v, NP * T, NP * 400 + 1); el = J.elements_series(Y); tp = t / T
a = el['a']; e = el['e']; rp = a * (1 - e)
L = json.load(open('long_prop.json')); n = np.arange(L['res']['n_orbits']) + 0.5
fig, ax = plt.subplots(3, 2, figsize=(10, 7.6), sharex='col'); res = {}
for k, (y, lab, key, c) in enumerate([(a - a0, r'$a(t)-a_0$ (km)', 'a', 'C0'), (e, r'$e(t)$', 'e', 'C0'), (rp, r'$r_p(t)$ (km)', 'rp', 'C2')]):
    ax[k, 0].plot(tp, y, color=c, lw=.8, label='osculating')
    m = np.array([_trapz(y[j * 400:(j + 1) * 400 + 1], tp[j * 400:(j + 1) * 400 + 1]) for j in range(NP)]); tc = np.arange(NP) + .5
    ax[k, 0].plot(tc, m, 'o-', color='C3', ms=3, lw=1, label='orbit average')
    s = np.polyfit(tc, m, 1)[0]; pp = y[400:801].max() - y[400:801].min()
    res[key] = dict(slope_per_orbit=float(s), peak_to_peak=float(pp), ratio=float(abs(s) / pp))
    ax[k, 0].set_ylabel(lab); ax[k, 0].set_title('(%s)' % 'ace'[k], fontsize=10, loc='left')
ax[0, 0].legend(fontsize=8, loc='lower right', ncol=2); ax[2, 0].set_xlabel('time (orbital periods)'); ax[2, 0].set_xlim(0, NP)
LA = np.array(L['A']); ax[0, 1].plot(n, 1e3 * (LA - LA.mean()), color='C3', lw=1); ax[0, 1].set_ylabel(r'$\langle a\rangle-$mean (m)')
LE = np.array(L['E']); ax[1, 1].plot(n, 1e6 * (LE - LE.mean()), color='C3', lw=1); ax[1, 1].set_ylabel(r'$\langle e\rangle-$mean ($10^{-6}$)')
ax[2, 1].plot(n, np.degrees(L['W']), color='C3', lw=1); ax[2, 1].set_ylabel(r'$\langle\omega\rangle$ (deg)')
for k in range(3): ax[k, 1].set_title('(%s)' % 'bdf'[k], fontsize=10, loc='left')
ax[2, 1].set_xlabel('time (orbital periods)'); ax[2, 1].set_xlim(0, n[-1] + .5)
fig.tight_layout(); fig.savefig('../figures/j2_secular_analysis.png', dpi=200)
json.dump(res, open('fig_secular.json', 'w'), indent=1); print(json.dumps(res, indent=1))
