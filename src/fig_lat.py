"""Fig. 2: boundary shift against epoch latitude for the capped boundary points of the population study."""
import json, numpy as np, bnd
from population3 import load
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': .3, 'font.family': 'serif', 'mathtext.fontset': 'dejavuserif'})
d = load(); S = json.load(open('population3_summary.json'))
ST = [(0.0, 'C0', 'equator'), (-17.83, 'C2', r'$17.83^\circ$S'), (-32.38, 'C1', r'$32.38^\circ$S'), (45.0, 'C4', r'$45^\circ$N'), (60.0, 'C3', r'$60^\circ$N')]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
for k, (key, tt) in enumerate([('t_j2', r'(a) $J_2$ dynamics, spherical surface'), ('t_both', r'(b) $J_2$ dynamics, ellipsoidal surface')]):
    for lat, c, lab in ST:
        P = [p for r in d if r['lat'] == lat for p in r['pts'] if p['ra'] <= bnd.CAP][::3]     # every third point, for legibility
        ax[k].scatter(np.abs([p['lat'] for p in P]), np.array([p[key] for p in P]) * 1e3, s=2, color=c, alpha=.35, label=lab, rasterized=True, linewidths=0)
    if k == 0:
        b = S['band_extent']; ax[k].axvspan(b['lowest_loosened'], b['highest_tightened'], color='0.85', zorder=0)
    ax[k].axvline(35.264, color='k', ls='--', lw=1); ax[k].axhline(0, color='k', lw=.6)
    ax[k].set_yscale('symlog', linthresh=20, linscale=1.4); ax[k].set_ylim(-1500, 400)
    ax[k].set_yticks([-1000, -100, -20, -10, 0, 10, 20, 100]); ax[k].set_yticklabels(['$-1000$', '$-100$', '$-20$', '$-10$', '$0$', '$10$', '$20$', '$100$'])
    ax[k].set_xlabel(r'epoch latitude $|\phi_0|$ (deg)'); ax[k].set_title(tt, fontsize=10, loc='left'); ax[k].set_xlim(0, 78)
ax[0].set_ylabel(r'boundary shift (m/s), $>0$ tightens')
lg = ax[0].legend(fontsize=8, markerscale=6, loc='upper right', title='station', title_fontsize=8)
for h in lg.legend_handles: h.set_alpha(1)
fig.tight_layout(); fig.savefig('../figures/latitude_rule.png', dpi=200); print('ok')
