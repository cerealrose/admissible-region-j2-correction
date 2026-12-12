[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22035936.svg)](https://doi.org/10.5281/zenodo.22035936)

# Perturbation-Aware Admissible Regions: code and data

Python code, stored outputs and figures for the paper

> **Perturbation-Aware Admissible Regions: First-Order J2 Corrections to Too-Short-Arc Boundary Construction**
> P. A. Nesvinga
> *The Journal of the Astronautical Sciences* (revised manuscript, under review)

The paper adds the Earth's oblateness (J2) to the energy and perigee constraints of the admissible region for
too-short-arc initial orbit determination. The energy correction is exact for zonal potentials. The perigee
constraint bounds the minimum altitude above the oblate Earth over the next revolution, computed by a predictor
that is exact in eccentricity at first order in J2. The scripts here produce every table, figure and number in the
revised manuscript and its Online Resource 1.

## Versions

Version 2.3.2 adds the classification test against a J2–J6 truth (`classify_zonal.py`), the vector-form amplitudes of Table S1 (`tables3d.py`) and the energy shift over the region's range of rho (`review4_checks.py`). Version 2.3.1 adds `review4_checks.py`, which reproduces the energy shift over the admissible range (Sec. 3.2), the Fig. B2(b) residuals of both closed forms (Sec. B.7) and, for the e = 0.001 case of Table 2, the predictor's pointwise error over the window and how far its minimum moves with lambda (Sec. 5.3). Version 2.3.0 adds the hold-out and h = 200 km classification runs of Sec. 6.2 (`classify_holdout.py`), the integration check that led to withdrawing the phase-free padding of Online Resource 1, Sect. S4 (`s4_check.py`), and three- and four-decimal amplitudes for Tables B2, B3, S1 and S2 (`tables3d.py`). Version 2.2.0 adds the J2–J6 check of near-circular orbits quoted in Sec. 4.2 (`j3_nearcirc.py`). Version 2.1.0 adds the probabilistic admissible-region comparison of Sec. 6.5 (`par_compare.py`). Version 2.0.0 accompanies the revised manuscript and replaces the code of version 1.0.0, which accompanied the
submitted manuscript. Version 1.0.0 remains archived on Zenodo. Its results that depend on the signed minimum of the
short-period perigee oscillation (the 10–12 km margin, the margin against omega, v1 Table 7 and the worked example)
used the wrong sign of the J2 disturbing function and are withdrawn; see the response to reviewers.

## Repository structure

```
.
├── src/            # scripts, the shared libraries j2ar.py and bnd.py and the stored JSON output of every script
├── figures/        # figures of the manuscript and Online Resource 1, written by the figure scripts
├── CITATION.cff
├── LICENSE         # MIT
└── requirements.txt
```

## Requirements and running

Python 3 with the packages in `requirements.txt` (`sgp4` is needed only for `baseline_sgp4.py`):

```bash
pip install -r requirements.txt
cd src
python sweep.py
```

Run every script from `src/`. Each reads and writes its JSON files in `src/`; the figure scripts write to
`figures/`. The stored JSON files are the outputs behind the manuscript, so a script that only summarises
(for example `population3_analyse.py` or `threshold_equiv.py`) can be run without rerunning the computation
before it. Tested with Python 3.13, NumPy 2.5, SciPy 1.18, SymPy 1.14 and Matplotlib 3.11.

Constants (set in `j2ar.py`): mu = 398600.4418 km^3/s^2, R = 6378.137 km, J2 = 1.08262668e-3,
flattening 1/298.257223563. Table, figure and equation numbers below are those of the revised manuscript.

## Scripts

| Script | Produces |
|---|---|
| `j2ar.py` | Library: dynamics (J2, J2–J6), element conversion, near-circular closed forms (Appendix B), all-eccentricity predictor (Sec. 4.2, `predicted_min_radius_general`, `predicted_track`), ellipsoid surface, attributable geometry |
| `bnd.py` | Library: two-body perigee boundary by root-finding at given rho; one-step shifts (Eq. 27) for J2 dynamics, ellipsoid surface and both |
| `derive.py` | SymPy: Gauss-form check of the delta-a sign, eccentricity-vector terms (Eq. B15), projection check against Eq. S1, sextic (Eq. S5) |
| `sweep.py` | Deterministic 13-case x 144-phase validation of both minimum-radius predictors (Table 1) → `sweep.json`, `sweep_summary.json` |
| `lam.py` | J2-scaling, horizon and inclination tests (Table 2, Secs. 5.2–5.3) → `lam.json` |
| `baseline_sgp4.py` | SGP4 mean-element baseline and propagation timing (Table 3) → `baseline_sgp4.json` |
| `classify.py`, `classify_split.py` | 2000-object near-threshold classification test (Table 4); false exclusions and admissions, window dependence and error statistics (Sec. 6.2) → `classify.json`, `classify_summary.json`, `classify_split.json` |
| `make_att.py` | Builds the LEO attributable of Sec. 6.3 from a true object → `att_leo.json` |
| `energy.py`, `checks.py` | Energy-boundary edge shift (Eq. 12, Sec. 3.2) and Appendix A tables → `energy.json`, `checks.json` |
| `worked2.py`, `worked2_analyse.py`, `fig4.py` | Sec. 6.3 worked example, boundary eccentricities, energy-correction share, Fig. 1 → `worked2_summary.json` |
| `worked3.py`, `converge.py` | Worked example with apogee cap and ellipsoid surface, convergence in the rho step (Table 5) → `worked3.json`, `converge.json` |
| `review3_worked.py` | Shift distribution, scaled normal displacement, timings, attributable-noise comparison, raised-threshold comparison (Secs. 6.1 and 6.3) → `review3_worked.json` |
| `population3.py` | Population study (Sec. 6.4): 204 geometries, five stations on the reference ellipsoid, 200 rho values along each capped perigee boundary → `population3.json` (shipped gzipped; the scripts read either form) |
| `population3_analyse.py` | Table 6 and the latitude statistics of Sec. 6.4 → `population3_summary.json` |
| `population3_check.py` | Worked-example attributable through the population pipeline against Table 5; regression of three stored geometries → `population3_check.json` |
| `signcrit.py` | Closed-form first-order correction, Eqs. (23)–(25), against the predictor at every capped boundary point → `signcrit.json` |
| `onestep_check.py` | One-step update (Eq. 27) against root-finding at 612 random boundary points (Sec. 6.1) → `onestep_check.json` |
| `energy_pop.py` | Energy-boundary correction on the 204 population attributables: exact boundary against root-finding on the full energy, lambda-convergence of the remainder and the bound of Eq. (13) (Sec. 3.2) → `energy_pop.json`, `energy_pop_summary.json` |
| `near_grid.py` | Near-circular forms on 336 orbits: 6 semi-major axes, 8 eccentricities, 7 inclinations (Table B1, Secs. B.5 and B.8) → `near_grid.json` |
| `long_prop.py` | 1100-revolution propagation with revolution averages between node crossings (Fig. B1 right column, Secs. 4.2 and B.6) → `long_prop.json` |
| `drag_check.py` | One-revolution effect of drag on the minimum altitude of candidates at thresholds of 100, 150 and 200 km (Sec. 6.1) → `drag_check.json` |
| `par_compare.py` | The perigee constraint inside a probabilistic admissible region: 619 near-threshold objects, one noisy tracklet each, 5000 particles per object; two-body sampler, J2 sampler (Eq. 26 and its inclusive form) and propagation filter, with true-object retention over 100 attributable draws and timing (Sec. 6.5, Table 7) → `par_compare.json` |
| `j3_nearcirc.py` | Predictor against J2-only and J2–J6 integrations for 192 near-circular LEO orbits, including i = 63.4° (Sec. 4.2) → `j3_nearcirc.json` |
| `classify_holdout.py` | Classification test of Sec. 6.2 on a fresh draw at h = 100 km (hold-out test of the 0.25 km margin) and on a draw at h = 200 km → `classify_holdout.json` |
| `s4_check.py` | Phase-free padding of Online Resource 1, Sect. S4 against the integrated minimum radius on the near-circular orbits of Table 1 → `s4_check.json` |
| `tables3d.py` | Rows of Tables B2, B3, S1 (with the vector-form amplitude) and S2 to three or four decimals from `numerics.json` and `t5extra.json` → `tables3d.json` |
| `review4_checks.py` | Energy shift over the admissible range of the worked attributable; Fig. B2(b) residuals of the scalar and vector forms; pointwise error and movement of the minimum for the cases of Table 2 → `review4_checks.json` |
| `classify_zonal.py` | Classification test of Sec. 6.2 on the original 2000 objects against a J2–J6 truth (Sec. 6.1) → `classify_zonal.json` |
| `noise_pop.py` | Astrometric noise (10 s, 11 obs, 1 arcsec; 5 s, 6 obs, 2 arcsec; linear and cubic fits) propagated through the two-body perigee boundary at all 57,047 population boundary points, against the J2 and total shifts (Sec. 6.4) → `noise_pop.json` |
| `noise_class.py` | Near-threshold classification from simulated noisy optical tracklets: 619 observable objects of the 2000-object sample, 40 noisy tracklets per arc type, cubic fits (Sec. 6.2) → `noise_class.json` |
| `fit_order_check.py` | Noise-free truncation error of quadratic and cubic tracklet fits for the same objects (Sec. 6.2) → `fit_order_check.json` |
| `threshold_equiv.py` | Threshold equivalent of the dynamical correction for each of the 204 population regions, same definition as `equiv_raise_km` in `worked3.py` (Secs. 6.4 and 7) → `threshold_equiv.json` |
| `opt_case.py` | Optical attributable of object 1105 of the classification sample from a station at Sutherland's latitude: both perigee boundaries at the true range and the twilight visibility check (Sec. 6.2) → `opt_case.json` |
| `omega_sim.py` | Integrated minimum, maximum and span of the short-period r_p response for omega = 0 to 180 deg at i = 45, 63.4 and 98 deg, against the closed form (Sect. S1) → `omega_sim.json` |
| `fig_lat.py` | Fig. 2 |
| `fig_secular.py` | Fig. B1 (run `long_prop.py` first) and the drift of the orbit averages quoted in its caption → `fig_secular.json` |
| `figs.py` | Figs. B2 and S1 |
| `numerics.py`, `t5extra.py` | Tables B2, B3, S1, S2 and the e(t) ranges and eccentricity-vector residuals of Sect. S2 → `numerics.json`, `t5extra.json` |
| `review3_small.py`, `padding.py` | Epoch-phase-free padding over inclination (Table S3 of an earlier draft, withdrawn; see `s4_check.py`); near-circular predictor with secular perigee rotation; shortcut rule against r_star → `review3_small.json`, `padding.json` |
| `anchor_test.py` | 24-orbit test of the epoch-anchored against the unanchored perigee rule → `anchor.json` |

Superseded and kept for the record: `minr_test.py` (replaced by `sweep.py`); `t_ordering.py` (early ordering diagnostic for the near-circular forms, replaced by `near_grid.py`); `worked.py`, `worked_patch.py`,
`worked_analyse.py` (original attributable); `population.py` (76 geometries); `population2.py`, `latrule.py`
(116 geometries, three stations on a sphere, 80 rho values per region).

Conventions: disturbing function R = −δΦ (Kaula); short-period terms zero-mean in u; initial osculating
state Ω = ω = ν0 = 0 unless stated; DOP853, rtol = atol = 1e-12; peak-to-peak measured over the second of
three integrated orbits; horizon of 1.1 osculating periods for predictor and truth.

Random draws use fixed seeds set in the scripts: classification, seeds 0–1999 (`opt_case.py` reuses seed 1105); tracklet noise in `noise_class.py`, 10000 + object seed; SGP4 baseline, 5; lambda test, 11;
one-step check, 3; drag check, 100k + s for eccentricity index k and orientation s; probabilistic regions in `par_compare.py`, 20000 + object seed for the tracklet and 30000 + object seed for the particles; near-circular J2–J6 check, 31; hold-out classification, seeds 2000–3999 (h = 100 km) and 4000–5999 (h = 200 km).

Run times on two cores: `sweep.py` and `worked2.py` about 10 minutes each, `population3.py` about 10 minutes,
`drag_check.py` about 3 minutes, `near_grid.py` about 2 minutes, the rest under 2 minutes.

## Citation

If you use this code, please cite the paper and the archived software:

```bibtex
@article{nesvinga2026j2,
  author  = {Nesvinga, P. A.},
  title   = {Perturbation-Aware Admissible Regions: First-Order J2 Corrections to Too-Short-Arc Boundary Construction},
  journal = {The Journal of the Astronautical Sciences},
  year    = {2026},
  note    = {under review}
}

@software{nesvinga2026j2code,
  author    = {Nesvinga, P. A.},
  title     = {Perturbation-Aware Admissible Regions: code and data},
  version   = {2.1.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22035936},
  url       = {https://doi.org/10.5281/zenodo.22035936}
}
```

The DOI above is the concept DOI and always resolves to the latest release. To cite a specific version, use the
version DOI listed on the Zenodo record.

## License

MIT License; see the LICENSE file.
