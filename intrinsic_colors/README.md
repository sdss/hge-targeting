# Intrinsic-color-aware RJCE (HGE extinction, Problem 1, v0)

RJCE (Majewski, Zasowski & Nidever 2011) assumes every star has the same
intrinsic color, H−W2 = 0.05. Cool and tip-RGB giants are intrinsically much
redder, so RJCE overestimates their A_K, by about 0.1 mag at 3600 K and 0.2 mag
below 3300 K.

This code replaces the constant with calibrated intrinsic-color loci
C(Teff, [M/H]). It then fits Teff, [M/H] and A_K together from 2MASS + unWISE
photometry alone, so **no spectra are needed for the targets**. Spectroscopic
labels are used only to build the calibration.

- The library is in [`python/hgetargeting/extinction/`](../python/hgetargeting/extinction).
- This folder holds the scripts that rebuild the calibration from the catalogs, plus a check script.

## Try it

```python
from hgetargeting.extinction import PhotFit, FLAGS

pf = PhotFit()     # loads extinction/data/loci_v0.fits + photfit_v0.json
res = pf.fit(j, h, ks, w1, w2, ej, eh, eks, ew1, ew2)   # numpy arrays, Vega mags; NaN = missing
res['ak'], res['ak_err'], res['ak_sys'], res['teff'], res['mh'], res['flags']
```

- **Photometry:** 2MASS J, H, Ks and unWISE W1, W2.
- **Missing bands:** colors with a missing band are dropped per star (for example no J, so no J−H). H and W2 are required.
- **unWISE corrections:** W1 brighter than 8.5 is dropped. W2 between 7 and 8.4 is corrected for the unWISE bright-star bias. W2 brighter than 7 is not fit.

| Column | Meaning |
| --- | --- |
| `ak` | A_Ks at the most likely (Teff, [M/H]) grid point |
| `ak_err` | Posterior sd of A_K (statistical) |
| `ak_sys` | Locus systematic by photometric Teff (0.005–0.05 mag); excludes extinction-law error |
| `teff`, `mh` | Photometric Teff (ASPCAP raw scale) and [M/H] |
| `chi2`, `ncolors` | Fit quality; number of colors used (2–4) |
| `w12_0` | Dereddened W1−W2 (> 0 suggests circumstellar dust) |
| `ak_rjce` | Standard RJCE 0.918(H−W2−0.05), W2 bias-corrected, for comparison |
| `flags` | 1 W2_BRIGHT · 2 NO_W1 · 4 NO_J · 8 NO_KS · 16 TEFF_LOW_EDGE · 32 TEFF_HIGH_EDGE · 64 DUST_EXCESS · 128 BAD_CHI2 · 256 NOT_FIT |

## How well it works

The fit was blind-tested on 227k APOGEE giants with their spectroscopic labels
hidden. The table gives the A_K error, median / robust sd.

| Spectroscopic Teff | Photometric fit | RJCE |
| --- | --- | --- |
| 4600–5300 K | −0.000 / 0.009 | +0.021 |
| 4200–4600 K | +0.001 / 0.011 | +0.032 |
| 3700–4200 K | −0.002 to +0.000 / 0.013–0.025 | +0.05 to +0.07 |
| 3500–3700 K | +0.016 / 0.037 | +0.104 |
| 3300–3500 K | +0.035 / 0.057 | +0.150 |
| 3100–3300 K | +0.042 / 0.079 | +0.207 |

- **Overall:** stars off by more than 0.1 mag drop to 4.6%, from 26% with RJCE.
- **Midplane (|b| < 2°):** +0.005 ± 0.028 mag, against +0.085 ± 0.061 for RJCE.
- **Cool-end limit:** below about 3500 K the remaining bias is a limit of 2MASS + WISE colors. There, cooling moves a star almost parallel to the reddening vector.

## How the calibration was built

1. **High-latitude loci.** About 50k giants with SFD E(B−V) < 0.03, |b| > 10° and W2 > 8. The source catalog is Astra ASPCAP 0.8, using raw parameters, with S/N for SDSS-IV rows filled from DR17. Loci are binned medians in 100 K × 5 [M/H] bins, never extrapolated. Scatter is 0.022–0.027 mag. The unWISE bright-star bias was measured here.
2. **Warm-neighbor anchor (cool end).** A cool giant's reddening comes from the median excess of warm giants (4400–5200 K) near it on the sky (20′) and at a similar distance (|Δμ| < 0.5). The excess is measured in the same color, so no extinction law is assumed.
   - Pass 1 validates to +0.001 mag against the high-latitude locus.
   - A bootstrap pass 2 (references down to 3700 K, E(H−W2) < 0.25, no W1−W2 dust excess) reaches the bulge and about 3100 K.
3. **Validation.** Bayestar19, calibrated on warm giants, agrees with the anchored locus to 0.013 mag or better at 3300–3800 K. Edenhofer23 does not reach far enough to test these stars. Zhang23 (Gaia XP) overestimates E(B−V) for M giants.
4. **Photometry-only fit.** A grid in Teff and [M/H] with A_K solved analytically at each point. One mean extinction law, measured from warm reddened giants. A [M/H] prior of −0.2 ± 0.4, and the most likely grid point is reported.

Tried and rejected:
- Posterior-mean estimates and a Teff prior taken from the APOGEE sample: both biased warm.
- Pooling A_K from sky neighbors: the references are foreground to the cool targets.
- Correcting the bias using the photometric Teff: helps at 3500–3900 K but hurts below 3300 K.

## Known limits (v0)

- **A_K > 1** is biased by +0.03 to +0.09 mag, because one mean extinction law is used. That is Problem 2; see `../extinctionlaw/`.
- **Faint photometry and missing J at A_K ≳ 2 are not yet tested.** The test stars were bright (W2 > 7, W1 > 8.5, errors < 0.05). This is the highest-priority check.
- **Giants only:** dwarf contamination is not modelled.
- **No locus below about 3100 K**, the ASPCAP grid edge. Those stars are flagged `TEFF_LOW_EDGE`. Dusty AGB stars are flagged `DUST_EXCESS`.
- **Bootstrap offset:** the pass-2 bootstrap leaves about +0.01 mag at 3500–3800 K, not yet subtracted from the loci.
- **3100–3300 K:** the locus there is uncertain by 0.02–0.06 mag, where the anchor and Bayestar19 disagree.

## Rebuilding the calibration

Inputs: these are SDSS-V collaboration data, not public.
- `astraAllStarASPCAP-0.8.fits.gz` (HDU 2)
- `allStarLiter-dr17-synspec_rev1.fits.gz`
- `luminaire-RC9-20261202.parquet` (validation only)
- SFD 4096² polar maps

Run the steps from `pipeline/`. Outputs go to `../results/`, which is git-ignored because it holds detailed statistics of internal catalogs. `$W` is any scratch folder.

```bash
python extract_astra.py astraAllStarASPCAP-0.8.fits.gz $W/astra_trim.fits
python extract_astra_raw.py astraAllStarASPCAP-0.8.fits.gz $W/astra_cool.fits
python build_aspcap_raw.py $W/astra_trim.fits $W/astra_cool.fits allStarLiter-dr17-synspec_rev1.fits.gz $W/astra_raw.fits
python rjce_trial.py $W/astra_raw.fits <sfd_map_dir> ../results/highlat
python anchor_trial.py $W/astra_raw.fits <sfd_map_dir> ../results/anchor
python export_loci.py ../results/anchor/loci.pkl ../../python/hgetargeting/extinction/data/loci_v0.fits
python extract_luminaire.py luminaire-RC9-20261202.parquet $W/lum_trim.fits
python map_check.py $W/astra_raw.fits $W/lum_trim.fits luminaire-RC9-20261202.parquet <sfd_map_dir> ../results/anchor/hw2_anchored_locus_grid.csv ../results/mapcheck
python photfit_test.py $W/astra_raw.fits <sfd_map_dir> ../results/anchor/loci.pkl ../results/photfit
python pooled_test.py $W/astra_raw.fits <sfd_map_dir> ../results/anchor/loci.pkl ../results/pooled
python ../tests/check_photfit.py $W/astra_raw.fits <sfd_map_dir> ../results/anchor/loci.pkl
```

What each step does:

| Script | Step |
| --- | --- |
| `extract_astra.py`, `extract_astra_raw.py` | Stream column subsets out of the 5 GB Astra HDU 2 (row-aligned) |
| `build_aspcap_raw.py` | Use raw Teff, log g, [M/H]; fill SDSS-IV S/N from DR17 |
| `rjce_trial.py` | High-latitude loci, unWISE bright-star bias, midplane comparison with RJCE |
| `anchor_trial.py` | Neighbor-anchored loci (pass 1 + bootstrap pass 2); pickles all loci |
| `export_loci.py` | Freeze loci into `extinction/data/loci_v0.fits` |
| `extract_luminaire.py`, `map_check.py` | Bayestar19 / Edenhofer23 / Zhang23 cross-check |
| `photfit_test.py` | Blind test of the photometry-only fit (several variants) |
| `pooled_test.py` | Sky-neighbor pooling and Teff-bias correction (did not help) |
| `tests/check_photfit.py` | Checks that the library matches the pipeline: loci identical, blind-test numbers reproduced, missing bands handled |

Contact: David Nidever.
