# Intrinsic-color-aware RJCE (HGE extinction, Problem 1, v0.1)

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
res = pf.fit(j, h, ks, w1, w2, ej, eh, eks, ew1, ew2, i2=i2, ei2=ei2)   # with GLIMPSE [4.5]
res['ak'], res['ak_err'], res['ak_sys'], res['teff'], res['mh'], res['flags']
```

- **Photometry:** 2MASS J, H, Ks, unWISE W1, W2 and, optionally, GLIMPSE [4.5].
- **[4.5] (v0.1):** where [4.5] is given and fainter than 6.5 (IRAC2 saturation), H−[4.5] replaces H−W2 as the red anchor color (flag `USED_I2`). The two are never used together: they share H and nearly the same intrinsic-color error, and W2−[4.5] carries almost no reddening information.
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
| `flags` | 1 W2_BRIGHT · 2 NO_W1 · 4 NO_J · 8 NO_KS · 16 TEFF_LOW_EDGE · 32 TEFF_HIGH_EDGE · 64 DUST_EXCESS · 128 BAD_CHI2 · 256 NOT_FIT · 512 USED_I2 |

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

## GLIMPSE [4.5] (v0.1)

GLIMPSE covers only the plane, so (H−[4.5])₀ cannot be calibrated on unreddened
stars. It is bridged from W2 instead (`pipeline/i2_locus.py`), using 38.7k giants
with clean W2 (8–10.5) and [4.5] (> 6.5, error < 0.05):

- **No law needed:** W2−[4.5] = (W2−[4.5])₀ + r·E(H−W2), fitted within (Teff, [M/H]) cells, gives r = −0.004 ± 0.002. The two bands redden almost identically.
- **The offset:** (W2−[4.5])₀ = −0.03 to −0.05, nearly independent of Teff and [M/H]. So (H−[4.5])₀ = (H−W2)₀ + (W2−[4.5])₀(Teff); at [M/H] ≈ 0 that is +0.04 at 4850 K and +0.31 at 3050 K. RJCE assumes 0.08 for every star.
- **Low-reddening check:** stars with E(H−W2) < 0.15 match the bridge to +0.009 mag.
- **Cool end:** below about 3700 K, (H−[4.5])₀ inherits the anchored cool end of the H−W2 locus. A direct neighbor anchor in H−[4.5] has too few warm GLIMPSE references to test it.

Blind test on 41k APOGEE giants with good [4.5] (`tests/check_i2.py`), median A_K error:

| Teff | Fit with [4.5] | Fit with W2 | RJCE-[4.5] | RJCE-W2 |
| --- | --- | --- | --- | --- |
| 3100–3300 K | +0.065 | +0.060 | +0.138 | +0.200 |
| 3500–3700 K | +0.029 | +0.023 | +0.035 | +0.105 |
| 3900–4200 K | −0.007 | −0.004 | −0.021 | +0.052 |
| 4600–5300 K | +0.009 | +0.005 | −0.040 | +0.025 |

- The [4.5] and W2 fits of the same star agree to +0.004–0.005 at W2 8–10 and +0.011 at W2 10–11. That last offset follows a W2-brightness trend seen in the bridge, likely unWISE blending.
- Cool-end biases are larger here than for the full sample because GLIMPSE stars are more reddened, where the single mean extinction law breaks down (Problem 2).
- These APOGEE stars are bright, so W2 is still the better-measured band for them. The case for [4.5] is the faint, crowded, high-extinction HGE targets, which this sample does not reach.

## Known limits (v0.1)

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
python i2_locus.py $W/astra_raw.fits <sfd_map_dir> ../results/i2_locus
python export_loci.py ../results/anchor/loci.pkl ../../python/hgetargeting/extinction/data/loci_v0.fits ../results/i2_locus/i2_loci.pkl
python extract_luminaire.py luminaire-RC9-20261202.parquet $W/lum_trim.fits
python map_check.py $W/astra_raw.fits $W/lum_trim.fits luminaire-RC9-20261202.parquet <sfd_map_dir> ../results/anchor/hw2_anchored_locus_grid.csv ../results/mapcheck
python photfit_test.py $W/astra_raw.fits <sfd_map_dir> ../results/anchor/loci.pkl ../results/photfit
python pooled_test.py $W/astra_raw.fits <sfd_map_dir> ../results/anchor/loci.pkl ../results/pooled
python ../tests/check_photfit.py $W/astra_raw.fits <sfd_map_dir> ../results/anchor/loci.pkl
python ../tests/check_i2.py $W/astra_raw.fits <sfd_map_dir> ../results/i2_locus/i2_loci.pkl
```

What each step does:

| Script | Step |
| --- | --- |
| `extract_astra.py`, `extract_astra_raw.py` | Stream column subsets out of the 5 GB Astra HDU 2 (row-aligned) |
| `build_aspcap_raw.py` | Use raw Teff, log g, [M/H]; fill SDSS-IV S/N from DR17 |
| `rjce_trial.py` | High-latitude loci, unWISE bright-star bias, midplane comparison with RJCE |
| `anchor_trial.py` | Neighbor-anchored loci (pass 1 + bootstrap pass 2); pickles all loci |
| `i2_locus.py` | (W2−[4.5])₀ bridge and r; neighbor-anchor check of (H−[4.5])₀ |
| `export_loci.py` | Freeze loci (and, with the i2 pickle, the W2_I2_BRIDGE table) into `extinction/data/loci_v0.fits` |
| `extract_luminaire.py`, `map_check.py` | Bayestar19 / Edenhofer23 / Zhang23 cross-check |
| `photfit_test.py` | Blind test of the photometry-only fit (several variants) |
| `pooled_test.py` | Sky-neighbor pooling and Teff-bias correction (did not help) |
| `tests/check_photfit.py` | Checks that the library matches the pipeline: loci identical, blind-test numbers reproduced, missing bands handled |
| `tests/check_i2.py` | [4.5] path: library vs binned bridge locus, blind test on GLIMPSE giants, [4.5] vs W2 fit agreement |

Contact: David Nidever.
