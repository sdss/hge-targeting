# Extinction-law ratios off the plane and across the sky (HGE extinction, Problem 2)

How E(J-H)/E(H-Ks), E(H-Ks)/E(H-[4.5]) and E(H-Ks)/E(H-W2) change with Galactic latitude and position.
Two independent methods. All scripts print or save aggregates only; results derive from internal SDSS-V
data and are **not** committed (run from a work directory under `extlaw_empirical/results/`).

## 1. Red clump tiles in HIC v1 (`rc_lat.py`)

Extends the `../rc_grid` tile method to |b| = 1.5-4 (341 tiles, l = -60..60). Tiles are read on CHPC over ssh
(read-only). W2 is recomputed from the unWISE flux (`W2 = 22.5 - 2.5 log10(unwise_flux_w2)`), because the
HIC v1 `unwise_w2mag` column is not a valid magnitude.

```bash
bash ../../latitude/run_lat.sh            # grid_lat.txt: "l b radius dlo dhi" (H0 box from make_grid.py) -> latgrid/
python ../../latitude/lat_analysis.py latgrid   # free and anchored fits per tile -> latgrid/lat_rows.pkl
python ../../latitude/lat_summary.py      # medians per b row
python ../../latitude/lat_control.py      # plane tiles refit over the off-plane H-Ks range
python ../../latitude/plot_lat.py         # latgrid/ratios_vs_b.png
```

Off the plane the red clump H-Ks range collapses and the intrinsic colour spread dominates, so this method
is only usable to |b| of about 1.5-2.

## 2. Spectroscopic giants (`lat_giants.py`, `giant_map.py`)

Per-star colour excesses from `../extlaw_trial.py` (`excess_table.fits`). Estimator: Teff 3900-4800 K;
Teff zero points from low-reddening stars; stars binned on an *instrument*, the median E(H-W2) of their
nearest neighbours (excluding the star), never on their own E(H-W2), which shares H noise with the colours
and biases the slopes; slope of binned medians against E(H-W2) with a free intercept; bootstrap errors.

```bash
python ../../latitude/lat_giants.py excess_table.fits latgiants      # by |b| bin, longitude group, hemisphere
python ../../latitude/plot_lat_giants.py                             # latgiants/giant_ratios_vs_b.png
INSTR=sky NSIDE=8 MINN=300 python ../../latitude/giant_map.py excess_table.fits giantmap
INSTR=sky NSIDE=4 MINN=300 python ../../latitude/giant_map.py excess_table.fits giantmap
python ../../latitude/plot_giant_map.py                              # coarse all-sky map
INSTR=3d KNN=400  python ../../latitude/giant_map.py excess_table.fits giantmap
INSTR=3d KNN=1000 python ../../latitude/giant_map.py excess_table.fits giantmap
python ../../latitude/plot_giant_knn.py                              # adaptive-resolution sky and plane maps
INSTR=3d KNN=800 SPLIT=1 python ../../latitude/giant_map.py excess_table.fits giantmap   # split-half test
```

`INSTR=3d` finds neighbours in sky position and distance modulus, so reddening that grows along one
sightline can drive the fit in small cells.
