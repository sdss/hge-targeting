# Red clump colour-excess ratio grid (HGE extinction, Problem 2)

Measures E(H-Ks)/E(H-[4.5]) and E(J-H)/E(H-Ks) from red clump stars in 0.75-deg tiles of the
HIC v1 catalogue along the plane, then smooths them into an l-b ratio map. The tile scripts are
piped to CHPC over ssh, read the HIC Parquet files read-only, and print only aggregates
(histograms, binned medians, fits).

Results are derived from internal SDSS-V data and are **not** committed. Run from a work directory
under `extlaw_empirical/results/` (git-ignored):

```bash
mkdir -p ../results/rc_grid && cd ../results/rc_grid
python ../../rc_grid/make_grid.py /path/to/outputfiles/hge_gums_marshall   # grid.txt (synthpop H0 box per tile)
bash ../../rc_grid/run_grid.sh        # E(H-Ks)/E(H-[4.5]) per tile  -> grid/
bash ../../rc_grid/run_jgrid.sh       # E(J-H)/E(H-Ks) per tile      -> jgrid/
python ../../rc_grid/map_grid.py      # [4.5] ratio plots + grid/grid_tiles.txt
python ../../rc_grid/map_jgrid.py     # J-H plots + jgrid/jh_tiles.txt
mkdir -p ratio_map && python ../../rc_grid/build_ratio_map.py 3.0   # smoothed map -> ratio_map/
```

| script | what it does |
|---|---|
| `make_grid.py` | per-sightline red clump H0 spread (mode-p10, p90-mode) from synthpop; tile list |
| `rc_broad.py` | tile fit: H-Ks dereddening (Zasowski+09 and Nishiyama+09 laws), (J-Ks)0 window + synthpop H0 box, Ks < 14.5 for GLIMPSE completeness; whole tile and nside-128 sub-pixels |
| `rc_jh.py` | E(J-H)/E(H-Ks) with a J-free selection (H0 box only, H-Ks >= 0.6); also the input-law window and a self-consistent iteration, for comparison |
| `map_grid.py`, `map_jgrid.py` | collect tile results, region medians, plots |
| `build_ratio_map.py` | inverse-variance Gaussian smoothing in l per b row, gap fill, flags -> `ratio_map.csv` |
| `ratio_lookup.py` | `RatioMap(csv)(q, l, b, use_tile=False)`: bilinear lookup of R45 / RJH / RJH_2M |

Notes: a (J-Ks)0 window built from an assumed law biases E(J-H)/E(H-Ks) toward that law, hence the
J-free selection in `rc_jh.py`. The [4.5] ratios are insensitive to the input law (~0.01).

Photometric system: HIC J/H/Ks come mostly from VIRAC2 or UKIDSS GPS, not 2MASS, and on the same
stars HIC gives a steeper E(J-H)/E(H-Ks) than 2MASS (HIC H-Ks is compressed by a few percent). `RJH`
is in HIC's own system and is the one to use when dereddening HIC photometry. `RJH_2M` converts it to
the 2MASS system (factor `HIC_TO_2MASS` in `build_ratio_map.py`, with its tile-to-tile scatter added to
the error) for comparison with literature laws and 2MASS-based measurements. `R45` uses HIC H-Ks
as measured and has not been converted.
