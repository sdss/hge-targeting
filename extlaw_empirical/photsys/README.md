# HIC vs 2MASS photometric system (HGE extinction, Problem 2)

HIC v1 J/H/Ks come mostly from VIRAC2 or UKIDSS GPS, not 2MASS; HIC also stores the 2MASS values
(`tm_J`, `tm_H`, `tm_Ks`). These scripts check how that changes colour-excess ratios.

| script | what it does |
|---|---|
| `hic_vs_2mass.py` | one HIC tile on CHPC (read-only, aggregates only): colour terms of HIC minus 2MASS per band and source, and the E(J-H)/E(H-Ks) slope of the same reddened stars in both systems, each binned on the *other* system's H-Ks so shared noise cannot bias it. `ssh utah python - l b radius < hic_vs_2mass.py` |
| `giants_fp.py` | spectroscopic-giant ratios (2MASS photometry) restricted to the red clump footprint, for comparison with the HIC red clump result |

The HIC-to-2MASS factor for E(J-H)/E(H-Ks) used by `../rc_grid/build_ratio_map.py` (`HIC_TO_2MASS`) comes
from `hic_vs_2mass.py`.
