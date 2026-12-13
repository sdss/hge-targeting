"""Tile list with per-sightline red clump H0 spread from synthpop (GUMS + Marshall, MIST).

usage: python make_grid.py SYNTHPOP_DIR [lmin lmax dl b1,b2,...]   (writes synthpop_rc_h0.csv and grid.txt in cwd)
H0 = 2MASS_H - (1 + e)*A_Ks with e = dE(H-Ks)/dA_Ks fitted per sightline; CHeB = phase 3, 1.8 < logg < 2.8.
grid.txt lines: l b dlo dhi, with dlo = mode - p10, dhi = p90 - mode of the clump H0 distribution,
taken from the nearest synthpop sightline (l clipped to the synthpop range, nearest b).
"""
import sys, glob, re, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
sp_dir = sys.argv[1]
lmin, lmax, dl = (float(x) for x in sys.argv[2:5]) if len(sys.argv) > 4 else (-64, 64, 2)
bs = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [-1.0, 0.0, 1.0]
rows = []
for f in sorted(glob.glob(f"{sp_dir}/hge_gums_marshall_l*_b*_scaled1000.000.csv")):
    l, b = map(float, re.search(r"_l(-?[\d.]+)_b(-?[\d.]+)_", f).groups())
    d = pd.read_csv(f, usecols=["phase", "logg", "A_Ks", "2MASS_H", "2MASS_Ks"])
    rc = d[(d.phase.round(3) == 3.0) & (d.logg > 1.8) & (d.logg < 2.8)]
    if len(rc) < 50: continue
    e = np.polyfit(rc.A_Ks, rc["2MASS_H"] - rc["2MASS_Ks"], 1)[0]
    h0 = rc["2MASS_H"] - (1 + e)*rc.A_Ks
    hb = np.arange(9, 16, 0.1); hh, _ = np.histogram(h0, bins=hb); sm = gaussian_filter1d(hh.astype(float), 2)
    mode = hb[np.argmax(sm)] + 0.05; p10, p50, p90 = np.percentile(h0, [10, 50, 90])
    rows.append((l, b, len(rc), mode, p10, p50, p90))
T = pd.DataFrame(rows, columns=["l", "b", "n", "mode", "p10", "p50", "p90"])
T["dlo"] = T["mode"] - T.p10; T["dhi"] = T.p90 - T["mode"]
T.to_csv("synthpop_rc_h0.csv", index=False)
out = []
for b in bs:
    for l in np.arange(lmin, lmax + dl/2, dl):
        sub = T[(T.b - b).abs() == (T.b - b).abs().min()]
        r = sub.iloc[np.argmin(np.abs(sub.l - np.clip(l, T.l.min(), T.l.max())))]
        out.append(f"{l:g} {b:g} {r.dlo:.2f} {r.dhi:.2f}")
open("grid.txt", "w").write("\n".join(out) + "\n")
print(f"{len(T)} synthpop sightlines -> {len(out)} tiles")
