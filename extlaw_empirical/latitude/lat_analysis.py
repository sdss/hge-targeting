"""Latitude dependence of red clump colour-excess ratios from latgrid/t_*.txt (LBIN binned medians).

Per tile and law:
  R45  = E(H-Ks)/E(H-[4.5])  free slope, (J-Ks)0 window + H0 box, Ks<14.5
  RW2  = E(H-Ks)/E(H-W2)     same, W2 from flux, W2 limit 13 if density < 0.8 M/deg2 else 12
  RJH  = E(J-H)/E(H-Ks)      free slope, J-free H0 box, H-Ks >= XJ (0.6 default, 0.35 'short')
Anchored variants: slope through the red clump intrinsic point (0.10, y0), y0 from long-baseline |b|<=1 tiles.
usage: python lat_analysis.py DIR
"""
import sys, glob, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lat_fit import load, prep, free, anchored
DIR = sys.argv[1] if len(sys.argv) > 1 else "latgrid"
D = load(f"{DIR}/t_*.txt")
dens = {}
for f in glob.glob(f"{DIR}/t_*.txt"):
    for w in (l.split() for l in open(f)):
        if w and w[0] == "DENS": dens[(float(w[1]), float(w[2]))] = float(w[4].split("=")[1])
tiles = sorted({k[:2] for k in D if len(k) == 3})
def w2col(t): return "H-W2_13" if dens.get(t, 9e9) < 8e5 else "H-W2_12"

rows = []
for t in tiles:
    for law in ("zas", "nish"):
        r = dict(l=t[0], b=t[1], law=law, dens=dens.get(t, np.nan))
        for q, col, sel, xlo in [("R45", "H-45", "win", -1), ("RW2", w2col(t), "win", -1),
                                 ("RJH", "J-H", "jfree", 0.6), ("RJHs", "J-H", "jfree", 0.35), ("RJHw", "J-H", "win", 0.2), ("SW45", "W2-45", "win", -1)]:
            raw = D.get(t + (law, sel, col), np.zeros((0, 4)))
            a = prep(raw, "H-W2" if col.startswith("H-W2") else col, xlo=xlo)
            f = free(a)
            r[q + "_raw"] = a
            if f is None: continue
            s, e, icpt, x0, x1 = f
            if q in ("R45", "RW2"): r[q], r[q + "e"] = 1/s, e/s**2
            elif q == "SW45" and (x1 - x0) < 0.4: continue
            else: r[q], r[q + "e"] = s, e
            r[q + "_x"] = (x0, x1); r[q + "_y0"] = icpt + 0.10*s
        rows.append(r)

# --- intrinsic anchors from long-baseline |b|<=1 tiles
def anchor(q):
    v = [r[q + "_y0"] for r in rows if abs(r["b"]) <= 1 and q in r and r[q + "_x"][1] - r[q + "_x"][0] >= 1.0 and r[q + "e"] < 0.02]
    return (np.median(v), 1.4826*np.median(np.abs(np.array(v) - np.median(v))), len(v)) if v else (np.nan, np.nan, 0)
A = {q: anchor(q) for q in ("R45", "RW2", "RJH")}
for q, (y0, sd, n) in A.items(): print(f"ANCHOR {q}: y0(x=0.10) = {y0:.3f}  scatter {sd:.3f}  from {n} tile-laws")
for r in rows:
    for q, base in (("R45a", "R45"), ("RW2a", "RW2"), ("RJHa", "RJHw")):
        a = r.get(base + "_raw")
        if a is None or len(a) == 0 or not np.isfinite(A[base[:3] if base != "RJHw" else "RJH"][0]): continue
        y0 = A["RJH"][0] if base == "RJHw" else A[base][0]
        f = anchored(a, y0, emin=0.15)
        if f is None: continue
        s, e = f[0], f[1]
        if q in ("R45a", "RW2a"): r[q], r[q + "e"] = 1/s, e/s**2
        else: r[q], r[q + "e"] = s, e

import pickle; pickle.dump(dict(rows=rows, A=A), open(f"{DIR}/lat_rows.pkl", "wb"))
for r in rows:
    print(f"{r['l']:5.0f} {r['b']:5.1f} {r['law']:4s} dens={r['dens']/1e6:4.2f}M  " +
          "  ".join(f"{q}={r[q]:.3f}±{r[q+'e']:.3f}" + (f"[{r[q+'_x'][0]:.2f}-{r[q+'_x'][1]:.2f}]" if q + "_x" in r else "")
                    for q in ("R45", "RW2", "SW45", "R45a", "RW2a", "RJH", "RJHs", "RJHw", "RJHa") if q in r))
