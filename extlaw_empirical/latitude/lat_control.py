"""Short-baseline control: refit plane tiles (b=0, +-1) over the H-Ks range of the off-plane tile at the same l."""
import pickle, numpy as np
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lat_fit import free
P = pickle.load(open("latgrid/lat_rows.pkl", "rb")); rows = P["rows"]
idx = {(r["l"], r["b"], r["law"]): r for r in rows}
def fit_in(a, x0, x1, inv):
    if a is None or len(a) == 0: return None
    m = (a[:, 0] >= x0 - 0.01) & (a[:, 0] <= x1 + 0.01); f = free(a[m])
    if f is None: return None
    return 1/f[0] if inv else f[0]
out = {}
for r in rows:
    if r["law"] != "zas" or abs(r["b"]) < 1.5: continue
    for q, inv in (("R45", True), ("RW2", True), ("RJHs", False)):
        if q + "_x" not in r or r[q + "e"] > (0.05 if q != "RJHs" else 0.06): continue
        x0, x1 = r[q + "_x"]
        if x1 - x0 < 0.3: continue
        for bp in (0.0, -1.0, 1.0):
            p = idx.get((r["l"], bp, "zas"))
            if not p or q + "_raw" not in p: continue
            full = p.get(q); short = fit_in(p[q + "_raw"], x0, x1, inv)
            if full is None or short is None: continue
            out.setdefault((r["b"], q), []).append((r[q], short, full, x1 - x0))
print("off-plane value vs plane tile refit over the same H-Ks range (median over l, |l|>=12 and bulge mixed)")
print(f"{'b':>5} {'q':5} {'n':>3} {'offplane':>9} {'plane_short':>12} {'plane_full':>11}  {'off - plane_short':>17}  span")
for (b, q), v in sorted(out.items()):
    v = np.array(v); d = v[:, 0] - v[:, 1]
    print(f"{b:5.1f} {q:5} {len(v):3d} {np.median(v[:,0]):9.3f} {np.median(v[:,1]):12.3f} {np.median(v[:,2]):11.3f}  {np.median(d):+8.3f} [{np.percentile(d,16):+.3f},{np.percentile(d,84):+.3f}]  {np.median(v[:,3]):.2f}")
