"""Extinction-law ratios vs Galactic latitude from spectroscopic giants (per-star colour excesses).

Input: excess_table.fits from extlaw_trial.py (E_c = c_obs - high-latitude locus(Teff, [M/H])).
Method, per latitude bin (and longitude group):
  * Teff 3900-4800 K (limits bandpass/locus Teff effects)
  * zero points: median E_c of stars with neighbour reddening < 0.03, per 100 K Teff bin, subtracted
  * instrument z = median E(H-W2) of the K nearest sky neighbours (excluding the star), so a star's own
    H/W2 noise does not enter the binning variable (avoids correlated-noise slope bias)
  * bin stars by z; slope of median E_c vs median E(H-W2) across bins (free intercept), bootstrap errors
Outputs aggregates only.  usage: python lat_giants.py excess_table.fits outdir
"""
import sys, os, numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
path, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
K = int(os.environ.get("K", 20)); TLO, THI = int(os.environ.get("TLO", 3900)), int(os.environ.get("THI", 4800)); ZPMH = os.environ.get("ZPMH", "0") == "1"
t = Table.read(path)
l = ((np.array(t["l"]) + 180) % 360) - 180; b = np.array(t["b"]); teff = np.array(t["teff"]); mh = np.array(t["mh"])
E = {k: np.array(t["E_" + k], float) for k in ("J_H", "H_Ks", "H_W2", "J_Ks", "H_W1")}
sel = (teff >= TLO) & (teff < THI) & np.isfinite(E["H_W2"]) & np.isfinite(E["J_H"]) & np.isfinite(E["H_Ks"])
l, b, teff, mh = l[sel], b[sel], teff[sel], mh[sel]; E = {k: v[sel] for k, v in E.items()}
print(f"giants {TLO}-{THI} K: {sel.sum()}  K={K}  zp_by_mh={ZPMH}")

# neighbour instrument
xyz = np.c_[np.cos(np.radians(b))*np.cos(np.radians(l)), np.cos(np.radians(b))*np.sin(np.radians(l)), np.sin(np.radians(b))]
tree = cKDTree(xyz); dist, idx = tree.query(xyz, k=K + 1)
z = np.median(E["H_W2"][idx[:, 1:]], axis=1)
rad = np.degrees(2*np.arcsin(dist[:, -1]/2))
print(f"neighbour radius (deg) pct 10/50/90: {np.percentile(rad, [10, 50, 90]).round(2)}")
print(f"corr(own E_HW2, neighbour z) = {np.corrcoef(E['H_W2'], z)[0, 1]:.3f}")

# zero points per Teff bin from low-reddening stars
low = z < 0.03
for k in E:
    for lo in range(TLO, THI, 100):
        for mlo, mhi in ([(-9, -0.6), (-0.6, -0.3), (-0.3, 0.0), (0.0, 9)] if ZPMH else [(-9, 9)]):
            m = (teff >= lo) & (teff < lo + 100) & (mh >= mlo) & (mh < mhi)
            zp = np.nanmedian(E[k][m & low]) if np.sum(m & low) > 100 else 0.0
            E[k][m] -= zp
print("zero points removed using", low.sum(), "stars with z < 0.03")

def slopes(m, zb=None, nboot=200, rng=np.random.default_rng(1)):
    """binned-by-instrument medians -> slope of E_c vs E_HW2. Returns {c: (slope, err)}, zrange, nbins."""
    zz = z[m]
    if zb is None:
        q = np.unique(np.percentile(zz, np.linspace(0, 100, 13)))
        zb = q
    ib = np.digitize(zz, zb[1:-1])
    groups = [np.where(m)[0][ib == i] for i in range(len(zb) - 1)]
    groups = [g for g in groups if len(g) >= 40]
    if len(groups) < 4: return None
    def fit(gs):
        x = np.array([np.median(E["H_W2"][g]) for g in gs])
        if np.ptp(x) < 0.05: return None
        return {c: np.polyfit(x, [np.nanmedian(E[c][g]) for g in gs], 1)[0] for c in ("J_H", "H_Ks", "H_W1")}, x
    f0 = fit(groups)
    if f0 is None: return None
    res, x = f0; boots = []
    for _ in range(nboot):
        gs = [g[rng.integers(0, len(g), len(g))] for g in groups]
        fb = fit(gs)
        if fb: boots.append([fb[0]["J_H"], fb[0]["H_Ks"], fb[0]["H_W1"], fb[0]["J_H"]/fb[0]["H_Ks"]])
    bs = np.array(boots); err = bs.std(0)
    return dict(J_H=(res["J_H"], err[0]), H_Ks=(res["H_Ks"], err[1]), H_W1=(res["H_W1"], err[2]),
                NIR=(res["J_H"]/res["H_Ks"], err[3]), xr=(x.min(), x.max()), nb=len(groups), n=int(m.sum()))

BB = [0, 1, 2, 3, 4, 6, 8, 12, 20, 90]
LG = [("inner |l|<30", np.abs(l) < 30), ("|l| 30-90", (np.abs(l) >= 30) & (np.abs(l) < 90)), ("outer |l|>=90", np.abs(l) >= 90)]
rows = []
print("\nslopes vs E(H-W2) (free intercept, binned by neighbour reddening); E(H-Ks)/E(H-W2), E(J-H)/E(H-Ks), E(H-W1)/E(H-W2)")
for name, lm in LG + [("all l", np.ones(len(l), bool))]:
    print(f"== {name}")
    for lo, hi in zip(BB[:-1], BB[1:]):
        for sgn, sm in (("N", b > 0), ("S", b < 0), ("NS", np.ones(len(b), bool))):
            m = lm & sm & (np.abs(b) >= lo) & (np.abs(b) < hi) & (z > -0.05)
            r = slopes(m) if m.sum() > 600 else None
            if r is None: continue
            rows.append(dict(reg=name, blo=lo, bhi=hi, side=sgn, **r))
            if sgn == "NS":
                print(f"  |b| {lo:2d}-{hi:2d} n={r['n']:6d} E_HW2 {r['xr'][0]:.2f}-{r['xr'][1]:.2f}  "
                      f"HKs/HW2={r['H_Ks'][0]:.3f}±{r['H_Ks'][1]:.3f}  JH/HKs={r['NIR'][0]:.3f}±{r['NIR'][1]:.3f}  HW1/HW2={r['H_W1'][0]:.3f}±{r['H_W1'][1]:.3f}")
import pickle; pickle.dump(rows, open(f"{out}/lat_giants_rows.pkl", "wb"))

# sanity: same estimator with the star's own E(H-W2) as binning variable (shows the correlated-noise bias)
print("\ncontrol, binning on own E(H-W2) instead of neighbours (all l):")
zsave = z.copy(); z = E["H_W2"].copy()
for lo, hi in zip(BB[:-1], BB[1:]):
    m = (np.abs(b) >= lo) & (np.abs(b) < hi) & (z > -0.05)
    r = slopes(m, nboot=30)
    if r: print(f"  |b| {lo:2d}-{hi:2d}  HKs/HW2={r['H_Ks'][0]:.3f}  JH/HKs={r['NIR'][0]:.3f}  E_HW2 {r['xr'][0]:.2f}-{r['xr'][1]:.2f}")
z = zsave
