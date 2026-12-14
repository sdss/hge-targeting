"""Sky maps of extinction-law ratios from spectroscopic giants (per-star colour excesses).

Same estimator as lat_giants.py (Teff 3900-4800 K, Teff zero points, neighbour instrument, binned slopes vs
E(H-W2) with free intercept), applied per sky cell instead of per latitude bin.
Env: INSTR=sky|3d (3d: neighbours in sky position and distance modulus, MUSC deg per mag),
     NSIDE, MINN   per-HEALPix-pixel fits (Galactic)  -> outdir/giant_map_{INSTR}_n{NSIDE}.pkl
     KNN=N [RMAX]  fit the N nearest giants around every nside-32 centre -> outdir/giant_knn_{INSTR}_k{N}.pkl
     SPLIT=1       with KNN: fit two random halves separately (split-half test of real structure)
     POOLONLY=1    only print pooled latitude-band fits (instrument check)
Outputs aggregates only.  usage: python giant_map.py excess_table.fits outdir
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
INSTR = os.environ.get("INSTR", "sky"); MUSC = float(os.environ.get("MUSC", 1.0))   # deg of sky per mag of distance modulus
if INSTR == "3d":   # neighbours in (sky, distance): lets reddening that grows along one sightline drive the fit
    mu = np.array(t["mu"], float)[sel]
    f3 = np.c_[np.degrees(xyz), mu*MUSC]; tr3 = cKDTree(f3); d3, i3 = tr3.query(f3, k=K + 1)
    z = np.median(E["H_W2"][i3[:, 1:]], axis=1)
    print(f"3-D instrument ({MUSC} deg/mag): neighbour 'radius' pct 10/50/90 {np.percentile(d3[:, -1], [10, 50, 90]).round(2)}; corr(own, z) = {np.corrcoef(E['H_W2'], z)[0, 1]:.3f}")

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
        q = np.unique(np.percentile(zz, np.linspace(0, 100, max(5, min(13, len(zz)//35 + 1)))))
        zb = q
    ib = np.digitize(zz, zb[1:-1])
    groups = [np.where(m)[0][ib == i] for i in range(len(zb) - 1)]
    groups = [g for g in groups if len(g) >= 30]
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
# ---- per-HEALPix-pixel ratios (Galactic nside NSIDE); aggregates only
import healpy as hp, pickle
NSIDE = int(os.environ.get("NSIDE", 8)); MINN = int(os.environ.get("MINN", 300))
for name, m in [("|b|<1 |l|<64", (np.abs(b) < 1) & (np.abs(l) < 64)), ("|b| 2-4", (np.abs(b) >= 2) & (np.abs(b) < 4)),
                ("|b| 4-8", (np.abs(b) >= 4) & (np.abs(b) < 8)), ("|b| 8-20", (np.abs(b) >= 8) & (np.abs(b) < 20)), ("all", np.ones(len(b), bool))]:
    r = slopes(m & (z > -0.05), nboot=40)
    print(f"POOLED {INSTR} {name:12s} JH/HKs={r['NIR'][0]:.3f}±{r['NIR'][1]:.3f}  HKs/HW2={r['H_Ks'][0]:.3f}±{r['H_Ks'][1]:.3f}  E {r['xr'][0]:.2f}-{r['xr'][1]:.2f}")
if os.environ.get("POOLONLY"): sys.exit()
KNN = int(os.environ.get("KNN", 0))
if KNN:   # fit the KNN nearest giants (on the sky) around every nside-32 pixel centre; resolution adapts to density
    NC = 32; cl, cb = hp.pix2ang(NC, np.arange(hp.nside2npix(NC)), lonlat=True); cl = (cl + 180) % 360 - 180
    cx = np.c_[np.cos(np.radians(cb))*np.cos(np.radians(cl)), np.cos(np.radians(cb))*np.sin(np.radians(cl)), np.sin(np.radians(cb))]
    dk, ik = tree.query(cx, k=KNN); rk = np.degrees(2*np.arcsin(dk[:, -1]/2))
    RMAX = float(os.environ.get("RMAX", 8.0)); res = {}
    for p in np.where(rk < RMAX)[0]:
        m = np.zeros(len(z), bool); m[ik[p]] = True; m &= z > -0.05
        if os.environ.get("SPLIT"):   # two independent random halves of the same neighbourhood
            hal = np.random.default_rng(7).random(len(z)) < 0.5
            res[p] = dict(n=int(m.sum()), rad=float(rk[p]), rA=slopes(m & hal, nboot=40), rB=slopes(m & ~hal, nboot=40)); continue
        res[p] = dict(n=int(m.sum()), rad=float(rk[p]), z90=float(np.percentile(z[m], 90)), r=slopes(m, nboot=40))
    pickle.dump(dict(nside=NC, knn=KNN, res=res, rad=rk), open(f"{out}/giant_knn_{INSTR}_k{KNN}{'_split' if os.environ.get('SPLIT') else ''}.pkl", "wb"))
    print(f"KNN {KNN}: centres with r<{RMAX} deg {len(res)}, fitted {sum(1 for d in res.values() if d.get('r') or d.get('rA'))}; radius pct 10/50/90 {np.percentile([d['rad'] for d in res.values()], [10, 50, 90]).round(2)}")
    sys.exit()
pix = hp.ang2pix(NSIDE, l, b, lonlat=True)
res = {}
for p in np.unique(pix):
    m = (pix == p) & (z > -0.05)
    if m.sum() < MINN: continue
    r = slopes(m, nboot=60)
    zmax = np.percentile(z[m], 90)
    res[p] = dict(n=int(m.sum()), z90=float(zmax), r=r)
pickle.dump(dict(nside=NSIDE, res=res), open(f"{out}/giant_map_{INSTR}_n{NSIDE}.pkl", "wb"))
ok = [p for p in res if res[p]["r"] is not None]
print(f"nside {NSIDE}: pixels with >=MINN giants {len(res)}, with a fit {len(ok)}")
