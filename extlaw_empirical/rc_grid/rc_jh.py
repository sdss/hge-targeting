"""Broad red clump pass in one HIC v1 tile (read-only; prints aggregates only).
H-Ks-only dereddening with Zasowski+09 and Nishiyama+09 laws; (J-Ks)0 window + loose H0 cut;
then per nside-128 sub-pixel re-centring. usage: python - l b radius
"""
import sys, glob, warnings, numpy as np, pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
warnings.filterwarnings("ignore")

L0, B0, RAD = (float(x) for x in sys.argv[1:4])
DLO, DHI = (float(x) for x in sys.argv[4:6]) if len(sys.argv) > 5 else (0.5, 0.5)   # H0 box from synthpop clump spread
MODE = "jh"
TAG = f"{L0} {B0} {MODE}"
base = "/uufs/chpc.utah.edu/common/home/sdss/sdss6work/target/catalogues/parquet/hic_v1/"
c = SkyCoord(l=L0*u.deg, b=B0*u.deg, frame="galactic").icrs
pix = hp.query_disc(256, hp.ang2vec(c.ra.deg, c.dec.deg, lonlat=True), np.radians(RAD))
pmin, pmax = pix.min(), pix.max()

cols = ["healpix", "class", "phot_src", "J", "H", "Ks", "eJ", "eH", "eKs", "flag_suspicious",
        "glimpse_mag45", "glimpse_mag45err", "glimpse_sep", "glimpse_is_brightest",
        "unwise_w2mag", "unwise_w2err", "unwise_is_brightest"]
parts = []
for f in sorted(glob.glob(base + "*.parquet")):
    pf = pq.ParquetFile(f); md = pf.metadata
    st = [md.row_group(i).column(0).statistics for i in range(md.num_row_groups)]
    rgs = [i for i, s in enumerate(st) if not (s.max < pmin or s.min > pmax)]
    if rgs:
        t = pf.read_row_groups(rgs, columns=cols)
        parts.append(t.filter(pc.is_in(t["healpix"], value_set=pa.array(pix))))
d = pa.concat_tables(parts).to_pandas()
print(f"ZONE {TAG} npix={len(pix)} rows={len(d)}")
for k in ["J", "glimpse_mag45", "unwise_w2mag"]:
    d.loc[np.abs(d[k]) > 50, k] = np.nan
s = d[d.H.notna() & d.Ks.notna()].copy()
s["x"] = s.H - s.Ks

# ---- J-free selection for E(J-H)/E(H-Ks): H0 box from H-Ks dereddening, NO (J-Ks)0 window on stars.
# The jk0-based clump peak (a tile-level scalar) only centres the H0 box; it does not cut any star on J.
LAWS = {"zas": dict(aj=2.64, ah=1.55), "nish": dict(aj=3.02, ah=1.73)}
HK0, JWN = 0.10, 0.12
COVJ, SLOPEFRAC = 0.9, 0.75   # J coverage per bin; red-end flattening threshold
XLO = {'jfree': 0.60, 'jkwin': 0.45, 'jkit': 0.45}   # J-free needs H-Ks>=0.6 to shed foreground dwarfs
def h0_clump(h0):
    hb = np.arange(9.0, 15.6, 0.1); hh, _ = np.histogram(h0, bins=hb); xc = hb[:-1] + 0.05
    if hh.sum() < 500: return np.nan, 0.0
    lg = np.log10(hh + 1); r = lg - np.polyval(np.polyfit(xc, lg, 2), xc); sm = np.convolve(r, np.ones(3)/3, "same")
    w = (xc > 10.5) & (xc < 13.8); i = np.where(w)[0][np.argmax(sm[w])]
    return xc[i], sm[i]
def cmode(v, hw=0.12, it=6):
    c = np.median(v)
    for _ in range(it):
        w = v[np.abs(v - c) < hw]
        if len(w) < 10: break
        c = np.median(w)
    return c
def fit_jh(rc, law, sel, quiet=False):
    BW = 0.05; x = rc.x.values; y = (rc.J - rc.H).values; hasJ = np.isfinite(y); out = {}
    if len(rc) < 200: return out
    res = {"med": ([], []), "mode": ([], [])}
    for a in np.arange(XLO[sel], np.nanpercentile(x, 99), BW):
        mm = (x >= a) & (x < a + BW); k = mm & hasJ
        if k.sum() < 30 or k.sum() / max(mm.sum(), 1) <= COVJ: continue
        xm = np.median(x[k])
        res["med"][0].append(xm); res["med"][1].append(np.median(y[k]))
        res["mode"][0].append(xm); res["mode"][1].append(cmode(y[k]))
    for est, (xs, ys) in res.items():
        xs, ys = np.array(xs), np.array(ys)
        if len(xs) < 4: continue
        bad = np.where(np.diff(ys) < -0.03)[0]                  # J-limit turnover
        if len(bad): xs, ys = xs[:bad[0] + 1], ys[:bad[0] + 1]
        if len(xs) >= 8:                                         # gradual flattening: 4-bin local slope vs first 6 bins
            ref = np.polyfit(xs[:6], ys[:6], 1)[0]
            for i in range(6, len(xs)):
                if np.polyfit(xs[i-3:i+1], ys[i-3:i+1], 1)[0] < SLOPEFRAC*ref:
                    xs, ys = xs[:i-2], ys[:i-2]; break
        if len(xs) < 4 or np.ptp(xs) < 0.2: continue
        pp, cov = np.polyfit(xs, ys, 1, cov=True); out[est] = pp[0]
        if quiet: continue
        print(f"JHBIN {TAG} {law} {sel} {est} " + " ".join("%.4f:%.4f" % t for t in zip(xs, ys)))
        print(f"JHRES {TAG} {law} {sel} {est} n={len(rc)} jh={pp[0]:.4f} err={np.sqrt(cov[0,0]):.4f} hk={xs.min():.2f}-{xs.max():.2f} nb={len(xs)}")
    return out
def jk_window(aj, ah):
    ak = (s.x - HK0) / (ah - 1)
    jk0 = ((s.J - s.Ks) - (aj - 1)*ak).values; h0 = (s.H - ah*ak).values
    g = (h0 > 9.0) & (h0 < 14.0); jb = np.arange(0.45, 0.95, 0.02); h_, _ = np.histogram(jk0[g], bins=jb)
    jp = jb[np.argmax(np.convolve(h_, np.ones(3)/3, "same"))] + 0.01
    return jp, np.abs(jk0 - jp) < JWN, h0
for law, L in LAWS.items():
    jp, nar, h0 = jk_window(L["aj"], L["ah"])
    hpk, prom = h0_clump(h0[nar])
    hpk_jf, prom_jf = h0_clump(h0[(s.x > 0.3).values])        # fully J-free peak, for comparison
    lo, hi = hpk - DLO, min(hpk + DHI, 14.3)
    box = (h0 > lo) & (h0 < hi)                                # depends on A_H/A_Ks only, not on J
    print(f"JBOX {TAG} {law} jkpk={jp:.3f} h0pk={hpk:.2f} prom={prom:.3f} h0pk_jfree={hpk_jf:.2f} prom_jfree={prom_jf:.3f} box={lo:.2f}-{hi:.2f}")
    fit_jh(s[box], law, "jfree")                               # H0 box only, H-Ks>=0.6
    fit_jh(s[box & nar], law, "jkwin")                         # input-law (J-Ks)0 window (biased toward input)
    # self-consistent: A_J from the fitted ratio, iterate the (J-Ks)0 window to a fixed point
    r = (L["aj"] - L["ah"]) / (L["ah"] - 1); hist_r = [r]
    for it in range(20):
        aj = L["ah"] + r*(L["ah"] - 1); jp_i, nar_i, _ = jk_window(aj, L["ah"])
        o = fit_jh(s[box & nar_i], law, "jkit", quiet=True)
        if "med" not in o: break
        rn = o["med"]; hist_r.append(rn)
        if abs(rn - r) < 0.002: r = rn; break
        r = rn
    print(f"JHIT {TAG} {law} " + " ".join(f"{v:.4f}" for v in hist_r) + f" jkpk={jp_i:.3f}")
    fit_jh(s[box & nar_i], law, "jkit")
