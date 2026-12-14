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
MODE = "lat"
TAG = f"{L0} {B0} {MODE}"
base = "/uufs/chpc.utah.edu/common/home/sdss/sdss6work/target/catalogues/parquet/hic_v1/"
c = SkyCoord(l=L0*u.deg, b=B0*u.deg, frame="galactic").icrs
pix = hp.query_disc(256, hp.ang2vec(c.ra.deg, c.dec.deg, lonlat=True), np.radians(RAD))
pmin, pmax = pix.min(), pix.max()

cols = ["healpix", "class", "phot_src", "J", "H", "Ks", "eJ", "eH", "eKs", "flag_suspicious",
        "glimpse_mag45", "glimpse_mag45err", "glimpse_sep", "glimpse_is_brightest",
        "unwise_flux_w2", "unwise_dflux_w2", "unwise_qf_w2", "unwise_sep", "unwise_is_brightest"]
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
# HIC v1 unwise_w2mag is not a valid magnitude; recompute Vega W2 from the unWISE flux (nanomaggies)
f2 = d.unwise_flux_w2.values; okf = f2 > 0
d["W2"] = np.where(okf, 22.5 - 2.5*np.log10(np.where(okf, f2, 1.0)), np.nan)
d["eW2"] = np.where(okf, 1.085736*d.unwise_dflux_w2.values/np.where(okf, f2, 1.0), np.nan)
for k in ["J", "glimpse_mag45"]:
    d.loc[np.abs(d[k]) > 50, k] = np.nan
s = d[d.H.notna() & d.Ks.notna()].copy(); del d
s["x"] = s.H - s.Ks
good45 = (s.glimpse_is_brightest.fillna(False).astype(bool) & (s.glimpse_sep < 1.0) & (s.glimpse_mag45err < 0.25) & s.glimpse_mag45.notna()).values
goodW2 = (s.unwise_is_brightest.fillna(False).astype(bool) & (s.unwise_sep < 1.0) & (s.unwise_qf_w2 > 0.9) & (s.eW2 < 0.1) & s.W2.notna()).values
W2 = s.W2.values
bright = (s.Ks < 14.5).values
print(f"CLEAN {TAG} n={len(s)} good45={good45.mean():.3f} goodW2={goodW2.mean():.3f} goodJ={s.J.notna().mean():.3f} "
      f"good45_ks145={good45[bright].mean():.3f} goodW2_ks145={goodW2[bright].mean():.3f}")
LAWS = {"zas": dict(aj=2.64, ah=1.55), "nish": dict(aj=3.02, ah=1.73)}
HK0, JWN, BW = 0.10, 0.12, 0.025
def h0_clump(h0):
    hb = np.arange(9.0, 15.6, 0.1); hh, _ = np.histogram(h0, bins=hb); xc = hb[:-1] + 0.05
    if hh.sum() < 500: return np.nan, 0.0
    lg = np.log10(hh + 1); r = lg - np.polyval(np.polyfit(xc, lg, 2), xc); sm = np.convolve(r, np.ones(3)/3, "same")
    w = (xc > 9.5) & (xc < 13.8); i = np.where(w)[0][np.argmax(sm[w])]
    return xc[i], sm[i]
x = s.x.values; Ks = s.Ks.values
COLS = {"J-H": ((s.J - s.H).values, np.isfinite(s.J.values)),
        "H-45": ((s.H - s.glimpse_mag45).values, good45 & bright),
        "H-W2_11": ((s.H - s.W2).values, goodW2 & bright & (W2 < 11)),
        "H-W2_12": ((s.H - s.W2).values, goodW2 & bright & (W2 < 12)),
        "H-W2_13": ((s.H - s.W2).values, goodW2 & bright & (W2 < 13)),
        "W2-45": ((s.W2 - s.glimpse_mag45).values, goodW2 & good45 & bright)}
# blending diagnostic: W2-[4.5] vs W2 for all stars with both
bb = goodW2 & good45
print(f"W2CAL {TAG} " + " ".join("%.1f:%.4f:%d" % (a + 0.25, np.median((W2 - s.glimpse_mag45.values)[bb & (W2 >= a) & (W2 < a + 0.5)]), np.sum(bb & (W2 >= a) & (W2 < a + 0.5)))
                                  for a in np.arange(6, 15, 0.5) if np.sum(bb & (W2 >= a) & (W2 < a + 0.5)) >= 30))
print(f"DENS {TAG} rows_per_deg2={len(s)/(len(pix)*hp.nside2pixarea(256, degrees=True)):.0f}")
def binned(sel, law, name):
    """Binned medians vs H-Ks: x:median:n:coverage (coverage = fraction of selected stars in the bin with the colour)."""
    for c, (y, need) in COLS.items():
        out = []
        for a in np.arange(-0.1, 2.5, BW):
            mm = sel & (x >= a) & (x < a + BW); k = mm & need
            if k.sum() >= 20: out.append("%.4f:%.4f:%d:%.3f" % (np.median(x[k]), np.median(y[k]), k.sum(), k.sum()/mm.sum()))
        print(f"LBIN {TAG} {law} {name} {c} " + " ".join(out))
for law, L in LAWS.items():
    ak = (x - HK0) / (L["ah"] - 1)
    jk0 = (s.J.values - Ks) - (L["aj"] - 1)*ak; h0 = s.H.values - L["ah"]*ak
    g = (h0 > 8.5) & (h0 < 14.0); jb = np.arange(0.45, 0.95, 0.02); h_, _ = np.histogram(jk0[g], bins=jb)
    jp = jb[np.argmax(np.convolve(h_, np.ones(3)/3, "same"))] + 0.01
    nar = np.abs(jk0 - jp) < JWN
    hpk, prom = h0_clump(h0[nar]); lo, hi = hpk - DLO, min(hpk + DHI, 14.3)
    box = (h0 > lo) & (h0 < hi)
    print(f"LBOX {TAG} {law} jkpk={jp:.3f} h0pk={hpk:.2f} prom={prom:.3f} box={lo:.2f}-{hi:.2f} n_win={np.sum(box & nar)} n_box={np.sum(box)}")
    print(f"XHIST {TAG} {law} " + " ".join(str(int(v)) for v in np.histogram(x[box & nar], bins=np.arange(-0.1, 2.5, 0.05))[0]))
    binned(box & nar, law, "win")      # (J-Ks)0 window + H0 box: for mid-IR ratios
    binned(box, law, "jfree")          # H0 box only: for J-H
