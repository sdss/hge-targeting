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
MODE = "broad"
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

def hist(name, xv, yv, xr, yr, n):
    xv, yv = np.asarray(xv, float), np.asarray(yv, float); f = np.isfinite(xv) & np.isfinite(yv)
    H, _, _ = np.histogram2d(xv[f], yv[f], bins=n, range=[xr, yr])
    print(f"HIST {TAG} {name} {xr[0]:.4f} {xr[1]:.4f} {yr[0]:.4f} {yr[1]:.4f} {n} " + " ".join(str(int(v)) for v in H.ravel()))

hist("CMD_ALLROWS", d.H - d.Ks, d.Ks, (0.0, 2.5), (9.0, 18.0), 120)

# ---- loose quality cuts
for k in ["J", "glimpse_mag45", "unwise_w2mag"]:
    d.loc[np.abs(d[k]) > 50, k] = np.nan                      # sentinels (~1e6)
CUTS = "none"
if CUTS == "loose": ok = (~d["class"].isin(["unclassifiable", "inconsistent"]) & (d.eH < 0.1) & (d.eKs < 0.1))
else:               ok = d.H.notna() & d.Ks.notna()          # all stars
s = d[ok].copy()
s["x"] = s.H - s.Ks
s["good45"] = s.glimpse_is_brightest.fillna(False).astype(bool) & (s.glimpse_sep < 1.0) & (s.glimpse_mag45err < 0.25) & s.glimpse_mag45.notna()
s["goodJ"] = s.J.notna()
s["goodW2"] = s.unwise_is_brightest.fillna(False).astype(bool) & (s.unwise_w2err < 0.15)
print(f"CLEAN {TAG} n={len(s)} good45={s.good45.mean():.2f} goodJ={s.goodJ.mean():.2f} susp={s.flag_suspicious.fillna(False).astype(bool).mean():.3f}")
hist("CMD_CLEAN", s.x, s.Ks, (0.0, 2.5), (9.0, 18.0), 120)


# ---- broad pass: deredden with H-Ks only (leaves the [4.5] ratios unbiased), (J-Ks)0 window + loose H0 cut
LAWS = {"zas":  dict(aj=2.64, ah=1.55),     # Zasowski+09: A_H/A_Ks=1.55 (Indebetouw+05), CER_J~-1.98
        "nish": dict(aj=3.02, ah=1.73)}     # Nishiyama+09 GC
HK0, JK0_LO, JK0_HI, JW, H0_LO, H0_HI, KSMAX = 0.10, 0.45, 0.95, 0.20, 9.0, 14.0, 14.5
SUBNSIDE = 128
s["subpix"] = hp.ring2nest(256, s.healpix.values) // 4          # nside-128 parent (NEST), ~0.46 deg
def fit_all(rc, tag):
    out = {}; BW = 0.05
    for name, y, need in [("J-H", rc.J - rc.H, rc.J.notna().values),
                          ("H-[4.5]", rc.H - rc.glimpse_mag45, rc.good45.values & (rc.Ks < KSMAX).values),
                          ("Ks-[4.5]", rc.Ks - rc.glimpse_mag45, rc.good45.values & (rc.Ks < KSMAX).values)]:
        need = need & np.isfinite(y.values); xs, ys = [], []
        if len(rc) < 200: continue
        for a in np.arange(np.nanpercentile(rc.x, 1), np.nanpercentile(rc.x, 99), BW):
            mm = ((rc.x >= a) & (rc.x < a + BW)).values
            if (mm & need).sum() >= 20 and (mm & need).sum() / max(mm.sum(), 1) > (0.9 if name == "J-H" else 0.2):
                xs.append(np.median(rc.x[mm & need])); ys.append(np.median(y[mm & need]))
        if len(xs) < 4 or np.ptp(xs) < 0.2: continue
        xs, ys = np.array(xs), np.array(ys); pp, cov = np.polyfit(xs, ys, 1, cov=True)
        out[name] = (pp[0], np.sqrt(cov[0, 0]), xs.min(), xs.max())
        if tag.startswith("TILE"): print(f"BIN {TAG} {tag} {name} " + " ".join("%.4f:%.4f" % t for t in zip(xs, ys)))
    if "H-[4.5]" in out:
        q, qe, x0, x1 = out["H-[4.5]"]
        jh = out.get("J-H", (np.nan,)*4)[0]; ks = out.get("Ks-[4.5]", (np.nan,)*4)[0]
        print(f"RES {TAG} {tag} n={len(rc)} r45={1/q:.4f} r45err={qe/q**2:.4f} jh={jh:.4f} ks45={ks/q:.4f} hk={x0:.2f}-{x1:.2f}")
def h0_clump(h0):
    """H0 clump peak: log-count residual from a quadratic over 10-14; returns (peak, prominence dex)."""
    hb = np.arange(9.0, 15.6, 0.1); hh, _ = np.histogram(h0, bins=hb); xc = hb[:-1] + 0.05
    if hh.sum() < 500: return np.nan, 0.0
    lg = np.log10(hh + 1); r = lg - np.polyval(np.polyfit(xc, lg, 2), xc); sm = np.convolve(r, np.ones(3)/3, "same")
    w = (xc > 10.5) & (xc < 13.8); i = np.where(w)[0][np.argmax(sm[w])]
    return xc[i], sm[i]
JWN, HW = 0.12, 0.5
def select(df, gmask, jb, gall):
    h_, _ = np.histogram(df.jk0[gmask], bins=jb); jp = jb[np.argmax(np.convolve(h_, np.ones(3)/3, "same"))] + 0.01
    wide = gmask & (np.abs(df.jk0 - jp) < JW).values
    nar = gmask & (np.abs(df.jk0 - jp) < JWN).values
    hpk, prom = h0_clump(df.h0[gall & (np.abs(df.jk0 - jp) < JWN).values])
    clump = nar & (np.abs(df.h0 - hpk) < HW).values if prom > 0.08 else nar
    spbox = nar & ((df.h0 > hpk - DLO) & (df.h0 < min(hpk + DHI, 14.3))).values
    return jp, hpk, prom, wide, clump, spbox
for law, L in LAWS.items():
    ak = (s.x - HK0) / (L["ah"] - 1)
    s["jk0"] = (s.J - s.Ks) - (L["aj"] - 1)*ak; s["h0"] = s.H - L["ah"]*ak
    hist(f"DCMD_{law}", s.jk0, s.h0, (-0.5, 2.0), (6.0, 17.0), 110)
    g = ((s.h0 > H0_LO) & (s.h0 < H0_HI)).values
    jb = np.arange(JK0_LO, JK0_HI, 0.02)
    print(f"JHIST {TAG} {law} " + " ".join(str(int(v)) for v in np.histogram(s.jk0[g], bins=np.arange(-0.2, 1.6, 0.02))[0]))
    jp, hpk, prom, wide, clump, spbox = select(s, g, jb, np.ones(len(s), bool))
    print(f"BOX {TAG} {law} jkpk={jp:.3f} jw={JWN} h0={hpk-HW if prom>0.08 else H0_LO:.2f}-{hpk+HW if prom>0.08 else H0_HI:.2f} prom={prom:.3f}")
    print(f"H0HIST {TAG} {law} " + " ".join(str(int(v)) for v in np.histogram(s.h0[(np.abs(s.jk0 - jp) < JWN).values], bins=np.arange(9.0, 15.6, 0.1))[0]))
    hist(f"CMD_RC_{law}", s.x[clump], s.Ks[clump], (0.0, 2.5), (9.0, 18.0), 120)
    hist(f"DCMD_RC_{law}", s.jk0[clump], s.h0[clump], (-0.5, 2.0), (6.0, 17.0), 110)
    print(f"SPBOX {TAG} {law} h0={hpk-DLO:.2f}-{min(hpk+DHI, 14.3):.2f}")
    hist(f"CMD_SP_{law}", s.x[spbox], s.Ks[spbox], (0.0, 2.5), (9.0, 18.0), 120)
    fit_all(s[wide], f"TILE_{law}_wide"); fit_all(s[clump], f"TILE_{law}_clump"); fit_all(s[spbox], f"TILE_{law}_spbox")
    for sp in np.unique(s.subpix):
        m = (s.subpix == sp).values & g
        if m.sum() < 2000: continue
        lp, lh, lpr, _, cl, spb = select(s, m, jb, (s.subpix == sp).values)
        th, ph = hp.pix2ang(SUBNSIDE, int(sp), nest=True); cc = SkyCoord(ra=np.degrees(ph)*u.deg, dec=(90-np.degrees(th))*u.deg).galactic
        fit_all(s[spb], f"SUBSP_{law}_{cc.l.wrap_at(180*u.deg).deg:.2f}_{cc.b.deg:.2f}_jk{lp:.2f}_h{lh:.2f}_p{lpr:.2f}")
        fit_all(s[cl], f"SUB_{law}_{cc.l.wrap_at(180*u.deg).deg:.2f}_{cc.b.deg:.2f}_jk{lp:.2f}_h{lh:.2f}_p{lpr:.2f}")
