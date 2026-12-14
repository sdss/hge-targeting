"""Smoothed l-b map of red clump colour-excess ratios from the 0.75-deg tile grid.
R45 = E(H-Ks)/E(H-[4.5])  (synthpop H0 box, Ks<14.5; grid/g_*.txt)
RJH = E(J-H)/E(H-Ks)      (J-free H0 box, H-Ks>=0.6; jgrid/j_*.txt)
Per tile: mean of the Zasowski- and Nishiyama-dereddened selections; error = max(stat, |zas-nish|/2).
Per b row: outlier-clipped, inverse-variance Gaussian smoothing in l; gaps filled from the kernel or the row median.
RJH is in HIC's own J/H/Ks system (VIRAC2/GPS). RJH_2M is the same ratio converted to the 2MASS system, for
comparison with literature laws: on the same stars the 2MASS E(J-H)/E(H-Ks) slope is HIC_TO_2MASS times the HIC one
(median of 9 plane tiles, cross-binned so shared noise cannot bias it; the tile scatter is taken as its error).
"""
import glob, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SIG_L = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0          # deg, Gaussian sigma along l
LS, BS = np.arange(-64, 65, 2.0), (-1.0, 0.0, 1.0)
HIC_TO_2MASS, HIC_TO_2MASS_ERR = 0.919, 0.029
OR, VI, GR = "#f47230", "#6a4ce2", "#8a8a8a"

def parse(pattern, tag, val, err, rng, minrng, maxerr, sels):
    out = {}
    for f in glob.glob(pattern):
        for w in (l.split() for l in open(f)):
            if not w or w[0] != tag: continue
            key, kv = sels(w)
            if key is None: continue
            kv = dict(t.split("=") for t in kv); a, b = map(float, kv[rng].split("-"))
            if b - a >= minrng and float(kv[err]) < maxerr:
                out.setdefault((float(w[1]), float(w[2])), {})[key] = (float(kv[val]), float(kv[err]))
    return out
r45 = parse("grid/g_*.txt", "RES", "r45", "r45err", "hk", 0.6, 0.02,
            lambda w: ((w[4].split("_")[1], w[5:]) if w[4].startswith("TILE") and w[4].endswith("_spbox") else (None, None)))
rjh = parse("jgrid/j_*.txt", "JHRES", "jh", "err", "hk", 0.5, 0.03,
            lambda w: ((w[4], w[7:]) if w[5] == "jfree" and w[6] == "med" else (None, None)))

def combine(d):
    v = {}
    for k, laws in d.items():
        x = [laws[L][0] for L in ("zas", "nish") if L in laws]; e = [laws[L][1] for L in ("zas", "nish") if L in laws]
        sys_ = abs(x[0] - x[1]) / 2 if len(x) == 2 else 0.0
        v[k] = (np.mean(x), max(np.max(e), sys_), len(x))
    return v
T = {"R45": combine(r45), "RJH": combine(rjh)}

def smooth_row(vals, b, sig):
    """vals: {l: (v, e)} for one b row. Returns smoothed value, error, local intrinsic scatter, flag arrays on LS."""
    l = np.array(sorted(vals)); v = np.array([vals[x][0] for x in l]); e = np.array([vals[x][1] for x in l])
    keep = np.ones(len(l), bool)                                  # clip vs running median (+-3 tiles)
    for i in range(len(l)):
        m = np.abs(l - l[i]) <= 6; med = np.median(v[m]); mad = 1.4826*np.median(np.abs(v[m] - med)) + 1e-3
        keep[i] = abs(v[i] - med) < 4*max(mad, e[i])
    sint = 1.4826*np.median(np.abs(np.diff(v[keep]))) / np.sqrt(2)  # tile-to-tile scatter (stat + real)
    sint = np.sqrt(max(sint**2 - np.median(e[keep])**2, 0))      # excess over quoted errors
    w0 = 1 / (e**2 + sint**2); w0[~keep] = 0
    S, SE, F = np.full(len(LS), np.nan), np.full(len(LS), np.nan), np.zeros(len(LS), int)
    for j, x in enumerate(LS):
        k = np.exp(-0.5*((l - x)/sig)**2) * w0
        if k.sum() > 0 and np.exp(-0.5*((l[keep] - x)/sig)**2).sum() > 0.6:   # at least ~one tile's worth of kernel
            S[j] = np.sum(k*v) / k.sum(); SE[j] = np.sqrt(np.sum(k**2 * (e**2 + sint**2))) / k.sum()
            F[j] = 1 if x in vals and keep[list(l).index(x)] else 2  # 1 measured, 2 interpolated
        elif np.exp(-0.5*((l[keep] - x)/(3*sig))**2).sum() > 0.6:              # wide-kernel fill (3 sigma)
            k = np.exp(-0.5*((l - x)/(3*sig))**2) * w0
            S[j] = np.sum(k*v) / k.sum(); SE[j] = np.hypot(np.sqrt(np.sum(k**2 * (e**2 + sint**2))) / k.sum(), sint); F[j] = 3
        else:
            S[j] = np.median(v[keep]); SE[j] = 1.4826*np.median(np.abs(v[keep] - S[j])); F[j] = 4   # row median
    return S, SE, F, sint, l, v, e, keep

out = {}; info = {}
for q in ("R45", "RJH"):
    for b in BS:
        row = {k[0]: T[q][k][:2] for k in T[q] if k[1] == b}
        out[q, b] = smooth_row(row, b, SIG_L)
        S, SE, F, sint, l, v, e, keep = out[q, b]
        res = (v[keep] - np.interp(l[keep], LS, S)) / np.sqrt(e[keep]**2 + sint**2)
        print(f"{q} b={b:+.0f}: tiles {len(l)} (clipped {np.sum(~keep)})  intrinsic tile scatter {sint:.4f}  "
              f"median stat err {np.median(e):.4f}  smoothed range {np.nanmin(S):.3f}-{np.nanmax(S):.3f}  "
              f"norm-resid rms {np.std(res):.2f}  flags meas/interp/wide/rowmed {np.sum(F==1)}/{np.sum(F==2)}/{np.sum(F==3)}/{np.sum(F==4)}")

with open("ratio_map/ratio_map.csv", "w") as fo:
    fo.write("# Red clump colour-excess ratio map (HIC v1, 0.75-deg tiles, smoothed in l with Gaussian sigma=%.1f deg)\n" % SIG_L)
    fo.write("# R45=E(H-Ks)/E(H-[4.5]) (GLIMPSE), RJH=E(J-H)/E(H-Ks). flag: 1 measured tile, 2 interpolated (sigma_l), 3 wide-kernel fill (3 sigma_l), 4 row median\n")
    fo.write("# RJH is in the HIC (VIRAC2/GPS) photometric system; RJH_2M = RJH x %.3f (+-%.3f, added to the error) in the 2MASS system, flags as RJH\n" % (HIC_TO_2MASS, HIC_TO_2MASS_ERR))
    fo.write("# valid |b|<=1 deg (clamped beyond), |l|<=62\n")
    fo.write("l,b,R45,R45_err,R45_flag,R45_tile,R45_tile_err,RJH,RJH_err,RJH_flag,RJH_tile,RJH_tile_err,RJH_2M,RJH_2M_err,RJH_2M_tile,RJH_2M_tile_err\n")
    for b in BS:
        for j, x in enumerate(LS):
            cols = [f"{x:.0f}", f"{b:.0f}"]
            for q in ("R45", "RJH"):
                S, SE, F = out[q, b][:3]; t = T[q].get((x, b), (np.nan, np.nan))
                cols += [f"{S[j]:.4f}", f"{SE[j]:.4f}", str(F[j]), f"{t[0]:.4f}", f"{t[1]:.4f}"]
            S, SE = out["RJH", b][:2]; t = T["RJH"].get((x, b), (np.nan, np.nan))
            for v, e in ((S[j], SE[j]), t[:2]):
                cols += [f"{v*HIC_TO_2MASS:.4f}", f"{np.hypot(e*HIC_TO_2MASS, v*HIC_TO_2MASS_ERR):.4f}"]
            fo.write(",".join(cols) + "\n")

# --- figure: per-row tiles + smooth curve for both ratios
fig, ax = plt.subplots(3, 2, figsize=(15, 9), sharex=True)
for c, (q, lab, yl, col) in enumerate([("R45", "E(H−Ks)/E(H−[4.5])", (0.44, 0.60), OR), ("RJH", "E(J−H)/E(H−Ks)", (1.85, 2.30), VI)]):
    for r, b in enumerate((1.0, 0.0, -1.0)):
        a = ax[r, c]; S, SE, F, sint, l, v, e, keep = out[q, b]
        a.errorbar(l[keep], v[keep], e[keep], fmt="o", ms=3, color=GR, capsize=0, lw=0.6, label="tile")
        a.plot(l[~keep], v[~keep], "x", color="#c33", ms=5, label="clipped")
        a.fill_between(LS, S - SE, S + SE, color=col, alpha=0.25, lw=0)
        a.plot(LS, S, "-", color=col, lw=1.6, label=f"smoothed (σ_l={SIG_L:g}°)")
        fill = F >= 2; a.plot(LS[fill], S[fill], "o", mfc="white", mec=col, ms=4, label="filled")
        a.set_ylim(*yl); a.grid(color="#e7e7e7", lw=0.5); a.set_title(f"{lab}   b = {b:+.0f}°   (excess tile scatter {sint:.3f})", loc="left", fontsize=9)
        if c == 0: a.set_ylabel("ratio")
    ax[0, c].legend(frameon=False, fontsize=7, ncol=4, loc="upper right")
for a in ax[-1]: a.set_xlim(66, -66); a.set_xlabel("l (deg)")
fig.tight_layout(); fig.savefig("ratio_map/ratio_map_rows.png", dpi=110); plt.close(fig)

# --- figure: 2-D image of the smoothed map (bilinear in b between rows)
bb = np.linspace(-1, 1, 41); fig, ax = plt.subplots(2, 1, figsize=(14, 4.6), sharex=True)
for a, q, lab, cm in [(ax[0], "R45", "E(H−Ks)/E(H−[4.5])", "Oranges"), (ax[1], "RJH", "E(J−H)/E(H−Ks)", "Purples")]:
    G = np.array([out[q, b][0] for b in BS]); img = np.array([[np.interp(y, BS, G[:, j]) for j in range(len(LS))] for y in bb])
    im = a.imshow(img, origin="lower", aspect="auto", extent=(LS[0]-1, LS[-1]+1, -1.025, 1.025), cmap=cm)
    a.set_xlim(66, -66); a.set_ylabel("b (deg)"); a.set_title(lab + " (smoothed)", loc="left", fontsize=10)
    fig.colorbar(im, ax=a, pad=0.01, fraction=0.025)
ax[-1].set_xlabel("l (deg)"); fig.tight_layout(); fig.savefig("ratio_map/ratio_map_2d.png", dpi=110); plt.close(fig)
