"""Sky / plane maps from giant_map.py KNN runs: value at each nside-32 centre from its 400 nearest giants where
reliable, else from 1000. Resolution = radius holding those giants (shown in its own panel).
Input: giant_map.py runs with INSTR=3d KNN=400 and KNN=1000, in ./giantmap/."""
import pickle, numpy as np, healpy as hp, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
K = [400, 1000]; R = {k: pickle.load(open(f"giantmap/giant_knn_3d_k{k}.pkl", "rb")) for k in K}
NC = 32; npix = hp.nside2npix(NC)
Q = {"NIR": ("E(J−H) / E(H−Ks)", 1.93, 0.30, 0.12), "H_Ks": ("E(H−Ks) / E(H−W2)", 0.50, 0.06, 0.025)}
cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#e4e4e4", "#f47230"])
def build(q):
    val = np.full(npix, np.nan); err = val.copy(); rad = val.copy(); has = np.zeros(npix, bool)
    for k in K:
        for p, d in R[k]["res"].items():
            has[p] = True
            if np.isnan(val[p]) and d["r"] and d["r"][q][1] < Q[q][3]: val[p], err[p], rad[p] = d["r"][q][0], d["r"][q][1], d["rad"]
    return val, err, rad, has
B = {q: build(q) for q in Q}
LON = np.linspace(-180, 180, 1441); LAT = np.linspace(-90, 90, 721)
LC, BC = np.meshgrid(0.5*(LON[1:]+LON[:-1]), 0.5*(LAT[1:]+LAT[:-1])); PG = hp.ang2pix(NC, LC, BC, lonlat=True)
def rgba(val, has, norm, cm=cmap):
    img = np.ones(PG.shape + (4,)); v = val[PG]; h = has[PG]
    img[h & ~np.isfinite(v)] = (0.74, 0.74, 0.74, 1); m = np.isfinite(v); img[m] = cm(norm(v[m])); return img
def sky(ax):
    ax.set_xticks(np.radians([-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]))
    ax.set_xticklabels(["150", "120", "90", "60", "30", "0", "330", "300", "270", "240", "210"], fontsize=7, color="#555")
    ax.tick_params(axis="y", labelsize=7, colors="#555"); ax.grid(color="#c8c8c8", lw=0.4)
X, Y = -np.radians(LON[::-1]), np.radians(LAT)
fig = plt.figure(figsize=(12, 15.5))
radcm = LinearSegmentedColormap.from_list("seq", ["#dbe9fb", "#257de0", "#0b2f5c"])
panels = [(q, *Q[q][:3]) for q in Q] + [("rad", "Resolution: radius holding the giants used (deg), for E(J−H)/E(H−Ks)", 4.5, 3.5)]
for i, (q, lab, c0, hw) in enumerate(panels):
    ax = fig.add_subplot(3, 1, i + 1, projection="mollweide"); norm = Normalize(c0 - hw, c0 + hw)
    if q == "rad": val, _, rad, has = B["NIR"]; img = rgba(rad, has, norm, radcm); cm = radcm
    else: val, err, rad, has = B[q]; img = rgba(val, has, norm); cm = cmap
    ax.pcolormesh(X, Y, img[:, ::-1], shading="flat", rasterized=True); sky(ax)
    ax.set_title(lab + ("" if q == "rad" else f"\ncoloured: fit error < {Q[q][3]}   grey: giants present, too little dust   white: too few giants"), fontsize=10, loc="left")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), ax=ax, fraction=0.02, pad=0.02); cb.ax.tick_params(labelsize=8)
fig.suptitle("Extinction-law ratios from APOGEE/Astra giants: nearest 400 (or 1000) giants per 1.8° grid point", fontsize=11)
fig.subplots_adjust(left=0.03, right=0.95, top=0.94, bottom=0.03, hspace=0.22); fig.savefig("giantmap/giant_ratio_sky_knn.png", dpi=120); plt.close(fig)
fig, axs = plt.subplots(3, 1, figsize=(16, 10.5))
for ax, (q, lab, c0, hw) in zip(axs, panels):
    norm = Normalize(c0 - hw, c0 + hw)
    if q == "rad": val, _, rad, has = B["NIR"]; img = rgba(rad, has, norm, radcm); cm = radcm
    else: val, err, rad, has = B[q]; img = rgba(val, has, norm); cm = cmap
    sel = np.abs(BC[:, 0]) < 25
    ax.imshow(img[sel][:, ::-1], origin="lower", extent=(180, -180, -25, 25), aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(-180, 181, 30)); ax.set_xticklabels([f"{x % 360}" for x in np.arange(-180, 181, 30)]); ax.set_xlim(180, -180)
    ax.set_ylabel("b (deg)"); ax.grid(color="#c8c8c8", lw=0.4); ax.set_title(lab + ("" if q == "rad" else "   (grey: too little dust; white: too few giants)"), fontsize=10, loc="left")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), ax=ax, fraction=0.02, pad=0.01); cb.ax.tick_params(labelsize=8)
axs[-1].set_xlabel("l (deg)"); fig.tight_layout(); fig.savefig("giantmap/giant_ratio_plane_knn.png", dpi=120); plt.close(fig)
for q in Q:
    val, err, rad, has = B[q]; m = np.isfinite(val); _, bb = hp.pix2ang(NC, np.where(m)[0], lonlat=True)
    print(f"{q}: reliable centres {m.sum()} of {has.sum()} with giants; resolution radius pct 10/50/90 {np.percentile(rad[m], [10, 50, 90]).round(2)}")
    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 90)]:
        s = (np.abs(bb) >= lo) & (np.abs(bb) < hi)
        if s.sum(): print(f"   |b| {lo:2d}-{hi:2d}: n={s.sum():4d} median {np.median(val[m][s]):.3f} 16-84% {np.percentile(val[m][s],16):.3f}-{np.percentile(val[m][s],84):.3f}  median err {np.median(err[m][s]):.3f}  median radius {np.median(rad[m][s]):.1f}")
