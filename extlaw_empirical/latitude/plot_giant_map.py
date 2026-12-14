"""All-sky maps of E(J-H)/E(H-Ks) and E(H-Ks)/E(H-W2) from giant_map.py pickles (nside 8, falling back to nside 4).
Input: giant_map.py runs with INSTR=sky NSIDE=8 MINN=300 and NSIDE=4 MINN=300, in ./giantmap/."""
import pickle, numpy as np, healpy as hp, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Polygon
A = pickle.load(open("giantmap/giant_map_sky_n8.pkl", "rb")); B = pickle.load(open("giantmap/giant_map_sky_n4.pkl", "rb"))
Q = {"NIR": ("E(J−H) / E(H−Ks)", 1.93, 0.30, 0.12), "H_Ks": ("E(H−Ks) / E(H−W2)", 0.50, 0.06, 0.025)}
cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#e4e4e4", "#f47230"])
def cells(q):
    """(nside, pix, value, err, z90) for reliable fits; nside-8 first, nside-4 where no nside-8 child is reliable;
    plus 'thin' cells (giants present, no reliable fit)."""
    good, thin, covered = [], [], set()
    for p, d in A["res"].items():
        r = d["r"]
        if r and r[q][1] < Q[q][3]: good.append((8, p, *r[q], d["z90"])); covered.add(p // 4)
    for p, d in B["res"].items():
        r = d["r"]
        if p in covered: continue
        if r and r[q][1] < Q[q][3]: good.append((4, p, *r[q], d["z90"]))
        else: thin.append((4, p))
    return good, thin
def poly(ax, nside, p, **kw):
    v = hp.boundaries(nside, p, step=4)
    lon, lat = hp.vec2ang(v.T, lonlat=True); lon = (lon + 180) % 360 - 180
    shifts = [0]
    if np.ptp(lon) > 180: lon = np.where(lon < 0, lon + 360, lon); shifts = [0, -360]   # straddles l=180: draw both sides
    for sh in shifts:
        pg = Polygon(np.c_[-np.radians(lon + sh), np.radians(lat)], closed=True, **kw); ax.add_patch(pg); pg.set_clip_path(ax.patch)
fig = plt.figure(figsize=(12, 11))
for i, q in enumerate(Q):
    lab, c0, hw, emax = Q[q]; norm = Normalize(c0 - hw, c0 + hw)
    ax = fig.add_subplot(2, 1, i + 1, projection="mollweide")
    good, thin = cells(q)
    for ns, p in thin: poly(ax, ns, p, fc="#bdbdbd", ec="white", lw=0.3)
    for ns, p, v, e, z90 in good: poly(ax, ns, p, fc=cmap(norm(v)), ec="white", lw=0.3)
    ax.set_xticks(np.radians([-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]))
    ax.set_xticklabels(["150", "120", "90", "60", "30", "0", "330", "300", "270", "240", "210"], fontsize=7, color="#555")
    ax.tick_params(axis="y", labelsize=7, colors="#555"); ax.grid(color="#d0d0d0", lw=0.4)
    ax.set_title(f"{lab}   \ncoloured: fit error < {emax}   grey: giants present, too little dust to fit   white: no giants", fontsize=10, loc="left")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); cb = fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.02); cb.ax.tick_params(labelsize=8)
    # text summary
    g = np.array([(ns, v, e, z90) for ns, p, v, e, z90 in good]); bb = np.array([abs(hp.pix2ang(ns, p, lonlat=True)[1]) for ns, p, *_ in good])
    print(f"{q}: reliable cells {len(good)} (nside8 {np.sum(g[:,0]==8)}, nside4 {np.sum(g[:,0]==4)}), thin {len(thin)}")
    for lo, hi in [(0, 5), (5, 10), (10, 20), (20, 30), (30, 90)]:
        m = (bb >= lo) & (bb < hi)
        if m.sum(): print(f"   |b| {lo:2d}-{hi:2d}: cells {m.sum():3d}  median {np.median(g[m,1]):.3f}  16-84% {np.percentile(g[m,1],16):.3f}-{np.percentile(g[m,1],84):.3f}  median err {np.median(g[m,2]):.3f}  median z90 {np.median(g[m,3]):.2f}")
fig.suptitle("Extinction-law ratios from APOGEE/Astra giants (Galactic Mollweide, l = 0 at centre, increasing left)", fontsize=11)
fig.subplots_adjust(left=0.03, right=0.95, top=0.92, bottom=0.03, hspace=0.18); fig.savefig("giantmap/giant_ratio_sky.png", dpi=120)
# print the reliable high-latitude cells individually
print("\nreliable cells with |b| >= 10:")
for q in Q:
    good, _ = cells(q)
    for ns, p, v, e, z90 in sorted(good, key=lambda t: -abs(hp.pix2ang(t[0], t[1], lonlat=True)[1])):
        lc, bc = hp.pix2ang(ns, p, lonlat=True)
        if abs(bc) >= 10: print(f"  {q:5s} l={lc:6.1f} b={bc:+6.1f} ns{ns}  {v:.3f}±{e:.3f}  z90={z90:.2f}")
