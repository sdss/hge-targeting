import glob, re, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
OR, VI, INK = "#f47230", "#6a4ce2", "#111111"
T, S = [], []
for f in glob.glob("grid/g_*.txt"):
    for w in (l.split() for l in open(f)):
        if not w or w[0] != "RES": continue
        kv = dict(t.split("=") for t in w[5:]); hk0, hk1 = map(float, kv["hk"].split("-"))
        rec = dict(n=int(kv["n"]), r=float(kv["r45"]), re=float(kv["r45err"]), jh=float(kv["jh"]), hk0=hk0, hk1=hk1)
        if w[4].startswith("TILE"):
            _, law, kind = w[4].split("_"); T.append(dict(l=float(w[1]), b=float(w[2]), law=law, kind=kind, **rec))
        elif w[4].startswith("SUBSP"):
            p = w[4].split("_"); S.append(dict(law=p[1], l=float(p[2]), b=float(p[3]), prom=float(p[6][1:]), **rec))
print(f"tiles: {len(T)}  subpix: {len(S)}")
ok = lambda d: (d["hk1"] - d["hk0"] >= 0.6) and (d["re"] < 0.02)
# --- 1. ratio vs l per b row
fig, ax = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
for a, b in zip(ax, (1.0, 0.0, -1.0)):
    for law, c, m, off in [("zas", OR, "o", -0.3), ("nish", VI, "s", 0.3)]:
        rr = sorted([t for t in T if t["law"] == law and t["kind"] == "spbox" and t["b"] == b and ok(t)], key=lambda t: t["l"])
        bad = [t for t in T if t["law"] == law and t["kind"] == "spbox" and t["b"] == b and not ok(t)]
        a.errorbar([t["l"]+off for t in rr], [t["r"] for t in rr], [t["re"] for t in rr], fmt=m+"-", color=c, ms=4, lw=0.8, capsize=0,
                   label=("Zasowski" if law == "zas" else "Nishiyama") + " dereddening")
        a.plot([t["l"]+off for t in bad], [t["r"] for t in bad], m, mfc="none", color=c, ms=4, alpha=0.5)
    a.axhline(0.50, color="#999", ls="--", lw=1); a.axhline(1/1.94, color="#bbb", ls=":", lw=1)
    a.set_ylim(0.42, 0.62); a.set_ylabel("E(H−Ks)/E(H−[4.5])"); a.grid(color="#e7e7e7", lw=0.5)
    a.set_title(f"b = {b:+.0f}°", loc="left", fontsize=10)
ax[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper right"); ax[-1].set_xlim(66, -66); ax[-1].set_xlabel("l (deg)")
ax[0].text(65, 0.503, "APOGEE 0.50", fontsize=8, color="#777"); ax[0].text(65, 0.518, "Zasowski inner 0.515", fontsize=8, color="#999")
fig.suptitle("Red clump E(H−Ks)/E(H−[4.5]) per 0.75° tile (synthpop H₀ box; open = H−Ks range < 0.6 or err > 0.02)", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig("grid/grid_ratio_vs_l.png", dpi=110); plt.close(fig)
# --- 2. sub-pixel map
fig, ax = plt.subplots(2, 1, figsize=(16, 6.0), sharex=True)
for a, law in zip(ax, ("zas", "nish")):
    ss = [s for s in S if s["law"] == law and ok(s) and s["n"] >= 800]
    sc = a.scatter([s["l"] for s in ss], [s["b"] for s in ss], c=[s["r"] for s in ss], s=60, marker="s", cmap="RdBu_r", norm=TwoSlopeNorm(0.50, 0.44, 0.58), edgecolors="none")
    a.set_ylim(-1.6, 1.6); a.set_ylabel("b (deg)"); a.set_title(("Zasowski" if law == "zas" else "Nishiyama") + f" dereddening: {len(ss)} sub-pixels (~0.46°)", loc="left", fontsize=10)
    fig.colorbar(sc, ax=a, pad=0.01, fraction=0.02).set_label("E(H−Ks)/E(H−[4.5])")
ax[-1].set_xlim(66, -66); ax[-1].set_xlabel("l (deg)")
fig.tight_layout(); fig.savefig("grid/grid_map.png", dpi=110); plt.close(fig)
# --- table
with open("grid/grid_tiles.txt", "w") as fo:
    fo.write("#  l    b   r45_zas  err   r45_nish  err   n_zas  hk_zas      jh_zas jh_nish\n")
    for l in np.arange(-64, 65, 2.0):
        for b in (-1.0, 0.0, 1.0):
            z = [t for t in T if t["l"] == l and t["b"] == b and t["kind"] == "spbox" and t["law"] == "zas"]; n_ = [t for t in T if t["l"] == l and t["b"] == b and t["kind"] == "spbox" and t["law"] == "nish"]
            if z and n_: z, n_ = z[0], n_[0]; fo.write(f"{l:5.0f} {b:4.0f}   {z['r']:.3f} {z['re']:.3f}   {n_['r']:.3f} {n_['re']:.3f}  {z['n']:7d}  {z['hk0']:.2f}-{z['hk1']:.2f}   {z['jh']:.3f} {n_['jh']:.3f}\n")
