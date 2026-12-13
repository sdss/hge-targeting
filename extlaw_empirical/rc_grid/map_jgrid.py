"""E(J-H)/E(H-Ks) over the grid: self-consistent (J-Ks)0 window (jkit), J-free H0 box (jfree), input-law window (jkwin)."""
import glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OR, VI, INK = "#f47230", "#6a4ce2", "#111111"
R, IT = [], {}
for f in glob.glob("jgrid/j_*.txt"):
    for w in (l.split() for l in open(f)):
        if not w: continue
        if w[0] == "JHRES":
            kv = dict(t.split("=") for t in w[7:]); hk0, hk1 = map(float, kv["hk"].split("-"))
            R.append(dict(l=float(w[1]), b=float(w[2]), law=w[4], sel=w[5], est=w[6], n=int(kv["n"]), r=float(kv["jh"]),
                          re=float(kv["err"]), hk0=hk0, hk1=hk1))
        elif w[0] == "JHIT":
            v = [float(t) for t in w[5:] if "=" not in t]; IT[(float(w[1]), float(w[2]), w[4])] = v
ok = lambda d: d["hk1"] - d["hk0"] >= 0.5 and d["re"] < 0.03
def get(sel, law, est="med"):
    return {(d["l"], d["b"]): d for d in R if d["sel"] == sel and d["law"] == law and d["est"] == est}
J = {(s, L): get(s, L) for s in ("jkit", "jfree", "jkwin") for L in ("zas", "nish")}
print("tiles with jkit zas/nish:", len(J["jkit", "zas"]), len(J["jkit", "nish"]))
conv = [k for k, v in IT.items() if len(v) >= 2 and abs(v[-1] - v[-2]) < 0.002]
print(f"converged iterations: {len(conv)}/{len(IT)}")
# law-independence and region medians
def region(f):
    keys = [k for k in J["jkit", "zas"] if f(abs(k[0]))]
    out = {}
    for s in ("jkit", "jfree", "jkwin"):
        for L in ("zas", "nish"):
            v = [J[s, L][k]["r"] for k in keys if k in J[s, L] and ok(J[s, L][k])]
            out[s, L] = (np.median(v), *np.percentile(v, [16, 84]), len(v)) if v else (np.nan,)*4
    return out
for name, f in [("bulge |l|<=8", lambda a: a <= 8), ("inner 10-30", lambda a: 10 <= a <= 30), ("outer 32-64", lambda a: a >= 32), ("all", lambda a: True)]:
    o = region(f)
    print(name, " ".join(f"{s}_{L}={o[s,L][0]:.3f}[{o[s,L][1]:.3f},{o[s,L][2]:.3f}]n{o[s,L][3]}" for s in ("jkit", "jfree", "jkwin") for L in ("zas", "nish")))
for s in ("jkit", "jfree", "jkwin"):
    dd = [J[s, "zas"][k]["r"] - J[s, "nish"][k]["r"] for k in J[s, "zas"] if k in J[s, "nish"] and ok(J[s, "zas"][k]) and ok(J[s, "nish"][k])]
    if not dd: continue
    print(f"{s}: median zas-nish = {np.median(dd):+.3f}  |dev| median {np.median(np.abs(dd)):.3f}  n={len(dd)}")
dd = [J["jkit", "zas"][k]["r"] - J["jfree", "zas"][k]["r"] for k in J["jkit", "zas"] if k in J["jfree", "zas"] and ok(J["jkit", "zas"][k]) and ok(J["jfree", "zas"][k])]
if dd: print(f"jkit - jfree (zas): median {np.median(dd):+.3f}  16-84 {np.percentile(dd,16):+.3f} {np.percentile(dd,84):+.3f}  n={len(dd)}")
# --- plot: per b row, jkit both laws (filled), jfree zas (grey), jkwin (thin, faded) for contrast
fig, ax = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
for a, b in zip(ax, (1.0, 0.0, -1.0)):
    for s, L, c, m, off, lab, kw in [("jkwin", "zas", OR, "o", -0.3, "Zasowski window (input-law)", dict(alpha=0.25, lw=0.6)),
                                     ("jkwin", "nish", VI, "s", 0.3, "Nishiyama window (input-law)", dict(alpha=0.25, lw=0.6)),
                                     ("jfree", "zas", "#8a8a8a", "D", 0.0, "J-free H₀ box (H−Ks ≥ 0.6)", dict(alpha=0.7, lw=0.6)),
                                     ("jkit", "zas", OR, "o", -0.3, "self-consistent, from Zasowski", dict(lw=1.2)),
                                     ("jkit", "nish", VI, "s", 0.3, "self-consistent, from Nishiyama", dict(lw=1.2))]:
        rr = sorted([d for k, d in J[s, L].items() if k[1] == b and ok(d)], key=lambda d: d["l"])
        a.errorbar([d["l"]+off for d in rr], [d["r"] for d in rr], [d["re"] for d in rr], fmt=m+"-", color=c, ms=3.5, capsize=0, label=lab, **kw)
    a.axhline(1.98, color=OR, ls=":", lw=1); a.axhline(1.77, color=VI, ls=":", lw=1)
    a.set_ylim(1.6, 2.35); a.set_ylabel("E(J−H)/E(H−Ks)"); a.grid(color="#e7e7e7", lw=0.5); a.set_title(f"b = {b:+.0f}°", loc="left", fontsize=10)
ax[0].text(65, 1.99, "Zasowski input 1.98", fontsize=8, color=OR); ax[0].text(65, 1.78, "Nishiyama input 1.77", fontsize=8, color=VI)
ax[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper right"); ax[-1].set_xlim(66, -66); ax[-1].set_xlabel("l (deg)")
fig.suptitle("Red clump E(J−H)/E(H−Ks) per 0.75° tile (H−Ks range ≥ 0.5, err < 0.03)", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig("jgrid/jh_vs_l.png", dpi=110); plt.close(fig)
with open("jgrid/jh_tiles.txt", "w") as fo:
    fo.write("#  l    b  jkit_zas  err  jkit_nish  err  jfree_zas  err  jkwin_zas jkwin_nish  hk_jkit_zas  conv_zas conv_nish\n")
    for l in np.arange(-64, 65, 2.0):
        for b in (-1.0, 0.0, 1.0):
            k = (l, b); g = lambda s, L, f="r": J[s, L][k][f] if k in J[s, L] else np.nan
            if k not in J["jkit", "zas"]: continue
            cv = lambda L: int(k + (L,) in IT and len(IT[k + (L,)]) >= 2 and abs(IT[k + (L,)][-1] - IT[k + (L,)][-2]) < 0.002)
            z = J["jkit", "zas"][k]
            fo.write(f"{l:5.0f} {b:4.0f}  {g('jkit','zas'):.3f} {g('jkit','zas','re'):.3f}  {g('jkit','nish'):.3f} {g('jkit','nish','re'):.3f}  "
                     f"{g('jfree','zas'):.3f} {g('jfree','zas','re'):.3f}  {g('jkwin','zas'):.3f} {g('jkwin','nish'):.3f}  {z['hk0']:.2f}-{z['hk1']:.2f}  {cv('zas')} {cv('nish')}\n")
