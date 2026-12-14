import pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = pickle.load(open("latgiants/lat_giants_rows.pkl", "rb"))
C = {"inner |l|<30": "#257de0", "|l| 30-90": "#f47230", "outer |l|>=90": "#00b894", "all l": "#191919"}
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=[1.25, 1.25, 0.8]))
for reg, col in C.items():
    for side, ls, mk, off in (("N", "-", "o", 0.03), ("S", "--", "s", -0.03), ("NS", "-", "D", 0.0)):
        if (reg == "all l") != (side == "NS"): continue
        rr = sorted([r for r in R if r["reg"] == reg and r["side"] == side and r["xr"][1] >= 0.1], key=lambda r: r["blo"])
        x = np.array([np.sqrt(max(r["blo"], 0.3)*r["bhi"]) for r in rr]) * (1 + off)
        lab = f"{reg} {'north' if side == 'N' else 'south' if side == 'S' else ''}".strip()
        for a, q in ((ax[0], "NIR"), (ax[1], "H_Ks")):
            a.errorbar(x, [r[q][0] for r in rr], [r[q][1] for r in rr], fmt=mk + ls, color=col, ms=4 if side != "NS" else 6,
                       lw=1.0 if side != "NS" else 2.2, capsize=0, label=lab, alpha=1 if side != "S" else 0.85)
        if side in ("N", "NS"):
            ax[2].plot(x, [r["xr"][1] for r in rr], mk + "-", color=col, ms=4)
for a, yl, t in ((ax[0], (1.55, 2.35), "E(J−H)/E(H−Ks)"), (ax[1], (0.42, 0.60), "E(H−Ks)/E(H−W2)"), (ax[2], (0, 0.9), "max E(H−W2) of the fit")):
    a.set_xscale("log"); a.set_xticks([0.5, 1, 2, 4, 8, 16, 40]); a.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "40"])
    a.set_xlabel("|b| (deg, bin centre)"); a.set_ylim(*yl); a.set_title(t, loc="left", fontsize=10); a.grid(color="#e7e7e7", lw=0.5)
ax[0].legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
ax[0].axhspan(1.73, 1.80, color="#eeeeee", zorder=0); ax[0].text(0.35, 1.765, "Indebetouw+05 / Nishiyama+09 / Wang&Chen 19 range", fontsize=7, color="#666", va="center")
fig.suptitle("Spectroscopic giants (Astra, 3900–4800 K, intrinsic colours from Teff/[M/H]); slopes binned on neighbour reddening; solid = north, dashed = south, black = all",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("latgiants/giant_ratios_vs_b.png", dpi=110)
