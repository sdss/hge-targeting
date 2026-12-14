import pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OR, VI, GR = "#f47230", "#6a4ce2", "#8a8a8a"
rows = pickle.load(open("latgrid/lat_rows.pkl", "rb"))["rows"]
Q = [("R45", "E(H−Ks)/E(H−[4.5])", 0.5, 0.02, (0.45, 0.75), OR), ("RW2", "E(H−Ks)/E(H−W2)  (W2 from unWISE flux)", 0.3, 0.05, (0.45, 1.0), OR),
     ("RJHs", "E(J−H)/E(H−Ks)  (J-free, H−Ks ≥ 0.35)", 0.3, 0.06, (1.7, 2.3), VI)]
fig, ax = plt.subplots(2, 3, figsize=(15, 7.5), gridspec_kw=dict(height_ratios=[2.2, 1]), sharex=True)
for c, (q, lab, sp, em, yl, col) in enumerate(Q):
    a = ax[0, c]
    for reg, f, mk, cc in [("disk |l|≥12", lambda l: abs(l) >= 12, "o", col), ("bulge |l|≤8", lambda l: abs(l) <= 8, "s", GR)]:
        bs, med, lo, hi, n = [], [], [], [], []
        for b in sorted({r["b"] for r in rows}):
            v = [r[q] for r in rows if r["b"] == b and r["law"] == "zas" and f(r["l"]) and q in r and r[q + "_x"][1] - r[q + "_x"][0] >= sp and r[q + "e"] < em]
            if len(v) >= 2: bs.append(b); med.append(np.median(v)); lo.append(np.percentile(v, 16)); hi.append(np.percentile(v, 84)); n.append(len(v))
        bs = np.array(bs) + (0.06 if mk == "s" else 0)
        a.errorbar(bs, med, [np.array(med) - lo, np.array(hi) - med], fmt=mk + "-", color=cc, ms=5, capsize=0, lw=1.2, label=reg)
        for x, y, k in zip(bs, hi, n): a.text(x, y, f" {k}", fontsize=6, color=cc, va="bottom")
    a.set_ylim(*yl); a.set_title(lab, loc="left", fontsize=10); a.grid(color="#e7e7e7", lw=0.5)
    a.axvspan(-1.6, 1.6, color="#f3f3f3", zorder=0)
    xr = ax[1, c]
    for b in sorted({r["b"] for r in rows}):
        v = [r[q + "_x"][1] for r in rows if r["b"] == b and r["law"] == "zas" and abs(r["l"]) >= 12 and q + "_x" in r]
        if v: xr.plot(b, np.median(v), "o", color=GR, ms=5)
    xr.set_ylim(0, 1.8); xr.grid(color="#e7e7e7", lw=0.5); xr.set_xlabel("b (deg)")
    if c == 0: xr.set_ylabel("max H−Ks fitted\n(disk median)")
ax[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
ax[0, 0].text(0, 0.735, "shaded: |b| ≤ 1.5, long reddening baseline", ha="center", fontsize=7, color="#777")
fig.suptitle("Red clump colour-excess ratios vs latitude (b = +2…+4 incomplete: CHPC session expired). Median and 16–84% over l; numbers = tiles", x=0.01, ha="left", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig("latgrid/ratios_vs_b.png", dpi=110)
