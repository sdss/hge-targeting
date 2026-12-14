import pickle, numpy as np
P = pickle.load(open("latgrid/lat_rows.pkl", "rb")); rows = P["rows"]; A = P["A"]
print("anchors:", {k: tuple(np.round(v, 3)) for k, v in A.items()})
def ok(r, q, span, emax):
    return q in r and (q + "_x" not in r or r[q + "_x"][1] - r[q + "_x"][0] >= span) and r[q + "e"] < emax
Q = [("R45", 0.5, 0.02), ("RW2", 0.5, 0.03), ("SW45", 0.4, 0.05), ("R45a", 0, 0.01), ("RJH", 0.4, 0.04), ("RJHs", 0.5, 0.04)]
for reg, f in [("disk |l|>=12", lambda l: abs(l) >= 12), ("bulge |l|<=8", lambda l: abs(l) <= 8)]:
    print(f"\n== {reg}  (law=zas; median [16,84] n)")
    print("   b    " + "".join(f"{q:>24s}" for q, _, _ in Q) + "   fracW2 hk_max(R45/RW2)")
    for b in sorted({r["b"] for r in rows}):
        rr = [r for r in rows if r["b"] == b and r["law"] == "zas" and f(r["l"])]
        line = f"{b:5.1f}  "
        for q, sp, em in Q:
            v = [r[q] for r in rr if ok(r, q, sp, em)]
            line += f"{np.median(v):8.3f}[{np.percentile(v,16):.3f},{np.percentile(v,84):.3f}]{len(v):3d}" if v else f"{'--':>24s}"
        xm = [r["R45_x"][1] for r in rr if "R45_x" in r]; xw = [r["RW2_x"][1] for r in rr if "RW2_x" in r]
        line += f"   {np.median(xm) if xm else np.nan:.2f}/{np.median(xw) if xw else np.nan:.2f}"
        print(line)
