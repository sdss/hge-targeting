"""Fits on LBIN binned medians: free slope and slope anchored at the red clump intrinsic point (x0=0.10, y0)."""
import glob, sys, numpy as np
MINCOV = {"J-H": 0.9, "H-45": 0.2, "H-W2": 0.2, "Ks-W2": 0.2, "W2-45": 0.2}
def load(pattern):
    D = {}
    for f in glob.glob(pattern):
        for w in (l.split() for l in open(f)):
            if w and w[0] == "LBIN":
                a = np.array([list(map(float, t.split(":"))) for t in w[7:]]) if len(w) > 7 else np.zeros((0, 4))
                D[(float(w[1]), float(w[2]), w[4], w[5], w[6])] = a
            if w and w[0] == "CLEAN":
                kv = dict(t.split("=") for t in w[4:]); D[(float(w[1]), float(w[2]), "clean")] = kv
    return D
def prep(a, col, xlo=-1, xhi=9, minn=20):
    if len(a) == 0: return a
    m = (a[:, 3] > MINCOV[col]) & (a[:, 2] >= minn) & (a[:, 0] >= xlo) & (a[:, 0] <= xhi)
    a = a[m]
    if col == "J-H" and len(a) > 2:                       # J-limit turnover
        bad = np.where(np.diff(a[:, 1]) < -0.03)[0]
        if len(bad): a = a[:bad[0] + 1]
    return a
def free(a):
    if len(a) < 4 or np.ptp(a[:, 0]) < 0.15: return None
    w = np.sqrt(a[:, 2]); p, c = np.polyfit(a[:, 0], a[:, 1], 1, w=w, cov=True)
    return p[0], np.sqrt(c[0, 0]), p[1], a[:, 0].min(), a[:, 0].max()
def anchored(a, y0, x0=0.10, emin=0.1):
    """slope of y-y0 vs x-x0 through the origin, bins with E(H-Ks) >= emin; error from bin scatter."""
    a = a[a[:, 0] - x0 >= emin]
    if len(a) < 3: return None
    dx, dy, w = a[:, 0] - x0, a[:, 1] - y0, a[:, 2]
    s = np.sum(w*dx*dy) / np.sum(w*dx*dx); r = dy - s*dx
    e = np.sqrt(np.sum(w*r*r) / np.sum(w) / max(len(a) - 1, 1) / np.sum(w*dx*dx/np.sum(w)))
    return s, e, a[:, 0].min(), a[:, 0].max()
if __name__ == "__main__":
    D = load(sys.argv[1])
    tiles = sorted({k[:2] for k in D})
    for t in tiles:
        print(f"--- l={t[0]:.0f} b={t[1]:.0f}  " + " ".join(f"{k}={v}" for k, v in D[t + ("clean",)].items() if k.startswith("good")))
        for col in ("H-45", "H-W2", "J-H"):
            for law in ("zas", "nish"):
                sel = "jfree" if col == "J-H" else "win"
                a = D.get(t + (law, sel, col), np.zeros((0, 4)))
                lo = 0.6 if col == "J-H" else -1
                f = free(prep(a, col, xlo=lo)); fa = free(prep(a, col))
                txt = f"{col:5s} {law:4s} {sel:5s} nb={len(prep(a, col)):3d}"
                if fa: txt += f"  all: slope={fa[0]:.3f}±{fa[1]:.3f} icpt@0.1={fa[2]+0.1*fa[0]:.3f} x={fa[3]:.2f}-{fa[4]:.2f}"
                if col == "J-H" and f: txt += f"  x>=0.6: {f[0]:.3f}±{f[1]:.3f}"
                print(txt)
