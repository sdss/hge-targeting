"""Look up red clump colour-excess ratios at (l, b) from ratio_map.csv.

    from ratio_lookup import RatioMap
    rm = RatioMap("ratio_map.csv")
    r45, r45err = rm("R45", l, b)              # E(H-Ks)/E(H-[4.5]), smoothed map
    rjh, rjherr = rm("RJH", l, b, use_tile=True)  # E(J-H)/E(H-Ks), measured tile where available
    rjh2, e2 = rm("RJH_2M", l, b)              # same ratio in the 2MASS system (RJH is in HIC's own J/H/Ks)

Bilinear in (l, b) on the 2-deg x 1-deg node grid; l wrapped to [-180, 180) and clamped to
[-64, 64], b clamped to [-1, 1] (no rows beyond |b|=1). Arrays are accepted.
use_tile=True takes the unsmoothed tile value at nodes where one was measured (keeps sharp
features like the Galactic-centre dip), the smoothed value elsewhere.
"""
import numpy as np

class RatioMap:
    def __init__(self, path):
        with open(path) as f: lines = [x for x in f if not x.startswith("#")]
        d = np.genfromtxt(lines, delimiter=",", names=True)
        self.L = np.unique(d["l"]); self.B = np.unique(d["b"])
        shape = (len(self.B), len(self.L)); order = np.lexsort((d["l"], d["b"]))
        g = lambda k: d[k][order].reshape(shape)
        self.grid = {}
        for q in ("R45", "RJH", "RJH_2M"):
            sm, se, tv, te = g(q), g(q + "_err"), g(q + "_tile"), g(q + "_tile_err")
            ok = np.isfinite(tv)
            self.grid[q, False] = (sm, se)
            self.grid[q, True] = (np.where(ok, tv, sm), np.where(ok, te, se))
            self.grid[q, "flag"] = g(q.replace("_2M", "") + "_flag")

    def __call__(self, q, l, b, use_tile=False):
        l = (np.asarray(l, float) + 180) % 360 - 180
        l = np.clip(l, self.L[0], self.L[-1]); b = np.clip(np.asarray(b, float), self.B[0], self.B[-1])
        il = np.clip(np.searchsorted(self.L, l) - 1, 0, len(self.L) - 2); ib = np.clip(np.searchsorted(self.B, b) - 1, 0, len(self.B) - 2)
        tl = (l - self.L[il]) / (self.L[il + 1] - self.L[il]); tb = (b - self.B[ib]) / (self.B[ib + 1] - self.B[ib])
        out = []
        for G in self.grid[q, use_tile]:
            out.append((1-tl)*(1-tb)*G[ib, il] + tl*(1-tb)*G[ib, il+1] + (1-tl)*tb*G[ib+1, il] + tl*tb*G[ib+1, il+1])
        return tuple(out)

if __name__ == "__main__":
    import sys, os
    rm = RatioMap(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ratio_map.csv"))
    for l, b in [(0, -1), (0.5, -0.3), (359, 0.4), (20, 0), (-40, 1), (45, 2.5), (90, 0)]:
        a = rm("R45", l, b); t = rm("R45", l, b, use_tile=True); j = rm("RJH", l, b); k = rm("RJH_2M", l, b)
        print(f"l={l:6.1f} b={b:5.1f}  R45 smooth {a[0]:.3f}±{a[1]:.3f}  tile {t[0]:.3f}±{t[1]:.3f}   RJH {j[0]:.3f}±{j[1]:.3f}  RJH_2M {k[0]:.3f}±{k[1]:.3f}")
