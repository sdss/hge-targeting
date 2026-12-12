"""Intrinsic H-[4.5] (GLIMPSE IRAC2) locus.

GLIMPSE covers only the Galactic plane, so there are no unreddened stars to
calibrate (H-[4.5])0 directly. Two routes:

1. Bridge from W2 (main). For giants with both bands,
       W2 - [4.5] = c0(Teff,[M/H]) + r * E(H-W2)
   E(H-W2) comes from the v0 H-W2 locus (high-latitude, anchored at the cool
   end); r = E(W2-[4.5]) / E(H-W2) is fitted from the data within
   (Teff,[M/H]) cells, so no extinction law is assumed. Then
       (H-[4.5])0 = H - [4.5] - (1 + r) E(H-W2)
   binned into a Locus. Only clean unWISE (W2 8-10.5, w2_frac > 0.9) and
   unsaturated, well-measured IRAC ([4.5] > 6.5, error < 0.05) photometry.

2. Warm-neighbor anchor (check of the cool end). Cool giants get E(H-[4.5])
   from the median excess of warm (4400-5200 K) neighbours within 20' and
   |dmu| < 0.5, measured in H-[4.5] against the bridge locus. This uses the
   bridge only where the H-W2 locus is the well-measured high-latitude one, so
   it is independent of the cool-end H-W2 anchor.

Usage: python i2_locus.py <astra_raw.fits> <sfd_map_dir> <outdir>
"""
import os
import pickle
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'python'))
from rjce_trial import load, base_cuts, Locus, MH_BINS, binned  # noqa: E402
from anchor_trial import dist_mod, unit, RMAX_ARCMIN, DMU_MAX, KNN, MIN_REF, REF_T  # noqa: E402
from hgetargeting.extinction import load_loci, PhotFit  # noqa: E402

warnings.simplefilter('ignore')
I2_MIN, I2_EMAX = 6.5, 0.05
W2_RANGE = (8.0, 10.5)


def rs(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def main(path, mapdir, outdir):
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, 'summary.txt'), 'w')

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + '\n')

    t = load(path, mapdir)
    good = base_cuts(t)
    f = lambda k: np.array(t[k], float)
    teff, logg, mh, l, b = f('teff'), f('logg'), f('m_h_atm'), f('l'), f('b')
    h, w2, i2, ei2 = f('h_mag'), f('w2_mag'), f('mag4_5'), f('d4_5m')
    i2[(i2 < -100) | (i2 > 50)] = np.nan
    w2c = PhotFit().correct_w2(w2)
    loci = load_loci()
    ehw2 = h - w2c - loci['H_W2'](teff, mh)              # combined (high-lat, else anchored)
    ehw2_hl = h - w2c - loci['H_W2'].hl(teff, mh)
    hasi2 = good & np.isfinite(i2) & (i2 > I2_MIN) & (ei2 < I2_EMAX)
    say(f'giants passing base cuts: {good.sum()};  with good [4.5] (>{I2_MIN}, err<{I2_EMAX}): {hasi2.sum()}')

    y = w2c - i2
    br = hasi2 & (w2 > W2_RANGE[0]) & (w2 < W2_RANGE[1]) & np.isfinite(ehw2) & (ehw2 > -0.1) & (ehw2 < 1.5)
    say(f'bridge sample (W2 {W2_RANGE}, E(H-W2) -0.1..1.5): {br.sum()}')

    # --- r from within-cell slopes --------------------------------------------
    tbin = np.floor(teff / 100).astype(int)
    mbin = np.digitize(mh, [lo for lo, hi in MH_BINS[1:]])
    cell = tbin * 10 + mbin
    idx = np.where(br)[0]
    cu, inv = np.unique(cell[idx], return_inverse=True)
    n = np.bincount(inv)
    yy, ee = y[idx].copy(), ehw2[idx].copy()
    keep = np.ones(len(idx), bool)
    for it in range(6):
        ym = np.bincount(inv[keep], yy[keep], len(cu)) / np.maximum(np.bincount(inv[keep], minlength=len(cu)), 1)
        em = np.bincount(inv[keep], ee[keep], len(cu)) / np.maximum(np.bincount(inv[keep], minlength=len(cu)), 1)
        dy, de = yy - ym[inv], ee - em[inv]
        r = np.sum(dy[keep] * de[keep]) / np.sum(de[keep] ** 2)
        res = dy - r * de
        keep = np.abs(res) < 3 * rs(res[keep])
    rng = np.random.default_rng(0)
    nc = len(cu)
    bs = []
    for _ in range(200):
        pick = rng.integers(0, nc, nc)
        w = np.bincount(pick, minlength=nc)[inv] * keep
        bs.append(np.sum(w * dy * de) / np.sum(w * de ** 2))
    say(f'\nr = E(W2-[4.5]) / E(H-W2) = {r:+.4f} ± {np.std(bs):.4f}  (within-cell, {keep.sum()} stars, {nc} cells)')
    for lo, hi in [(3000, 3800), (3800, 4400), (4400, 5300)]:
        m = keep & (teff[idx] >= lo) & (teff[idx] < hi)
        rr = np.sum(dy[m] * de[m]) / np.sum(de[m] ** 2)
        say(f'   Teff {lo}-{hi}: r = {rr:+.4f}  (n={m.sum()})')
    for lo, hi in [(-0.1, 0.4), (0.4, 0.8), (0.8, 1.5)]:
        m = keep & (ee >= lo) & (ee < hi)
        rr = np.sum(dy[m] * de[m]) / np.sum(de[m] ** 2)
        say(f'   E(H-W2) {lo}-{hi}: r = {rr:+.4f}  (n={m.sum()})')

    # --- residual trends (photometric systematics) -------------------------------
    c0 = y - r * ehw2
    resid = np.full(len(y), np.nan)
    resid[idx] = res
    say('\nresidual (W2-[4.5]) - cell fit, median by W2 / [4.5] / w2_frac / |b| (bridge stars):')
    for name, v, edges in [('W2', w2, [8, 8.5, 9, 9.5, 10, 10.5]), ('[4.5]', i2, [7, 7.5, 8, 8.5, 9, 9.5, 10.5]),
                           ('w2_frac', f('w2_frac'), [0.9, 0.95, 0.98, 0.99, 1.01]), ('|b|', np.abs(b), [0, 0.5, 1, 2, 5])]:
        cells_ = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = br & (v >= lo) & (v < hi) & np.isfinite(resid)
            if m.sum() > 50:
                cells_.append(f'{lo}-{hi}: {np.median(resid[m]):+.3f}({m.sum()})')
        say(f'   {name:8s} ' + '  '.join(cells_))

    # --- bridge loci --------------------------------------------------------------
    s = br & keep_mask(idx, keep, len(y))
    bw = Locus(teff[s], mh[s], c0[s])                                   # (W2-[4.5])0
    hi20 = h - i2 - (1 + r) * ehw2
    bridge = Locus(teff[s], mh[s], hi20[s])                             # (H-[4.5])0
    say('\n(W2-[4.5])0 and (H-[4.5])0 bridge loci, smoothed [n] by [M/H] bin:')
    for i, (lo, hi_) in enumerate(MH_BINS):
        row = [f'{int(tc)}:{bw.smooth[i, j]:+.3f}/{bridge.smooth[i, j]:+.3f}({bw.n[i, j]})'
               for j, tc in enumerate(bw.tcen) if np.isfinite(bw.smooth[i, j]) and (j % 3 == 0)]
        say(f'  [M/H] {lo:+.1f}..{hi_:+.1f}: ' + '  '.join(row))
    say('  scatter about the (H-[4.5])0 locus by Teff (includes E(H-W2) noise x (1+r)):')
    rr_ = hi20 - bridge(teff, mh)
    say('   ' + '  '.join(f'{lo}:{rs(rr_[s & (teff >= lo) & (teff < lo + 200)]):.3f}' for lo in range(3000, 5400, 200)))
    m = s & (ehw2 < 0.15)
    say(f'  low-reddening check (E(H-W2)<0.15, n={m.sum()}): median (H-[4.5]) - [(H-W2) locus + (W2-[4.5])0] = '
        f'{np.nanmedian((h - i2)[m] - (1 + r) * ehw2[m] - bridge(teff[m], mh[m])):+.4f}')

    # --- warm-neighbor anchor in H-[4.5] -----------------------------------------
    mu = dist_mod(teff, logg, h, h - w2c)
    hi_obs = h - i2
    eref = hi_obs - bridge(teff, mh)
    ref = hasi2 & (teff >= REF_T[0]) & (teff < REF_T[1]) & np.isfinite(eref) & np.isfinite(ehw2_hl) & np.isfinite(mu)
    tgt = hasi2 & (teff < 4400) & np.isfinite(hi_obs) & np.isfinite(mu)
    ri, ti = np.where(ref)[0], np.where(tgt)[0]
    say(f'\nANCHOR: references (warm, [4.5], high-lat H-W2 locus) {len(ri)};  cool targets {len(ti)}')
    tree = cKDTree(unit(l[ri], b[ri]))
    rmax = 2 * np.sin(np.radians(RMAX_ARCMIN / 60.) / 2)
    d, j = tree.query(unit(l[ti], b[ti]), k=60, distance_upper_bound=rmax)
    valid = np.isfinite(d)
    rj = ri[np.where(valid, j, 0)]
    okn = valid & (np.abs(mu[rj] - mu[ti][:, None]) < DMU_MAX)
    okn &= np.cumsum(okn, axis=1) <= KNN
    v = np.where(okn, eref[rj], np.nan)
    E = np.nanmedian(v, axis=1)
    Es = 1.4826 * np.nanmedian(np.abs(v - E[:, None]), axis=1)
    q = (okn.sum(1) >= MIN_REF) & (Es < 0.10) & (E < 1.3)
    a0 = hi_obs[ti] - E
    tt, tm = teff[ti], mh[ti]
    say(f'  anchored targets passing quality: {q.sum()}')
    anch = Locus(tt[q], tm[q], a0[q], tmax=4400)
    say('  anchored - bridge (H-[4.5])0, by Teff (median, n):')
    dd = a0 - bridge(tt, tm)
    say('   ' + '  '.join(f'{lo}:{np.nanmedian(dd[q & (tt >= lo) & (tt < lo + 100)]):+.3f}({(q & (tt >= lo) & (tt < lo + 100) & np.isfinite(dd)).sum()})'
                          for lo in range(3000, 4400, 100)))
    say('  anchored locus where the bridge has none:  ' + '  '.join(
        f'{lo}:{np.nanmedian(a0[q & (tt >= lo) & (tt < lo + 100) & ~np.isfinite(dd)]):+.3f}({(q & (tt >= lo) & (tt < lo + 100) & ~np.isfinite(dd)).sum()})'
        for lo in range(3000, 4000, 100)))
    say('  same comparison for H-W2 (anchor here vs v0 locus) as a control:')
    ehw2_ref = (h - w2c) - loci['H_W2'].hl(teff, mh)
    v2 = np.where(okn, ehw2_ref[rj], np.nan)
    E2 = np.nanmedian(v2, axis=1)
    d2 = (h - w2c)[ti] - E2 - loci['H_W2'](tt, tm)
    say('   ' + '  '.join(f'{lo}:{np.nanmedian(d2[q & (tt >= lo) & (tt < lo + 100)]):+.3f}' for lo in range(3000, 4400, 100)))

    # --- plot ---------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax = axes[0]
    m = s & (teff > 4400) & (teff < 5000)
    ax.scatter(ehw2[m], y[m], s=1, alpha=0.1, color='0.5', rasterized=True)
    cen, med, sig, nn = binned(ehw2[m], y[m], np.arange(-0.1, 1.5, 0.1))
    ax.plot(cen, med, 'o-', color='C3', ms=3)
    xx = np.linspace(0, 1.5, 5)
    ax.plot(xx, np.median(c0[m]) + r * xx, 'C0', label=f'r = {r:+.3f}')
    ax.set(xlabel='E(H−W2)', ylabel='W2 − [4.5]', ylim=(-0.3, 0.2), title='Bridge: 4400–5000 K giants')
    ax.legend()
    ax = axes[1]
    for i, (lo, hi_) in enumerate(MH_BINS):
        ax.plot(bw.tcen, bw.smooth[i], 'o-', ms=3, label=f'[M/H] {lo}..{hi_}')
    ax.set(xlabel='Teff', ylabel='(W2 − [4.5])₀', title='Intrinsic W2 − [4.5]')
    ax.invert_xaxis(); ax.legend(fontsize=7)
    ax = axes[2]
    for i, (lo, hi_) in enumerate(MH_BINS):
        ln, = ax.plot(bridge.tcen, bridge.smooth[i], '-', label=f'bridge [M/H] {lo}..{hi_}')
        ax.plot(anch.tcen, anch.smooth[i], 'o', ms=3, color=ln.get_color())
        ax.plot(loci['H_W2'].al.tcen if hasattr(loci['H_W2'], 'al') else [], [], '')
    ax.set(xlabel='Teff', ylabel='(H − [4.5])₀', title='(H−[4.5])₀: bridge (lines), neighbour anchor (points)')
    ax.invert_xaxis(); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'i2_locus.png'), dpi=130)
    plt.close(fig)
    with open(os.path.join(outdir, 'i2_loci.pkl'), 'wb') as fh:
        pickle.dump({'W2_I2': bw, 'H_I2_bridge': bridge, 'H_I2_anchor': anch, 'r': r, 'r_err': np.std(bs)}, fh)
    log.close()


def keep_mask(idx, keep, n):
    m = np.zeros(n, bool)
    m[idx[keep]] = True
    return m


if __name__ == '__main__':
    main(*sys.argv[1:4])
