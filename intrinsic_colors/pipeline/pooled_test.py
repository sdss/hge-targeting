"""Blind test of spatially pooled extinction for the photometry-only fit.

Step 1: per-star photometric fit (J-H, H-Ks, H-W1, H-W2 on the (Teff,[M/H])
        grid, MAP) for every usable test giant: no spectroscopic labels used.
Step 2: "confident" stars (photometric Teff >= 3900 K, where cooling is not
        parallel to reddening, and a narrow A_K posterior) are references.
        Each star gets a Gaussian prior on A_K from the median A_K of its nearest
        references on the sky, with width = their spread (+ floor). Refit.

Scoring uses the hidden spectroscopic labels, as in photfit_test.py.

Usage: python pooled_test.py <astra_raw.fits> <sfd_map_dir> <loci.pkl> <outdir>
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

from rjce_trial import load, colors, base_cuts, binned, W1_LIM, RJCE_COEF, RJCE_C0
from photfit_test import W2_BIAS_TAB, FIT_COLORS, SIG_INT, LAW_FRAC, MH_PRIOR, TGRID

warnings.simplefilter('ignore')
NSUB = 150000
REF_TMIN = 3900          # photometric Teff above which the fit is not degenerate
REF_ASD = 0.04           # max posterior sd of A_K for a reference
SIG_FLOOR = 0.02         # floor added to the neighbor spread
KNN = 10
MIN_REF = 3


def unit(l, b):
    l, b = np.radians(l), np.radians(b)
    return np.c_[np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)]


def main(path, mapdir, locpath, outdir):
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, 'summary.txt'), 'w')

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + '\n')

    with open(locpath, 'rb') as fh:
        L = pickle.load(fh)
    hl, al = L['hl'], L['al']

    def comb(k, te, m):
        te, m = np.broadcast_arrays(np.asarray(te, float), np.asarray(m, float))
        te, m = te.ravel(), m.ravel()
        v = hl[k](te, m)
        bad = ~np.isfinite(v)
        v[bad] = al[k](te[bad], m[bad])
        return v

    t = load(path, mapdir)
    good = base_cuts(t)
    c = colors(t)
    f = lambda k: np.array(t[k], float)
    teff, mh, l, b = f('teff'), f('m_h_atm'), f('l'), f('b')
    h, w1, w2 = f('h_mag'), f('w1_mag'), f('w2_mag')
    err = {k: f(f'e_{k}_mag') for k in ['j', 'h', 'k', 'w1', 'w2']}
    w2c = w2 + np.interp(w2, W2_BIAS_TAB[:, 0], W2_BIAS_TAB[:, 1], left=np.nan, right=0.)
    w2c[w2 < 7.0] = np.nan
    col = {'J_H': c['J_H'], 'H_Ks': c['H_Ks'],
           'H_W1': np.where(w1 > W1_LIM, c['H_W1'], np.nan), 'H_W2': h - w2c}
    cerr = {'J_H': np.hypot(err['j'], err['h']), 'H_Ks': np.hypot(err['h'], err['k']),
            'H_W1': np.hypot(err['h'], err['w1']), 'H_W2': np.hypot(err['h'], err['w2'])}
    ak_true = RJCE_COEF * (col['H_W2'] - comb('H_W2', teff, mh))
    ak_rjce = RJCE_COEF * (col['H_W2'] - RJCE_C0['H_W2'])

    warm = good & (teff >= 4400) & (teff < 5200) & (ak_true / RJCE_COEF > 0.3) & (ak_true / RJCE_COEF < 1.5)
    K = []
    for k in FIT_COLORS:
        e = col[k] - comb(k, teff, mh)
        s = warm & np.isfinite(e) & np.isfinite(ak_true)
        K.append(np.median(e[s] / (ak_true[s] / RJCE_COEF)) / RJCE_COEF)
    K = np.array(K)

    mgrid = np.round(np.arange(-1.3, 0.21, 0.1), 2)
    TT, MM = np.meshgrid(TGRID, mgrid, indexing='ij')
    TT, MM = TT.ravel(), MM.ravel()
    C = np.array([comb(k, TT, MM) for k in FIT_COLORS])
    gv = np.isfinite(C).all(0)
    TT, MM, C = TT[gv], MM[gv], C[:, gv]
    lnprior_m = -0.5 * ((MM - MH_PRIOR[0]) / MH_PRIOR[1]) ** 2
    allc = np.array([col[k] for k in FIT_COLORS])

    def fit(ii, a_mu=None, a_sig=None):
        X = allc[:, ii]
        ak0 = np.clip(ak_rjce[ii], 0, None)
        s2 = np.array([cerr[k][ii] ** 2 + SIG_INT[k] ** 2 for k in FIT_COLORS])
        s2 = s2 + (LAW_FRAC * K[:, None] * ak0[None, :]) ** 2
        w = 1 / s2
        R = X[:, :, None] - C[:, None, :]
        den = np.einsum('cn,c->n', w, K ** 2)
        num = np.einsum('cn,c,cng->ng', w, K, R)
        if a_mu is not None:
            # Gaussian prior on A_K: solved jointly (still analytic at each grid point)
            has = np.isfinite(a_mu)
            wp = np.where(has, 1 / np.where(has, a_sig, 1) ** 2, 0.)
            mu = np.where(has, a_mu, 0.)
            A = (num + (wp * mu)[:, None]) / (den + wp)[:, None]
        else:
            A = num / den[:, None]
        chi2 = np.einsum('cn,cng->ng', w, (R - A[None] * K[:, None, None]) ** 2)
        if a_mu is not None:
            chi2 = chi2 + wp[:, None] * (A - mu[:, None]) ** 2
        lp = -0.5 * chi2 + lnprior_m[None, :]
        lp -= lp.max(1, keepdims=True)
        p = np.exp(lp)
        p /= p.sum(1, keepdims=True)
        jm = np.argmax(lp, 1)
        n = np.arange(len(ii))
        am = (p * A).sum(1)
        asd = np.sqrt(np.maximum((p * A ** 2).sum(1) - am ** 2, 0))
        return TT[jm], A[n, jm], asd

    def run(ii, a_mu=None, a_sig=None):
        out = []
        for i in range(0, len(ii), 3000):
            sl = slice(i, i + 3000)
            out.append(fit(ii[sl], None if a_mu is None else a_mu[sl], None if a_sig is None else a_sig[sl]))
        return [np.concatenate(z) for z in zip(*out)]

    test = good & (teff > 3100) & (teff < 5300) & np.isfinite(ak_true) & np.isfinite(allc).all(0)
    ti = np.where(test)[0]
    say(f'step 1: per-star photometric fit of all {len(ti)} usable test giants')
    T1, A1, S1 = run(ti)

    ref = (T1 >= REF_TMIN) & (T1 < TGRID.max() - 100) & (S1 < REF_ASD)
    say(f'references (phot. Teff>={REF_TMIN}, A_K posterior sd<{REF_ASD}): {ref.sum()}')
    rr = np.where(ref)[0]
    s = ref
    say(f'  reference A_K error vs truth: median {np.median(A1[s]-ak_true[ti][s]):+.3f} '
        f'robust sd {1.4826*np.median(np.abs(A1[s]-ak_true[ti][s]-np.median(A1[s]-ak_true[ti][s]))):.3f}')

    # --- alternative: calibrate the per-star bias as a function of the PHOTOMETRIC
    # Teff (known for HIC stars), on one half; apply to the other half
    rng0 = np.random.default_rng(7)
    half = rng0.random(len(ti)) < 0.5
    dA1 = A1 - ak_true[ti]
    tb = np.arange(3150, 5400, 50)
    corr = np.array([np.median(dA1[half & (T1 >= x - 25) & (T1 < x + 25)])
                     if (half & (T1 >= x - 25) & (T1 < x + 25)).sum() > 50 else 0. for x in tb])
    A1c = A1 - np.interp(T1, tb, corr)
    say('\nper-star bias vs PHOTOMETRIC Teff (calibration half): ' + '  '.join(
        f'{int(x)}:{v:+.3f}' for x, v in zip(tb, corr) if x < 4000 and x % 100 == 50))
    tt_, at_ = teff[ti], ak_true[ti]
    rs0 = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    say('test half, by spectroscopic Teff: per-star  ->  bias-corrected   (median / robust sd)')
    for lo, hi in [(3100, 3300), (3300, 3500), (3500, 3700), (3700, 3900), (3900, 4600), (4600, 5300)]:
        s = ~half & (tt_ >= lo) & (tt_ < hi)
        a, bc = A1[s] - at_[s], A1c[s] - at_[s]
        say(f'   {lo}-{hi}: n={s.sum():6d}  {np.median(a):+.3f} / {rs0(a):.3f}  ->  {np.median(bc):+.3f} / {rs0(bc):.3f}'
            f'   frac>0.1: {np.mean(np.abs(a) > .1):.3f} -> {np.mean(np.abs(bc) > .1):.3f}')
    for lo, hi in [(-1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 3.0)]:
        s = ~half & (at_ >= lo) & (at_ < hi)
        a, bc = A1[s] - at_[s], A1c[s] - at_[s]
        say(f'   A_K {lo:4.1f}-{hi:3.1f}: n={s.sum():6d}  {np.median(a):+.3f} / {rs0(a):.3f}  ->  {np.median(bc):+.3f} / {rs0(bc):.3f}')

    rng = np.random.default_rng(1)
    cool = np.where(teff[ti] < 3700)[0]
    warmi = np.where(teff[ti] >= 3700)[0]
    ev = np.r_[cool, rng.choice(warmi, min(NSUB, len(warmi)), replace=False)]   # positions in ti

    tree = cKDTree(unit(l[ti][rr], b[ti][rr]))
    xyz = unit(l[ti][ev], b[ti][ev])
    results = {'per-star (no pooling)': (T1[ev], A1[ev], np.zeros(len(ev), bool))}
    for R_arcmin in (10, 20):
        rmax = 2 * np.sin(np.radians(R_arcmin / 60.) / 2)
        d, j = tree.query(xyz, k=KNN + 1, distance_upper_bound=rmax)
        ok = np.isfinite(d)
        jr = rr[np.where(ok, j, 0)]
        ok &= jr != ev[:, None]                  # exclude the star itself
        ok &= np.cumsum(ok, 1) <= KNN
        v = np.where(ok, A1[jr], np.nan)
        n = ok.sum(1)
        mu = np.nanmedian(v, 1)
        sp = 1.4826 * np.nanmedian(np.abs(v - mu[:, None]), 1)
        sig = np.sqrt(sp ** 2 + SIG_FLOOR ** 2)
        mu[n < MIN_REF] = np.nan
        say(f'\npooling radius {R_arcmin}\': stars with >= {MIN_REF} references: {np.mean(n >= MIN_REF):.1%}'
            f'  (cool <3700 K: {np.mean(n[:len(cool)] >= MIN_REF):.1%}); median prior width '
            f'{np.nanmedian(sig[n >= MIN_REF]):.3f}')
        T2, A2, S2 = run(ti[ev], mu, sig)
        results[f'pooled, {R_arcmin}\''] = (T2, A2, n >= MIN_REF)

    tt, at, ar, bb = teff[ti][ev], ak_true[ti][ev], ak_rjce[ti][ev], b[ti][ev]
    rs = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    for name, (Tf, Af, hasp) in results.items():
        say(f'\n=== {name} ===')
        say('  by spectroscopic Teff: dA_K median / robust sd   (dTeff median / sd)   [RJCE]')
        for lo, hi in [(3100, 3300), (3300, 3500), (3500, 3700), (3700, 3900), (3900, 4200),
                       (4200, 4600), (4600, 5300)]:
            s = (tt >= lo) & (tt < hi)
            dA, dT, dR = Af[s] - at[s], Tf[s] - tt[s], ar[s] - at[s]
            say(f'   {lo}-{hi}: n={s.sum():6d}  dA_K {np.median(dA):+.3f} / {rs(dA):.3f}   '
                f'(dTeff {np.median(dT):+4.0f} / {rs(dT):3.0f})   [RJCE {np.median(dR):+.3f} / {rs(dR):.3f}]'
                + (f'   with prior: {hasp[s].mean():.0%}' if hasp.any() else ''))
        say('  by true A_K:')
        for lo, hi in [(-1, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 3.0)]:
            s = (at >= lo) & (at < hi)
            dA = Af[s] - at[s]
            say(f'   A_K {lo:4.1f}-{hi:3.1f}: n={s.sum():6d}  dA_K {np.median(dA):+.3f} / {rs(dA):.3f}')
        s = tt < 3500
        say(f'  cool <3500 K, by true A_K: ' + '  '.join(
            f'{lo}-{hi}: {np.median(Af[s & (at >= lo) & (at < hi)] - at[s & (at >= lo) & (at < hi)]):+.3f}'
            for lo, hi in [(0, .3), (.3, .6), (.6, 1.), (1., 3.)] if (s & (at >= lo) & (at < hi)).sum() > 20))
        s = np.abs(bb) < 2
        say(f'  midplane |b|<2: dA_K {np.median(Af[s]-at[s]):+.3f} / {rs(Af[s]-at[s]):.3f}'
            f'   [RJCE {np.median(ar[s]-at[s]):+.3f} / {rs(ar[s]-at[s]):.3f}]')
        say(f'  fraction |dA_K|>0.1: {np.mean(np.abs(Af-at) > 0.1):.3f}  (cool <3500 K: '
            f'{np.mean(np.abs(Af[tt < 3500]-at[tt < 3500]) > 0.1):.3f})   RJCE {np.mean(np.abs(ar-at) > 0.1):.3f}')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, colr in [('per-star (no pooling)', 'C0'), ('pooled, 20\'', 'C2')]:
        Tf, Af, _ = results[name]
        for ax, x, edges in [(axes[0], tt, np.arange(3100, 5350, 100)), (axes[1], at, np.arange(-0.1, 2.3, 0.1))]:
            cen, med, sig, n = binned(x, Af - at, edges)
            ax.plot(cen, med, 'o-', color=colr, ms=3, label=name)
            ax.fill_between(cen, med - sig, med + sig, color=colr, alpha=0.2)
    for ax, x, edges in [(axes[0], tt, np.arange(3100, 5350, 100)), (axes[1], at, np.arange(-0.1, 2.3, 0.1))]:
        cen, med, sig, n = binned(x, ar - at, edges)
        ax.plot(cen, med, 'o-', color='C3', ms=3, label='RJCE')
        ax.axhline(0, color='k', lw=0.5)
        ax.set(ylim=(-0.15, 0.3), ylabel='A_K − A_K(true)')
        ax.legend(fontsize=8)
    axes[0].invert_xaxis()
    axes[0].set(xlabel='spectroscopic Teff (hidden)', title='A_K error vs Teff')
    axes[1].set(xlabel='A_K (true)', title='A_K error vs extinction')
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'pooled_test.png'), dpi=130)
    plt.close(fig)
    log.close()


if __name__ == '__main__':
    main(*sys.argv[1:5])
