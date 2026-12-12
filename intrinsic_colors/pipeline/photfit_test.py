"""Blind test: photometry-only fit of Teff, [M/H] and A_K for APOGEE giants.

For each star, the colors J-H, H-Ks, H-W1, H-W2 are fit on a (Teff, [M/H]) grid
with the calibrated intrinsic loci C_c(Teff,[M/H]) (high-latitude where
available, else neighbor-anchored) plus extinction A_K * k_c:

    c_obs = C_c(Teff, [M/H]) + A_K * k_c

A_K is solved analytically at each grid point; the posterior over the grid
(times a [M/H] prior) gives Teff, [M/H], A_K and their uncertainties. The
spectroscopic labels are hidden from the fit and only used to score it.

"Truth": A_K,true = 0.918 * (H-W2 - C_HW2(Teff_spec, [M/H]_spec)).
So this measures what is lost by not knowing Teff/[M/H], not the locus error.

Usage: python photfit_test.py <astra_raw.fits> <sfd_map_dir> <loci.pkl> <outdir>
"""
import os
import pickle
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rjce_trial import load, colors, base_cuts, binned, W1_LIM, RJCE_COEF, RJCE_C0

warnings.simplefilter('ignore')
W2_BIAS_TAB = np.array([[6.88, .072], [7.12, .061], [7.38, .046], [7.62, .030],
                        [7.88, .013], [8.12, .008], [8.38, .006]])
FIT_COLORS = ['J_H', 'H_Ks', 'H_W1', 'H_W2']
SIG_INT = {'J_H': 0.027, 'H_Ks': 0.024, 'H_W1': 0.022, 'H_W2': 0.023}  # high-lat locus scatter
LAW_FRAC = 0.04          # 4% extinction-law scatter per color (de-weights colors at high A)
MH_PRIOR = (-0.2, 0.4)   # Gaussian [M/H] prior for a disk-like population
TGRID = np.arange(3000, 5410, 20.)
NSUB = 150000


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
    teff, mh, logg, b = f('teff'), f('m_h_atm'), f('logg'), f('b')
    h, w1, w2 = f('h_mag'), f('w1_mag'), f('w2_mag')
    err = {k: f(f'e_{k}_mag') for k in ['j', 'h', 'k', 'w1', 'w2']}
    w2c = w2 + np.interp(w2, W2_BIAS_TAB[:, 0], W2_BIAS_TAB[:, 1], left=np.nan, right=0.)
    w2c[w2 < 7.0] = np.nan
    col = {'J_H': c['J_H'], 'H_Ks': c['H_Ks'],
           'H_W1': np.where(w1 > W1_LIM, c['H_W1'], np.nan), 'H_W2': h - w2c}
    cerr = {'J_H': np.hypot(err['j'], err['h']), 'H_Ks': np.hypot(err['h'], err['k']),
            'H_W1': np.hypot(err['h'], err['w1']), 'H_W2': np.hypot(err['h'], err['w2'])}

    # --- truth ---------------------------------------------------------------
    hw2_true0 = comb('H_W2', teff, mh)
    ehw2_true = col['H_W2'] - hw2_true0
    ak_true = RJCE_COEF * ehw2_true
    ak_rjce = RJCE_COEF * (col['H_W2'] - RJCE_C0['H_W2'])

    # --- mean extinction ratios k_c = E(c)/A_K from warm reddened giants -------
    warm = good & (teff >= 4400) & (teff < 5200) & (ehw2_true > 0.3) & (ehw2_true < 1.5)
    kvec = {}
    say('extinction ratios E(c)/E(H-W2) from warm giants with 0.3<E(H-W2)<1.5:')
    for k in FIT_COLORS:
        e = col[k] - comb(k, teff, mh)
        s = warm & np.isfinite(e) & np.isfinite(ehw2_true)
        r = np.median(e[s] / ehw2_true[s])
        kvec[k] = r / RJCE_COEF            # per unit A_K
        say(f'  {k}: {r:.3f}  (n={s.sum()}, robust spread of ratio '
            f'{1.4826*np.median(np.abs(e[s]/ehw2_true[s]-r)):.3f})')

    # --- grid -----------------------------------------------------------------
    mgrid = np.round(np.arange(-1.3, 0.21, 0.1), 2)
    TT, MM = np.meshgrid(TGRID, mgrid, indexing='ij')
    TT, MM = TT.ravel(), MM.ravel()
    C = np.array([comb(k, TT, MM) for k in FIT_COLORS])        # (ncol, G)
    gvalid = np.isfinite(C).all(0)
    TT, MM, C = TT[gvalid], MM[gvalid], C[:, gvalid]
    say(f'\ngrid: {len(TT)} valid (Teff,[M/H]) points; Teff {TT.min():.0f}-{TT.max():.0f}')
    lnprior_m = -0.5 * ((MM - MH_PRIOR[0]) / MH_PRIOR[1]) ** 2
    K = np.array([kvec[k] for k in FIT_COLORS])

    # --- test sample ----------------------------------------------------------
    allc = np.array([col[k] for k in FIT_COLORS])
    test = good & (teff > 3100) & (teff < 5300) & np.isfinite(ak_true) & np.isfinite(allc).all(0)
    idx = np.where(test)[0]
    rng = np.random.default_rng(1)
    cool = idx[teff[idx] < 3700]
    warmi = idx[teff[idx] >= 3700]
    idx = np.r_[cool, rng.choice(warmi, min(NSUB, len(warmi)), replace=False)]
    say(f'test giants: {test.sum()} usable; fitting all {len(cool)} with Teff<3700 '
        f'+ {len(idx) - len(cool)} random warmer')

    def fit(ii, use, prior_m=True, fix_m=None, lnprior_t=None, mode='mean'):
        X = allc[use][:, ii]                                   # (nc, n)
        Ce, Kc = C[use], K[use]
        ak0 = np.clip(ak_rjce[ii], 0, None)
        s2 = np.array([cerr[k][ii] ** 2 + SIG_INT[k] ** 2 for k in np.array(FIT_COLORS)[use]])
        s2 = s2 + (LAW_FRAC * Kc[:, None] * ak0[None, :]) ** 2  # (nc, n)
        w = 1 / s2
        R = X[:, :, None] - Ce[:, None, :]                       # (nc, n, G)
        A = np.einsum('cn,c,cng->ng', w, Kc, R) / np.einsum('cn,c->n', w, Kc ** 2)[:, None]
        chi2 = np.einsum('cn,cng->ng', w, (R - A[None] * Kc[:, None, None]) ** 2)
        lp = -0.5 * chi2
        if fix_m is not None:
            lp = np.where(np.abs(MM[None, :] - fix_m[:, None]) <= 0.05 + 1e-9, lp, -np.inf)
        elif prior_m:
            lp = lp + lnprior_m[None, :]
        if lnprior_t is not None:
            lp = lp + lnprior_t[None, :]
        lp -= lp.max(1, keepdims=True)
        if mode == 'map':
            jm = np.argmax(lp, 1)
            p = np.zeros_like(lp)
            p[np.arange(len(jm)), jm] = 1.0
        else:
            p = np.exp(lp)
        p /= p.sum(1, keepdims=True)
        tm = p @ TT
        ts = np.sqrt(np.maximum(p @ TT ** 2 - tm ** 2, 0))
        am = (p * A).sum(1)
        asd = np.sqrt(np.maximum((p * A ** 2).sum(1) - am ** 2, 0))
        mm = p @ MM
        return tm, ts, am, asd, mm, chi2.min(1)

    # --- diagnostic: per-color residual at the TRUE labels and true A_K ---------
    tsel = test.copy()
    say('\nresidual at true (Teff,[M/H],A_K): c_obs - C(true) - A_K,true*k_c  [median]')
    say('   bin           ' + '  '.join(f'{k:>7s}' for k in FIT_COLORS) + '   chi2(true)  n')
    rtrue = {k: col[k] - comb(k, teff, mh) - ak_true * kvec[k] for k in FIT_COLORS}
    s2t = {k: cerr[k] ** 2 + SIG_INT[k] ** 2 + (LAW_FRAC * kvec[k] * np.clip(ak_rjce, 0, None)) ** 2
           for k in FIT_COLORS}
    chit = sum(rtrue[k] ** 2 / s2t[k] for k in FIT_COLORS)
    for lo, hi in [(3100, 3300), (3300, 3500), (3500, 3700), (3700, 4000), (4000, 4600), (4600, 5300)]:
        s = tsel & (teff >= lo) & (teff < hi)
        say(f'   Teff {lo}-{hi} ' + '  '.join(f'{np.nanmedian(rtrue[k][s]):+7.3f}' for k in FIT_COLORS)
            + f'   {np.nanmedian(chit[s]):6.2f}  {s.sum()}')
    for lo, hi in [(-1, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 3.0)]:
        for tl, th, lab in [(3100, 3500, 'cool'), (4000, 5300, 'warm')]:
            s = tsel & (ak_true >= lo) & (ak_true < hi) & (teff >= tl) & (teff < th)
            if s.sum() > 30:
                say(f'   A_K {lo:4.1f}-{hi:3.1f} {lab} ' + '  '.join(f'{np.nanmedian(rtrue[k][s]):+7.3f}' for k in FIT_COLORS)
                    + f'   {np.nanmedian(chit[s]):6.2f}  {s.sum()}')

    # empirical Teff prior: Teff distribution of all usable test giants (APOGEE-selected;
    # for the HIC this would come from a Galactic model / magnitude-dependent population)
    hist, he = np.histogram(teff[test], bins=np.arange(2990, 5450, 20))
    hist = np.convolve(hist, np.ones(5) / 5, mode='same') + 1
    lnprior_t = np.log(np.interp(TT, 0.5 * (he[1:] + he[:-1]), hist))

    ALL4 = np.ones(4, bool)
    variants = {
        'all 4 colors, [M/H] prior': dict(use=ALL4),
        'no W1 (J-H, H-Ks, H-W2)': dict(use=np.array([1, 1, 0, 1], bool)),
        'all 4 colors, true [M/H] given': dict(use=ALL4, givem=True),
        'all 4 colors, MAP': dict(use=ALL4, mode='map'),
        'all 4 colors, empirical Teff prior': dict(use=ALL4, tprior=True),
        'all 4 colors, empirical Teff prior, MAP': dict(use=ALL4, tprior=True, mode='map'),
    }
    out = {}
    for name, v in variants.items():
        res = [fit(idx[i:i + 3000], v['use'], True,
                   np.clip(mh[idx[i:i + 3000]], mgrid[0], mgrid[-1]).round(1) if v.get('givem') else None,
                   lnprior_t if v.get('tprior') else None, v.get('mode', 'mean'))
               for i in range(0, len(idx), 3000)]
        out[name] = [np.concatenate(z) for z in zip(*res)]

    tt, at, ar, bb = teff[idx], ak_true[idx], ak_rjce[idx], b[idx]
    rs = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    for name, (tm, ts, am, asd, mm, chimin) in out.items():
        say(f'\n=== {name} ===')
        say('  by spectroscopic Teff:  dTeff = fit - spec;  dA_K = A_K - truth  (median / robust sd)')
        for lo, hi in [(3100, 3300), (3300, 3500), (3500, 3700), (3700, 3900), (3900, 4200),
                       (4200, 4600), (4600, 5300)]:
            s = (tt >= lo) & (tt < hi)
            dT, dA, dR = tm[s] - tt[s], am[s] - at[s], ar[s] - at[s]
            say(f'   {lo}-{hi}: n={s.sum():6d}  dTeff {np.median(dT):+5.0f} / {rs(dT):4.0f}   '
                f'dA_K fit {np.median(dA):+.3f} / {rs(dA):.3f}  (quoted sd {np.median(asd[s]):.3f})   '
                f'RJCE {np.median(dR):+.3f} / {rs(dR):.3f}')
        say('  by true A_K (all Teff):')
        for lo, hi in [(-1, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 3.0)]:
            s = (at >= lo) & (at < hi)
            if s.sum() < 30:
                continue
            dA, dR = am[s] - at[s], ar[s] - at[s]
            say(f'   A_K {lo:4.1f}-{hi:3.1f}: n={s.sum():6d}  fit {np.median(dA):+.3f} / {rs(dA):.3f}'
                f'   RJCE {np.median(dR):+.3f} / {rs(dR):.3f}   dTeff sd {rs(tm[s]-tt[s]):.0f}')
        s = np.abs(bb) < 2
        say(f'  midplane |b|<2: n={s.sum()}  dA_K fit {np.median(am[s]-at[s]):+.3f} / {rs(am[s]-at[s]):.3f}'
            f'   RJCE {np.median(ar[s]-at[s]):+.3f} / {rs(ar[s]-at[s]):.3f}')
        s = tt < 3700
        say(f'  [M/H] recovery: corr(fit, spec) = {np.corrcoef(mm, mh[idx])[0, 1]:.2f};'
            f'  cool (<3700) corr = {np.corrcoef(mm[s], mh[idx][s])[0, 1]:.2f}')
        say(f'  fraction with |dA_K|>0.1: fit {np.mean(np.abs(am-at) > 0.1):.3f}   RJCE {np.mean(np.abs(ar-at) > 0.1):.3f}')

    # --- plot -----------------------------------------------------------------
    tm, ts, am, asd, mm, chimin = out['all 4 colors, MAP']
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    ax = axes[0, 0]
    ax.scatter(tt, tm, s=1, alpha=0.05, color='0.3', rasterized=True)
    ax.plot([3000, 5400], [3000, 5400], 'r', lw=0.8)
    ax.set(xlabel='spectroscopic Teff (hidden)', ylabel='photometric fit Teff', xlim=(3000, 5400),
           ylim=(3000, 5400), title='Teff recovered from J,H,Ks,W1,W2 alone (MAP)')
    ax = axes[0, 1]
    for v, colr, lab in [(ar - at, 'C3', 'RJCE (flat 0.05)'), (am - at, 'C0', 'photometric fit')]:
        cen, med, sig, n = binned(tt, v, np.arange(3100, 5350, 100))
        ax.plot(cen, med, 'o-', color=colr, ms=3, label=lab)
        ax.fill_between(cen, med - sig, med + sig, color=colr, alpha=0.2)
    ax.axhline(0, color='k', lw=0.5)
    ax.invert_xaxis()
    ax.set(xlabel='spectroscopic Teff', ylabel='A_K − A_K(true)', ylim=(-0.15, 0.35),
           title='A_K error vs Teff (median ± robust sd)')
    ax.legend()
    ax = axes[1, 0]
    for v, colr, lab in [(ar - at, 'C3', 'RJCE'), (am - at, 'C0', 'photometric fit')]:
        cen, med, sig, n = binned(at, v, np.arange(-0.1, 2.5, 0.1))
        ax.plot(cen, med, 'o-', color=colr, ms=3, label=lab)
        ax.fill_between(cen, med - sig, med + sig, color=colr, alpha=0.2)
    ax.axhline(0, color='k', lw=0.5)
    ax.set(xlabel='A_K (true)', ylabel='A_K − A_K(true)', ylim=(-0.15, 0.35), title='A_K error vs extinction')
    ax.legend()
    ax = axes[1, 1]
    ax.scatter(at, am - at, s=1, alpha=0.05, c='0.3', rasterized=True)
    ax.axhline(0, color='k', lw=0.5)
    ax.set(xlabel='A_K (true)', ylabel='fit − true', xlim=(-0.1, 2.5), ylim=(-0.3, 0.3),
           title='photometric fit, per star')
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'photfit_test.png'), dpi=130)
    plt.close(fig)
    log.close()


if __name__ == '__main__':
    main(*sys.argv[1:5])
