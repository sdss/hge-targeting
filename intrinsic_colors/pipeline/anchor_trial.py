"""Anchor the cool end of the intrinsic-color locus with warm-giant neighbors.

For each target giant, take warm reference giants (Teff 4400-5200 K, where the
high-latitude locus is well calibrated) that are close on the sky and at a
similar spectrophotometric distance. Their color excess E = color - locus,
median-combined, is the target's color excess in the *same* color, so no
extinction law is needed. Then (color)0 = color_obs - E_anchor.

Pass 2 (bootstrap, for < 3800 K and the bulge): references become any giant
3700-5200 K whose locus is now known (high-latitude, else pass-1 anchored),
limited to anchors with E(H-W2) < 0.25 and no circumstellar W1-W2 excess.

Validation: targets at 3800-4300 K also have a high-latitude locus; the anchored
intrinsic colors must reproduce it.

Usage: python anchor_trial.py <astra_raw.fits> <sfd_map_dir> <outdir>
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

from rjce_trial import (load, colors, base_cuts, Locus, binned, BANDS, SFD_EXT,
                        MH_BINS, W1_LIM, W2_LIM, RJCE_COEF, RJCE_C0)

REF_T = (4400, 5200)       # reference (anchor) Teff range
RMAX_ARCMIN = 20.0         # max on-sky separation of a neighbor
DMU_MAX = 0.5              # max |distance-modulus difference|
KNN = 7                    # use up to this many nearest qualifying neighbors
MIN_REF = 3
KEYS = ['H_W2', 'J_Ks', 'W1_W2', 'H_W1', 'J_H', 'H_Ks']

# unWISE W2 bright-star bias (measured in rjce_trial on low-extinction giants)
W2_BIAS_TAB = np.array([[6.88, .072], [7.12, .061], [7.38, .046], [7.62, .030],
                        [7.88, .013], [8.12, .008], [8.38, .006]])

# rough giant bolometric corrections and intrinsic H-K vs Teff (for distances only)
BCK_T = np.array([3000, 3300, 3600, 4000, 4500, 5000, 5800])
BCK_V = np.array([3.35, 3.15, 2.95, 2.60, 2.20, 1.85, 1.50])
HK_V = np.array([0.32, 0.30, 0.25, 0.17, 0.12, 0.08, 0.05])


def dist_mod(teff, logg, h, hw2, mass=1.0):
    """Crude spectrophotometric distance modulus (for neighbor matching only)."""
    logl = np.log10(mass) + 4 * np.log10(teff / 5772.) - (logg - 4.438)
    mbol = 4.74 - 2.5 * logl
    mh = mbol - np.interp(teff, BCK_T, BCK_V) + np.interp(teff, BCK_T, HK_V)
    ak = np.clip(RJCE_COEF * (hw2 - 0.10), 0, None)      # rough, same for everyone
    return h - 1.55 * ak - mh


def unit(l, b):
    l, b = np.radians(l), np.radians(b)
    return np.c_[np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)]


def main(path, mapdir, outdir):
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, 'summary.txt'), 'w')

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + '\n')

    t = load(path, mapdir)
    good = base_cuts(t)
    c = colors(t)
    f = lambda k: np.array(t[k], float)
    teff, logg, mh = f('teff'), f('logg'), f('m_h_atm')
    l, b, ebv = f('l'), f('b'), f('ebv_sfd_map')
    w1, w2, h = f('w1_mag'), f('w2_mag'), f('h_mag')

    # --- high-latitude loci (same as rjce_trial) ---------------------------
    c0 = {k: v - ebv * (SFD_EXT[BANDS[k][0]] - SFD_EXT[BANDS[k][1]]) for k, v in c.items()}
    calc = good & (ebv < 0.03) & (np.abs(b) > 10) & (w2 > W2_LIM)
    hl = {}
    for k in KEYS:
        s = calc & np.isfinite(c0[k])
        if k in ('H_W1', 'W1_W2'):
            s &= w1 > W1_LIM
        hl[k] = Locus(teff[s], mh[s], c0[k][s])

    # W2 is measured too bright by the bias (H-W2 too red), so add it back; lets us use 7 < W2 < 8 (TRGB stars are bright)
    w2c = w2 + np.interp(w2, W2_BIAS_TAB[:, 0], W2_BIAS_TAB[:, 1], left=np.nan, right=0.)
    w2c[w2 < 7.0] = np.nan
    cc = dict(c)
    cc['H_W2'] = h - w2c
    cc['W1_W2'] = np.where(w1 > W1_LIM, w1 - w2c, np.nan)
    cc['H_W1'] = np.where(w1 > W1_LIM, c['H_W1'], np.nan)

    mu = dist_mod(teff, logg, h, cc['H_W2'])

    # --- references --------------------------------------------------------
    ehl = {k: cc[k] - hl[k](teff, mh) for k in KEYS}
    ref = good & (teff >= REF_T[0]) & (teff < REF_T[1]) & np.isfinite(ehl['H_W2']) \
        & np.isfinite(mu) & (w2 > W2_LIM)
    ri = np.where(ref)[0]
    say('reference warm giants (Teff %d-%d, W2>%.1f, locus covered):' % (REF_T + (W2_LIM,)), ref.sum())

    tgt = good & (teff < 4400) & np.isfinite(cc['H_W2']) & np.isfinite(mu)
    ti = np.where(tgt)[0]
    say('target giants (Teff<4400, W2>7 with bias correction):', tgt.sum())

    tree = cKDTree(unit(l[ri], b[ri]))
    rmax = 2 * np.sin(np.radians(RMAX_ARCMIN / 60.) / 2)
    K = 60
    d, j = tree.query(unit(l[ti], b[ti]), k=K, distance_upper_bound=rmax)
    valid = np.isfinite(d)
    jj = np.where(valid, j, 0)
    rj = ri[jj]
    okn = valid & (np.abs(mu[rj] - mu[ti][:, None]) < DMU_MAX)
    # keep the KNN nearest qualifying neighbors (query is distance-sorted)
    rank = np.cumsum(okn, axis=1)
    okn &= rank <= KNN
    nref = okn.sum(1)
    sep = np.where(okn, d, np.nan)
    sep_arcmin = np.degrees(2 * np.arcsin(np.nanmax(np.where(okn, d, 0), axis=1) / 2)) * 60

    E, Esig = {}, {}
    for k in KEYS:
        v = np.where(okn, ehl[k][rj], np.nan)
        with np.errstate(all='ignore'):
            import warnings
            warnings.simplefilter('ignore')
            E[k] = np.nanmedian(v, axis=1)
            Esig[k] = 1.4826 * np.nanmedian(np.abs(v - E[k][:, None]), axis=1)
    anch = nref >= MIN_REF
    say(f'targets with >= {MIN_REF} neighbors (<{RMAX_ARCMIN:.0f}\', |dmu|<{DMU_MAX}): '
        f'{anch.sum()} ({anch.mean():.1%})')
    say('  median neighbors used: %d, median outermost separation %.1f arcmin'
        % (np.median(nref[anch]), np.median(sep_arcmin[anch])))

    bulge = (np.abs(((l[ti] + 180) % 360) - 180) < 12) & (np.abs(b[ti]) < 12)
    tt = teff[ti]
    say('\nanchored targets by Teff (all / bulge |l|,|b|<12):')
    for lo in range(3000, 4400, 100):
        s = (tt >= lo) & (tt < lo + 100)
        say(f'  {lo}-{lo+100}: targets {s.sum():6d}  anchored {(s & anch).sum():6d}'
            f'  bulge anchored {(s & anch & bulge).sum():6d}'
            f'  median E(H-W2) {np.nanmedian(E["H_W2"][s & anch]) if (s & anch).any() else np.nan:.3f}'
            f'  median nbr spread {np.nanmedian(Esig["H_W2"][s & anch]) if (s & anch).any() else np.nan:.3f}')

    # quality cuts on the anchor
    q = anch & (Esig['H_W2'] < 0.10) & (E['H_W2'] < 1.2)
    say(f'\nanchors passing quality (nbr spread<0.10, E(H-W2)<1.2): {q.sum()}')

    a0 = {k: cc[k][ti] - E[k] for k in KEYS}
    tm = mh[ti]

    # --- validation: 3800-4300 K where the high-latitude locus exists ------
    say('\nVALIDATION: anchored (color)0 - high-latitude locus, 3800-4300 K')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k in ['H_W2', 'J_Ks']:
        res = a0[k] - hl[k](tt, tm)
        s = q & (tt >= 3800) & (tt < 4300) & np.isfinite(res)
        say(f'  {k}: n={s.sum()}  median={np.median(res[s]):+.3f}  scatter={1.4826*np.median(np.abs(res[s]-np.median(res[s]))):.3f}')
        for elo, ehi in [(0, .1), (.1, .25), (.25, .5), (.5, 1.2)]:
            se = s & (E['H_W2'] >= elo) & (E['H_W2'] < ehi)
            if se.sum() > 20:
                say(f'     E(H-W2) {elo:.2f}-{ehi:.2f}: n={se.sum():6d} median={np.median(res[se]):+.3f}')
        for reg, sr in [('bulge', bulge), ('non-bulge', ~bulge)]:
            se = s & sr
            if se.sum() > 20:
                say(f'     {reg}: n={se.sum():6d} median={np.median(res[se]):+.3f}')
    for ax, k in zip(axes, ['H_W2', 'J_Ks']):
        res = a0[k] - hl[k](tt, tm)
        s = q & np.isfinite(res)
        ax.scatter(E['H_W2'][s], res[s], s=1, alpha=0.1, color='0.4', rasterized=True)
        cen, med, sig, n = binned(E['H_W2'][s], res[s], np.arange(0, 1.25, 0.05))
        ax.plot(cen, med, 'o-', color='C3', ms=3)
        ax.axhline(0, color='k', lw=0.5)
        ax.set(xlabel='anchor E(H−W2)', ylabel=f'anchored − high-lat locus ({k.replace("_", "−")})',
               ylim=(-0.3, 0.3), title='Validation, targets with a high-lat locus')
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'anchor_validation.png'), dpi=130)
    plt.close(fig)

    # --- anchored loci -----------------------------------------------------
    al = {}
    for k in KEYS:
        s = q & np.isfinite(a0[k])
        al[k] = Locus(tt[s], tm[s], a0[k][s], tmax=4400)
        res = a0[k][s] - al[k](tt[s], tm[s])
        say(f'anchored locus {k}: n={s.sum()}  scatter={1.4826*np.nanmedian(np.abs(res)):.3f}')

    # --- pass 2 (bootstrap): any giant >= P2_TREF K with a known locus is a reference
    P2_TREF = 3700
    P2_EMAX = 0.25

    def comb1(k, te, m):
        v = hl[k](te, m)
        bad = ~np.isfinite(v)
        v[bad] = al[k](te[bad], m[bad])
        return v

    e2 = {k: cc[k] - comb1(k, teff, mh) for k in KEYS}
    ref2 = good & (teff >= P2_TREF) & (teff < REF_T[1]) & np.isfinite(e2['H_W2']) & np.isfinite(mu) \
        & np.isfinite(cc['H_W2'])
    ri2 = np.where(ref2)[0]
    t2 = tgt & (teff < 3800)
    ti2 = np.where(t2)[0]
    tree2 = cKDTree(unit(l[ri2], b[ri2]))
    d2, j2 = tree2.query(unit(l[ti2], b[ti2]), k=K, distance_upper_bound=rmax)
    v2 = np.isfinite(d2)
    rj2 = ri2[np.where(v2, j2, 0)]
    ok2 = v2 & (np.abs(mu[rj2] - mu[ti2][:, None]) < DMU_MAX) & (rj2 != ti2[:, None])
    ok2 &= np.cumsum(ok2, axis=1) <= KNN
    n2 = ok2.sum(1)
    E2, S2 = {}, {}
    for k in KEYS:
        v = np.where(ok2, e2[k][rj2], np.nan)
        E2[k] = np.nanmedian(v, axis=1)
        S2[k] = 1.4826 * np.nanmedian(np.abs(v - E2[k][:, None]), axis=1)
    q2_all = (n2 >= MIN_REF) & (S2['H_W2'] < 0.10) & (E2['H_W2'] < 1.2)
    # disk anchors at high E are biased red (refs seen through holes in patchy dust),
    # and stars with (W1-W2)0 > 0 have circumstellar dust: exclude both
    w12_0 = cc['W1_W2'][ti2] - E2['W1_W2']
    q2 = q2_all & (E2['H_W2'] < P2_EMAX) & ~(w12_0 > 0)
    b2 = (np.abs(((l[ti2] + 180) % 360) - 180) < 12) & (np.abs(b[ti2]) < 12)
    tt2, tm2 = teff[ti2], mh[ti2]
    say(f'\nPASS 2 (refs: any giant {P2_TREF}-{REF_T[1]} K with known locus, n={ref2.sum()}):')
    say(f'  targets <3800 K: {t2.sum()}, anchored: {q2.sum()}, of which bulge: {(q2 & b2).sum()}')
    p2 = {k: cc[k][ti2] - E2[k] for k in KEYS}
    # bootstrap check: 3500-3700 K, pass 2 vs pass-1 anchored locus
    r = p2['H_W2'] - al['H_W2'](tt2, tm2)
    for lbl, s in [('all', q2), ('bulge', q2 & b2), ('non-bulge', q2 & ~b2)]:
        s = s & (tt2 >= 3500) & (tt2 < 3700) & np.isfinite(r)
        if s.sum() > 15:
            say(f'  check 3500-3700 K, pass2 - pass1 locus ({lbl}): n={s.sum()} median={np.median(r[s]):+.3f}')
    say('  pass-2 anchored by Teff (all / bulge):  ' + '  '.join(
        f'{lo}:{(q2 & (tt2 >= lo) & (tt2 < lo + 100)).sum()}/{(q2 & b2 & (tt2 >= lo) & (tt2 < lo + 100)).sum()}'
        for lo in range(3000, 3800, 100)))
    # diagnostics: why bulge and disk differ at the cool end
    dmu2 = mu[ti2] - np.nanmedian(np.where(ok2, mu[rj2], np.nan), axis=1)
    w12 = p2['W1_W2']
    say('  diag (H-W2)0 at 3100-3400 K, [M/H]>-0.2, pass 2:')
    base2 = q2_all & (tt2 >= 3100) & (tt2 < 3400) & (tm2 > -0.2)
    for reg, sr in [('bulge', b2), ('disk', ~b2)]:
        for lbl, sm in [('dmu<0', dmu2 < 0), ('0<dmu<0.25', (dmu2 >= 0) & (dmu2 < .25)), ('dmu>0.25', dmu2 >= .25),
                        ('(W1-W2)0<-0.1', w12 < -0.1), ('(W1-W2)0>0', w12 > 0), ('E<0.15', E2['H_W2'] < .15),
                        ('E>0.4', E2['H_W2'] > .4)]:
            s = base2 & sr & sm
            if s.sum() > 15:
                say(f'    {reg:5s} {lbl:15s} n={s.sum():5d} med={np.median(p2["H_W2"][s]):.3f}  medTeff={np.median(tt2[s]):.0f}')
    # merge: pass-2 anchors replace pass-1 for cool stars not already anchored in pass 1
    pos = np.full(len(teff), -1)
    pos[ti] = np.arange(len(ti))
    new = q2 & ~q[pos[ti2]]
    say(f'  new cool anchors added from pass 2: {new.sum()}')
    tt = np.r_[tt, tt2[new]]
    tm = np.r_[tm, tm2[new]]
    q = np.r_[q, np.ones(new.sum(), bool)]
    bulge = np.r_[bulge, b2[new]]
    for k in KEYS:
        a0[k] = np.r_[a0[k], p2[k][new]]
        E[k] = np.r_[E[k], E2[k][new]]
    for k in KEYS:
        s = q & np.isfinite(a0[k])
        al[k] = Locus(tt[s], tm[s], a0[k][s], tmax=4400)
    say(f'  final pass-2 anchors use E(H-W2)<{P2_EMAX} and (W1-W2)0<=0: {q2.sum()} (bulge {(q2 & b2).sum()})')
    say('  bulge-only vs non-bulge anchored (H-W2)0, [M/H]>-0.2:')
    for lo in range(3100, 3800, 100):
        s = q & (tt >= lo) & (tt < lo + 100) & (tm > -0.2)
        sb, sn = s & bulge, s & ~bulge
        if sb.sum() > 10 and sn.sum() > 10:
            say(f'    {lo}: bulge {np.median(a0["H_W2"][sb]):.3f} ({sb.sum()})  non-bulge {np.median(a0["H_W2"][sn]):.3f} ({sn.sum()})')

    say('\n(H-W2)0: anchored vs high-latitude, by [M/H] bin  [anchored (n) | high-lat]')
    for i, (lo, hi) in enumerate(MH_BINS):
        cells = []
        for j, tc in enumerate(al['H_W2'].tcen):
            va = al['H_W2'].smooth[i, j]
            jh = np.searchsorted(hl['H_W2'].tcen, tc)
            vh = hl['H_W2'].smooth[i, jh] if jh < len(hl['H_W2'].tcen) and hl['H_W2'].tcen[jh] == tc else np.nan
            if np.isfinite(va) or np.isfinite(vh):
                cells.append(f'{int(tc)}:{va:+.3f}({al["H_W2"].n[i, j]})|{vh:+.3f}')
        say(f'  [M/H] {lo:+.1f}..{hi:+.1f}: ' + '  '.join(cells))
    for k in ['J_Ks', 'W1_W2']:
        say(f'\n({k})0 anchored, by [M/H] bin:')
        for i, (lo, hi) in enumerate(MH_BINS):
            L = al[k]
            cells = [f'{int(tc)}:{L.smooth[i, j]:+.3f}({L.n[i, j]})'
                     for j, tc in enumerate(L.tcen) if np.isfinite(L.smooth[i, j]) and j % 2 == 0]
            say(f'  [M/H] {lo:+.1f}..{hi:+.1f}: ' + '  '.join(cells))

    # --- plot loci ---------------------------------------------------------
    cmap = plt.get_cmap('viridis')
    fig, axes = plt.subplots(3, 1, figsize=(7, 10), sharex=True)
    for ax, k in zip(axes, ['H_W2', 'J_Ks', 'W1_W2']):
        s = q & np.isfinite(a0[k])
        ax.scatter(tt[s], a0[k][s], c=tm[s], s=1, alpha=0.15, cmap='viridis', vmin=-2, vmax=0.5,
                   rasterized=True)
        for i in range(len(MH_BINS)):
            col = cmap((np.clip(al[k].mcen[i], -2, 0.5) + 2) / 2.5)
            ax.plot(al[k].tcen, al[k].smooth[i], color='k', lw=3.2)
            ax.plot(al[k].tcen, al[k].smooth[i], color=col, lw=2, label=f'anchored [M/H]≈{al[k].mcen[i]:+.2f}')
            ax.plot(hl[k].tcen, hl[k].smooth[i], color=col, lw=1.5, ls='--')
        if k in RJCE_C0:
            ax.axhline(RJCE_C0[k], color='r', ls=':', lw=1.5, label='RJCE 0.05')
        lo, hi = np.nanpercentile(a0[k][s], [1, 99])
        ax.set_ylim(lo - 0.05, hi + 0.05)
        ax.set_ylabel(f'({k.replace("_", "−")})₀')
    axes[0].invert_xaxis()
    axes[0].legend(fontsize=6, ncol=2)
    axes[0].set_title('Neighbor-anchored loci (solid) vs high-latitude (dashed)')
    axes[-1].set_xlabel('ASPCAP raw Teff (K)')
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'anchored_locus.png'), dpi=130)
    plt.close(fig)

    # --- combined locus: high-lat where available, else anchored -----------
    def comb(k, te, m):
        v = hl[k](te, m)
        bad = ~np.isfinite(v)
        v[bad] = al[k](te[bad], m[bad])
        return v

    mid = good & (np.abs(b) < 2) & np.isfinite(cc['H_W2'])
    loc = comb('H_W2', teff, mh)
    say(f'\nmidplane giants (|b|<2, W2>7 bias-corrected): {mid.sum()}')
    for lo, hi in [(3000, 3200), (3200, 3400), (3400, 3600), (3600, 3800), (3800, 4200), (4200, 5500)]:
        s = mid & (teff >= lo) & (teff < hi)
        cov_hl = np.mean(np.isfinite(hl['H_W2'](teff[s], mh[s])))
        say(f'  Teff {lo}-{hi}: n={s.sum():6d}  covered high-lat {cov_hl:.1%}  combined {np.mean(np.isfinite(loc[s])):.1%}')
    ak_new = RJCE_COEF * (cc['H_W2'] - loc)
    ak_rjce = RJCE_COEF * (cc['H_W2'] - RJCE_C0['H_W2'])
    say('  A_K(combined) - A_K(RJCE) median by Teff:')
    for lo, hi in [(3000, 3200), (3200, 3400), (3400, 3600), (3600, 3800), (3800, 4200), (4200, 4600), (4600, 5500)]:
        s = mid & (teff >= lo) & (teff < hi) & np.isfinite(ak_new)
        if s.sum():
            say(f'    {lo}-{hi}: n={s.sum():6d}  median={np.median(ak_new[s]-ak_rjce[s]):+.3f}')

    np.savez(os.path.join(outdir, 'anchor_dump.npz'), ti=ti, q=q, nref=nref, tt=tt, tm=tm,
             tlogg=logg[ti], l=l[ti], b=b[ti], w2=w2[ti], w1=w1[ti], ebv=ebv[ti], mu=mu[ti],
             mu_ref=np.nanmedian(np.where(okn, mu[rj], np.nan), axis=1), bulge=bulge,
             EHW2=E['H_W2'], sHW2=Esig['H_W2'], a0HW2=a0['H_W2'], a0JK=a0['J_Ks'], a0W12=a0['W1_W2'],
             hlHW2=hl['H_W2'](tt, tm), hlJK=hl['J_Ks'](tt, tm), alHW2=al['H_W2'](tt, tm),
             snr=f('snr')[ti])
    out = Table()
    out['teff'] = al['H_W2'].tcen
    for i in range(len(MH_BINS)):
        out[f'hw2_mh{al["H_W2"].mcen[i]:+.2f}'] = al['H_W2'].smooth[i]
        out[f'n_mh{al["H_W2"].mcen[i]:+.2f}'] = al['H_W2'].n[i]
    out.write(os.path.join(outdir, 'hw2_anchored_locus_grid.csv'), overwrite=True)
    import pickle
    with open(os.path.join(outdir, 'loci.pkl'), 'wb') as fh:
        pickle.dump({'hl': hl, 'al': al}, fh)
    log.close()


if __name__ == '__main__':
    main(*sys.argv[1:4])
