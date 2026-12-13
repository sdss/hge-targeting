"""Absolute A_K scale: k = A_Ks / E(H-W2) from red clump stars with Gaia parallaxes.

Color-excess ratios fix the shape of the extinction law but not its
normalisation; k (RJCE uses 0.918) needs stars of known luminosity.

  A_Ks = Ks - M_Ks(RC) - mu(parallax),   M_Ks(RC) = -1.60
  E(H-W2) from the high-latitude intrinsic-color loci (spectroscopic Teff, [M/H]).

Lessons from the first attempt (kept here because they decide the method):
  * Select the clump in the calibrated log g - Teff plane, where it is a tight,
    nearly flat band at log g ~2.4 and the RGB crosses it diagonally near
    4450-4600 K: cal log g 2.30-2.50, Teff 4600-5050 K. Unreddened stars with
    good parallaxes: M_Ks = -1.52 (with zp +0.025), robust sd 0.16, 4.5% off by
    > 0.5 mag; the Bovy+2014 cuts give sd 0.22 and 17% outliers (RGB/AGB leak).
  * APOGEE is magnitude limited. Where a reddened RC star would fall near the
    limit, only intrinsically brighter impostors survive and A_Ks is biased low
    (k came out ~0.07 with no cut; APOGEE "bulge RC" stars are 3 mag too bright
    to be RC). Keep only stars where a typical RC star at the star's parallax
    distance and E(H-W2) would have H well brighter than the limit (Hrc < cut).
    The cut uses parallax and colour only, never the star's own Ks.
  * Fit k as the slope of A_Ks vs E(H-W2) (robust, with an intercept that absorbs
    M_Ks / parallax zero-point offsets); parallax S/N > 10.

Remaining systematics: Gaia parallax zero point (a global +0.025 mas is assumed;
the true value depends on G, colour and position, and 0.015 mas changes k by up
to ~0.1 at E ~ 0.35), and residual selection.

Usage: python rc_calib.py <astra_raw.fits> <sfd_map_dir> <outdir> [cache.npz]
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'python'))
sys.path.insert(0, os.path.join(REPO, 'intrinsic_colors', 'pipeline'))

warnings.simplefilter('ignore')
RJCE = 0.918
MKS_RC, MH_RC = -1.52, -1.42
ZP = 0.025            # added to Gaia DR3 parallaxes (global approximation)


def build(path, mapdir, cache):
    if cache and os.path.exists(cache):
        return dict(np.load(cache))
    from rjce_trial import load, base_cuts
    from hgetargeting.extinction import load_loci, PhotFit
    t = load(path, mapdir)
    f = lambda k: np.array(t[k], float)
    good = base_cuts(t)
    ct, cg, feh = f('cal_teff'), f('cal_logg'), f('fe_h')
    rc = good & (cg >= 1.8) & (cg <= 3.0) & (ct > 4200) & (ct < 5200)        # broad; clump cut in main()
    rc &= np.isfinite(f('plx')) & np.isfinite(f('e_plx')) & np.isfinite(f('k_mag')) & np.isfinite(f('l'))
    loci = load_loci()
    w2c = PhotFit().correct_w2(f('w2_mag'))
    teff, mh = f('teff'), f('m_h_atm')
    ehw2 = f('h_mag') - w2c - loci['H_W2'].hl(teff, mh)
    ejk = f('j_mag') - f('k_mag') - loci['J_Ks'].hl(teff, mh)
    rc &= np.isfinite(ehw2)
    d = dict(ks=f('k_mag'), e_ks=f('e_k_mag'), g=f('g_mag'), plx=f('plx'), e_plx=f('e_plx'), l=f('l'), b=f('b'),
             teff=ct, feh=feh, logg=cg, ehw2=ehw2, ejk=ejk, ebv_sfd=f('ebv_sfd_map'))
    d = {k: v[rc] for k, v in d.items()}
    if cache:
        np.savez(cache, **d)
    return d


def robust_line(x, y, n_boot=200, seed=0):
    p = np.polyfit(x, y, 1)
    for _ in range(6):
        r = y - np.polyval(p, x)
        keep = np.abs(r) < 2.5 * 1.4826 * np.median(np.abs(r))
        p = np.polyfit(x[keep], y[keep], 1)
    rng = np.random.default_rng(seed)
    xs, ys = x[keep], y[keep]
    bs = [np.polyfit(xs[i], ys[i], 1)[0] for i in (rng.integers(0, len(xs), len(xs)) for _ in range(n_boot))]
    return p, np.std(bs), 1.4826 * np.median(np.abs(r))


def main(path, mapdir, outdir, cache=None):
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, 'rc_summary.txt'), 'w')

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + '\n')

    d = build(path, mapdir, cache)
    say(f"giants (cal log g 1.8-3.0, Teff 4200-5200): {len(d['ks'])}")
    plx = d['plx'] + ZP
    mu = 10 - 5 * np.log10(np.clip(plx, 1e-3, None))
    MK = d['ks'] - mu
    hi = (plx / d['e_plx'] > 20) & (d['ehw2'] < 0.1)
    say('\nM_Ks (unreddened, plx S/N>20) by cal log g:  median / robust sd')
    for lo in (1.8, 2.0, 2.2, 2.4, 2.6, 2.8):
        m = hi & (d['logg'] >= lo) & (d['logg'] < lo + 0.2)
        if m.sum() > 50:
            say(f'   {lo:.1f}-{lo+0.2:.1f}: n={m.sum():6d}  {np.median(MK[m]):+.2f} / {1.4826*np.median(np.abs(MK[m]-np.median(MK[m]))):.2f}')

    core = (d['logg'] >= 2.30) & (d['logg'] < 2.50) & (d['teff'] > 4600) & (d['teff'] < 5050)
    g = core & (plx / d['e_plx'] > 10) & (d['ehw2'] > -0.1) & (d['ehw2'] < 1.5)
    A = d['ks'] - MKS_RC - mu
    hrc = MH_RC + mu + 1.6 * 0.9 * d['ehw2']          # H of a typical RC star here
    say(f'\ncore RC with plx S/N > 10: {g.sum()}')
    say('\nk = slope of A_Ks vs E(H-W2), by selection-safety cut on predicted RC H magnitude:')
    rows = []
    for hcut in (99, 11.0, 10.5, 10.0, 9.5, 9.0, 8.5):
        s = g & (hrc < hcut)
        p, ek, sig = robust_line(d['ehw2'][s], A[s])
        bins = []
        for lo, hi_ in [(-0.1, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 1.5)]:
            m = s & (d['ehw2'] >= lo) & (d['ehw2'] < hi_)
            if m.sum() >= 20:
                bins.append(f'{np.median(d["ehw2"][m]):.2f}:{np.median(A[m]):.3f}({m.sum()})')
        rows.append((hcut, s.sum(), (s & (d['ehw2'] > 0.3)).sum(), p[0], ek, p[1]))
        say(f'   Hrc < {hcut:4.1f}: n={s.sum():6d}  E>0.3: {(s & (d["ehw2"] > 0.3)).sum():5d}  k = {p[0]:.3f} ± {ek:.3f}'
            f'  intercept {p[1]:+.3f}  scatter {sig:.3f} | median E: median A (n)  ' + ' '.join(bins))
    say('\nparallax zero-point sensitivity (Hrc < 9.5):')
    for zp in (0.010, 0.025, 0.040):
        pz = d['plx'] + zp
        muz = 10 - 5 * np.log10(np.clip(pz, 1e-3, None))
        Az = d['ks'] - MKS_RC - muz
        s = core & (pz / d['e_plx'] > 10) & (d['ehw2'] > -0.1) & (d['ehw2'] < 1.5) & (MH_RC + muz + 1.6 * 0.9 * d['ehw2'] < 9.5)
        p, ek, sig = robust_line(d['ehw2'][s], Az[s])
        say(f'   zp = +{zp:.3f} mas: k = {p[0]:.3f} ± {ek:.3f}, intercept {p[1]:+.3f}')

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    s = g & (hrc < 9.5)
    ax[0].scatter(d['ehw2'][s], A[s], s=1, alpha=0.2, color='0.5')
    xx = np.linspace(-0.1, 1.0, 10)
    p, ek, sig = robust_line(d['ehw2'][s], A[s])
    ax[0].plot(xx, RJCE * xx + p[1], 'C3', label='RJCE k = 0.918')
    ax[0].plot(xx, np.polyval(p, xx), 'C0', label=f'fit k = {p[0]:.2f}')
    ax[0].set(xlim=(-0.1, 0.9), ylim=(-0.5, 1.2), xlabel='E(H−W2)', ylabel='A_Ks = Ks − M_Ks(RC) − μ(ϖ)',
              title='Core red clump, ϖ/σ>10, predicted H_RC < 9.5')
    ax[0].legend(fontsize=8)
    r = np.array(rows[1:])
    ax[1].errorbar(r[:, 0], r[:, 3], r[:, 4], fmt='o')
    ax[1].axhline(RJCE, color='C3', label='RJCE')
    ax[1].set(xlabel='cut: predicted RC H magnitude <', ylabel='k = A_Ks / E(H−W2)',
              title='k vs magnitude-limit safety cut')
    ax[1].invert_xaxis(); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'rc_calib.png'), dpi=130)
    plt.close(fig)
    log.close()


if __name__ == '__main__':
    main(*sys.argv[1:5])
