"""Separate real extinction-law variation from photometric / locus systematics.

Reads excess_table.fits from extlaw_trial.py.

T1  Photometric floor: for low-extinction stars (E(H-W2) < 0.1) the color
    residuals c_obs - locus cannot come from the extinction law. Their pair
    covariance vs separation (mag^2) is the floor from 2MASS / unWISE
    calibration patterns and field-level locus errors.
T2  Scaling with extinction: a law variation makes the excess residual
    dE_c = E_c - <ratio> E(H-W2) grow in proportion to E(H-W2); a zero-point
    pattern makes it constant. Pair covariance of dE_c (mag^2) in E bins.
T3  The Teff trend of E(J-H)/E(H-W2): at fixed distance and region, and vs
    log g at fixed Teff (RC vs RGB), to tell locus errors from real effects.

Usage: python systematics_check.py <excess_table.fits> <outdir>
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

warnings.simplefilter('ignore')
COLS = ['J_H', 'H_Ks', 'H_W1']
SEPS = [0, 1, 3, 10, 30, 60, 120]      # arcmin


def unit(l, b):
    l, b = np.radians(l), np.radians(b)
    return np.c_[np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)]


def pair_cov(xyz, v, seps=SEPS, extra=None):
    """Mean product of v_i v_j for pairs in separation bins (v already centred)."""
    tree = cKDTree(xyz)
    pr = tree.query_pairs(2 * np.sin(np.radians(seps[-1] / 60.) / 2), output_type='ndarray')
    if len(pr) == 0:
        return []
    i, j = pr[:, 0], pr[:, 1]
    sep = np.degrees(2 * np.arcsin(np.linalg.norm(xyz[i] - xyz[j], axis=1) / 2)) * 60
    prod = v[i] * v[j]
    out = []
    for lo, hi in zip(seps[:-1], seps[1:]):
        m = (sep >= lo) & (sep < hi)
        if extra is not None:
            m &= extra(i, j)
        out.append((lo, hi, m.sum(), prod[m].mean() if m.sum() > 50 else np.nan))
    return out


def main(path, outdir):
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, 'systematics.txt'), 'w')

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + '\n')

    t = Table.read(path)
    g = lambda k: np.array(t[k], float)
    l, b, teff, mh, logg, mu = g('l'), g('b'), g('teff'), g('mh'), g('logg'), g('mu')
    eh = g('E_H_W2')
    E = {k: g(f'E_{k}') for k in COLS}
    xyz = unit(l, b)
    lw = ((l + 180) % 360) - 180

    # global ratios (median over E(H-W2) > 0.3)
    hi = eh > 0.3
    R = {k: np.nanmedian(E[k][hi] / eh[hi]) for k in COLS}
    say('global ratios E(c)/E(H-W2), E(H-W2)>0.3: ' + '  '.join(f'{k}={R[k]:.3f}' for k in COLS))

    # --- T1 + T2: covariance of excess residuals (mag^2 x 1e4) ----------------
    say('\nT1/T2. pair covariance of excess residual dE = E_c - R_c E(H-W2)  [mag^2 x 1e4]')
    say('       (low-E row = photometric/locus floor; law variation grows as E(H-W2)^2)')
    ebins = [(-0.05, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 3.0)]
    res = {}
    for k in COLS:
        dE = E[k] - R[k] * eh
        say(f'  {k}:')
        res[k] = []
        for lo, hi_ in ebins:
            s = np.where((eh >= lo) & (eh < hi_) & np.isfinite(dE))[0]
            if len(s) < 200:
                continue
            # subsample big bins for speed
            if len(s) > 150000:
                s = np.random.default_rng(0).choice(s, 150000, replace=False)
            v = dE[s] - np.median(dE[s])
            # remove Teff-dependent offsets (locus) within the bin
            for tlo in range(3800, 5200, 100):
                m = (teff[s] >= tlo) & (teff[s] < tlo + 100)
                if m.sum() > 20:
                    v[m] -= np.median(v[m])
            pc = pair_cov(xyz[s], v)
            em = np.median(eh[s])
            res[k].append((em, pc, np.var(v)))
            say(f'    E(H-W2) {lo:5.2f}-{hi_:4.2f} (median {em:.2f}, n={len(s):6d}, var {np.var(v)*1e4:6.1f}): '
                + '  '.join(f"{a}-{c}': {cv*1e4:+5.1f}" for a, c, n, cv in pc))
    say('\n  ratio of high-E to low-E small-scale (<3\') covariance, and E^2 scaling it would need for pure law variation:')
    for k in COLS:
        rows = res[k]
        lowc = np.nanmean([cv for a, c, n, cv in rows[0][1] if c <= 3])
        for em, pc, var in rows[1:]:
            cv = np.nanmean([x for a, c, n, x in pc if c <= 3])
            say(f'    {k}: E~{em:.2f}: cov {cv*1e4:+.1f} vs floor {lowc*1e4:+.1f}  -> excess over floor {((cv-lowc)*1e4):+.1f};'
                f'  as fractional ratio sd: {np.sqrt(max(cv-lowc,0))/(R[k]*em):.3f}')

    # --- T3: Teff trend --------------------------------------------------------
    say('\nT3. E(J-H)/E(H-W2) vs Teff, 0.4 < E(H-W2) < 1.2')
    base = (eh > 0.4) & (eh < 1.2)
    rjh = E['J_H'] / eh
    for lab, m in [('all', np.ones_like(base)),
                   ('outer disk |l|>70, |b|<5', (np.abs(lw) > 70) & (np.abs(b) < 5)),
                   ('mid disk 30<|l|<70', (np.abs(lw) > 30) & (np.abs(lw) < 70) & (np.abs(b) < 5))]:
        cells = []
        for tlo in range(3800, 5200, 200):
            s = base & m & (teff >= tlo) & (teff < tlo + 200)
            cells.append(f'{tlo}:{np.median(rjh[s]):.3f}({s.sum()})' if s.sum() > 40 else f'{tlo}:  -  ')
        say(f'   {lab:26s} ' + '  '.join(cells))
    say('   at fixed distance modulus (all regions):')
    for mlo in (10, 11, 12, 13):
        cells = []
        for tlo in range(3800, 5200, 200):
            s = base & (mu >= mlo) & (mu < mlo + 1) & (teff >= tlo) & (teff < tlo + 200)
            cells.append(f'{tlo}:{np.median(rjh[s]):.3f}({s.sum()})' if s.sum() > 40 else f'{tlo}:  -  ')
        say(f'     mu {mlo}-{mlo+1}: ' + '  '.join(cells))
    say('   vs log g at fixed Teff (RC ~ 2.3-2.6 vs RGB):')
    for tlo in (4600, 4800):
        cells = []
        for glo, ghi in [(1.5, 2.2), (2.2, 2.6), (2.6, 3.0), (3.0, 3.5)]:
            s = base & (teff >= tlo) & (teff < tlo + 200) & (logg >= glo) & (logg < ghi)
            cells.append(f'logg {glo}-{ghi}:{np.median(rjh[s]):.3f}({s.sum()})' if s.sum() > 40 else f'logg {glo}-{ghi}: -')
        say(f'     Teff {tlo}-{tlo+200}: ' + '  '.join(cells))
    say('   same Teff dependence in LOW-extinction stars? median J-H residual (mag) vs Teff, E(H-W2)<0.05:')
    s0 = eh < 0.05
    say('     ' + '  '.join(f'{tlo}:{np.median(E["J_H"][s0 & (teff >= tlo) & (teff < tlo + 200)]):+.3f}'
                          for tlo in range(3800, 5200, 200)))

    # --- plot -------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, k in zip(axes, COLS):
        for em, pc, var in res[k]:
            x = [np.sqrt(max(a, 0.3) * c) for a, c, n, cv in pc]
            y = [cv * 1e4 for a, c, n, cv in pc]
            ax.plot(x, y, 'o-', ms=3, label=f'E(H−W2)≈{em:.2f}')
        ax.axhline(0, color='k', lw=0.5)
        ax.set(xscale='log', xlabel='separation (arcmin)', ylabel='pair covariance of ΔE (mag² ×10⁴)',
               title=f'{k.replace("_", "−")} excess residuals')
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'systematics_check.png'), dpi=130)
    plt.close(fig)
    log.close()


if __name__ == '__main__':
    main(*sys.argv[1:3])
