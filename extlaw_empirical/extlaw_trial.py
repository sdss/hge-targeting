"""Problem 2, first trial: how does the near/mid-IR extinction law vary?

Every giant with a spectroscopic Teff and [M/H] has known intrinsic colors
(high-latitude loci only, Teff 3800-5200 K, so no anchor assumption enters).
Its color excesses E(c) = c_obs - C_c(Teff,[M/H]) in J-H, H-Ks, H-W1, W1-W2,
J-Ks give per-star color-excess ratios r_c = E(c)/E(H-W2).

  A. Global ratios vs E(H-W2) (curvature / nonlinearity), Teff and region;
     NIR ratio E(J-H)/E(H-Ks) converted to a power-law index alpha (A ~ lambda^-alpha).
  B. Maps of the ratios in ~0.9 deg HEALPix cells; chi2 of cell-to-cell variation.
  C. Spatial covariance of ratio residuals vs angular separation (star pairs
     < 2 deg, cell pairs to 40 deg), and along the line of sight (pairs at
     the same position but different distances).

Usage: python extlaw_trial.py <astra_raw.fits> <sfd_map_dir> <outdir>
"""
import os
import sys
import warnings

import healpy as hp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from scipy.optimize import brentq
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'python'))
sys.path.insert(0, os.path.join(REPO, 'intrinsic_colors', 'pipeline'))
from rjce_trial import load, colors, base_cuts, binned, W1_LIM  # noqa: E402
from anchor_trial import dist_mod  # noqa: E402
from hgetargeting.extinction import load_loci, PhotFit  # noqa: E402

warnings.simplefilter('ignore')
RCOLS = ['J_H', 'H_Ks', 'H_W1', 'W1_W2', 'J_Ks']
LAM = {'J': 1.235, 'H': 1.662, 'Ks': 2.159}          # 2MASS isophotal wavelengths (um)
EMIN = 0.30                                          # E(H-W2) for per-star ratios
NSIDE = 64


def alpha_from_nir(r):
    """Power-law index alpha (A ~ lambda^-alpha) from E(J-H)/E(H-Ks)."""
    f = lambda a: (LAM['J'] ** -a - LAM['H'] ** -a) / (LAM['H'] ** -a - LAM['Ks'] ** -a) - r
    try:
        return brentq(f, 0.5, 4.0)
    except ValueError:
        return np.nan


def unit(l, b):
    l, b = np.radians(l), np.radians(b)
    return np.c_[np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)]


def chord(deg):
    return 2 * np.sin(np.radians(deg) / 2)


def main(path, mapdir, outdir):
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, 'summary.txt'), 'w')

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + '\n')

    rs = lambda x: 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))

    # --- per-star color excesses ------------------------------------------
    t = load(path, mapdir)
    good = base_cuts(t)
    c = colors(t)
    f = lambda k: np.array(t[k], float)
    teff, mh, logg, l, b = f('teff'), f('m_h_atm'), f('logg'), f('l'), f('b')
    okpos = np.isfinite(l) & np.isfinite(b)
    l, b = np.nan_to_num(l), np.nan_to_num(b)
    h, w1, w2 = f('h_mag'), f('w1_mag'), f('w2_mag')
    pf = PhotFit()
    w2c = pf.correct_w2(w2)
    w1u = np.where(w1 > W1_LIM, w1, np.nan)
    col = {'J_H': c['J_H'], 'H_Ks': c['H_Ks'], 'J_Ks': c['J_Ks'], 'H_W1': h - w1u,
           'H_W2': h - w2c, 'W1_W2': w1u - w2c}
    loci = load_loci()
    E = {k: col[k] - loci[k].hl(teff, mh) for k in col}         # high-latitude loci only
    mu = dist_mod(teff, logg, h, col['H_W2'])
    sel = good & (teff >= 3800) & (teff < 5200) & np.isfinite(E['H_W2']) & np.isfinite(E['J_H']) \
        & np.isfinite(E['H_Ks']) & okpos
    say(f'giants 3800-5200 K with high-lat loci and J,H,Ks,W2: {sel.sum()}')
    say(f'  with E(H-W2) > {EMIN}: {(sel & (E["H_W2"] > EMIN)).sum()};  > 1.0: {(sel & (E["H_W2"] > 1)).sum()}')
    r = {k: E[k] / E['H_W2'] for k in RCOLS}
    eh = E['H_W2']
    lw = ((l + 180) % 360) - 180

    # --- A. global ratios --------------------------------------------------
    say('\nA. median E(c)/E(H-W2) by E(H-W2)   [robust sd of per-star ratio]')
    ebins = [0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0]
    say('   E(H-W2)      n    ' + '  '.join(f'{k:>14s}' for k in RCOLS) + '   E(JH)/E(HK)  alpha')
    glob = {k: [] for k in RCOLS}
    ecen = []
    for lo, hi in zip(ebins[:-1], ebins[1:]):
        s = sel & (eh >= lo) & (eh < hi)
        if s.sum() < 50:
            continue
        ecen.append(np.median(eh[s]))
        meds = {k: np.nanmedian(r[k][s]) for k in RCOLS}
        for k in RCOLS:
            glob[k].append(meds[k])
        nir = meds['J_H'] / meds['H_Ks']
        say(f'   {lo:4.2f}-{hi:4.2f} {s.sum():6d}  ' + '  '.join(f'{meds[k]:6.3f} [{rs(r[k][s]):.3f}]' for k in RCOLS)
            + f'   {nir:6.3f}  {alpha_from_nir(nir):5.2f}')
    ecen = np.array(ecen)
    glob = {k: np.array(v) for k, v in glob.items()}

    base = sel & (eh > EMIN)
    say('\n   by Teff, 0.4 < E(H-W2) < 1.2 (SED/bandpass + locus effects):')
    for lo in range(3800, 5200, 200):
        s = sel & (eh > 0.4) & (eh < 1.2) & (teff >= lo) & (teff < lo + 200)
        if s.sum() > 50:
            say(f'   {lo}-{lo+200}: n={s.sum():6d}  ' + '  '.join(f'{k}={np.nanmedian(r[k][s]):.3f}' for k in RCOLS[:3]))
    say('\n   by region, 0.4 < E(H-W2) < 1.2:')
    regions = [('bulge |l|<10,|b|<10', (np.abs(lw) < 10) & (np.abs(b) < 10)),
               ('inner disk 10<|l|<30', (np.abs(lw) >= 10) & (np.abs(lw) < 30) & (np.abs(b) < 5)),
               ('mid disk 30<|l|<70', (np.abs(lw) >= 30) & (np.abs(lw) < 70) & (np.abs(b) < 5)),
               ('outer disk |l|>70', (np.abs(lw) >= 70) & (np.abs(b) < 5)),
               ('high lat |b|>5', np.abs(b) >= 5)]
    for name, m in regions:
        s = sel & (eh > 0.4) & (eh < 1.2) & m
        if s.sum() > 50:
            nir = np.nanmedian(r['J_H'][s]) / np.nanmedian(r['H_Ks'][s])
            say(f'   {name:22s} n={s.sum():6d}  ' + '  '.join(f'{k}={np.nanmedian(r[k][s]):.3f}' for k in RCOLS[:3])
                + f'  E(JH)/E(HK)={nir:.3f} alpha={alpha_from_nir(nir):.2f}')

    # residuals: remove the global E-trend and the Teff trend
    dr = {}
    for k in RCOLS:
        trend = np.interp(eh, ecen, glob[k])
        d = r[k] - trend
        tb = np.arange(3800, 5250, 100)
        for lo in tb[:-1]:
            s = base & (teff >= lo) & (teff < lo + 100) & np.isfinite(d)
            if s.sum() > 30:
                d[(teff >= lo) & (teff < lo + 100)] -= np.median(d[s])
        dr[k] = np.where(base, d, np.nan)

    # --- B. maps -----------------------------------------------------------
    pix = hp.ang2pix(NSIDE, l, b, lonlat=True)
    say(f'\nB. HEALPix nside={NSIDE} cells ({hp.nside2resol(NSIDE, arcmin=True)/60:.2f} deg), stars with E(H-W2)>{EMIN}, n>=15:')
    cells = {}
    for k in ['J_H', 'H_Ks', 'H_W1']:
        s = base & np.isfinite(dr[k])
        up, inv = np.unique(pix[s], return_inverse=True)
        n = np.bincount(inv)
        med = np.array([np.median(dr[k][s][inv == i]) for i in range(len(up))])
        err = np.array([1.2533 * rs(dr[k][s][inv == i]) / np.sqrt(n[i]) for i in range(len(up))])
        ok = n >= 15
        chi2 = np.sum((med[ok] / err[ok]) ** 2) / ok.sum()
        intr = np.sqrt(max(np.var(med[ok]) - np.mean(err[ok] ** 2), 0))
        cells[k] = (up[ok], med[ok], err[ok], n[ok])
        say(f'   {k}: {ok.sum()} cells; chi2/dof of cell medians about zero = {chi2:.2f};'
            f' cell sd {np.std(med[ok]):.3f}, mean error {np.sqrt(np.mean(err[ok]**2)):.3f},'
            f' implied real cell-to-cell sd {intr:.3f}')
    # NIR alpha per cell (ratio of the two medians, using absolute ratios)
    s = base & np.isfinite(r['J_H']) & np.isfinite(r['H_Ks'])
    up, inv = np.unique(pix[s], return_inverse=True)
    n = np.bincount(inv)
    nir_cell = np.array([np.median(r['J_H'][s][inv == i]) / np.median(r['H_Ks'][s][inv == i]) for i in range(len(up))])
    ok = n >= 15
    alph = np.array([alpha_from_nir(x) for x in nir_cell[ok]])
    cl, cb = hp.pix2ang(NSIDE, up[ok], lonlat=True)
    cl = ((cl + 180) % 360) - 180
    say(f'   NIR alpha per cell: median {np.nanmedian(alph):.2f}, 16-84% [{np.nanpercentile(alph,16):.2f}, {np.nanpercentile(alph,84):.2f}]')
    say('   alpha vs longitude (cells, median):  ' + '  '.join(
        f'{lo}..{lo+20}:{np.nanmedian(alph[(cl >= lo) & (cl < lo + 20)]):.2f}({((cl >= lo) & (cl < lo + 20)).sum()})'
        for lo in range(-100, 240, 20) if ((cl >= lo) & (cl < lo + 20)).sum() >= 5))

    # --- C. spatial covariance --------------------------------------------
    say('\nC. covariance of ratio residuals between pairs vs separation  [x1e-3]  (corr = cov / total var)')
    xyz = unit(l, b)
    groups = hp.ang2pix(4, l, b, lonlat=True) % 30          # jackknife groups
    sepbins_arcmin = [0, 1, 3, 10, 30, 60, 120]
    out_cov = {}
    for k in ['J_H', 'H_Ks', 'H_W1']:
        s = np.where(base & np.isfinite(dr[k]))[0]
        d = dr[k][s] - np.mean(dr[k][s])
        var = np.var(d)
        tree = cKDTree(xyz[s])
        pr = tree.query_pairs(chord(sepbins_arcmin[-1] / 60.), output_type='ndarray')
        i, j = pr[:, 0], pr[:, 1]
        sep = np.degrees(2 * np.arcsin(np.linalg.norm(xyz[s][i] - xyz[s][j], axis=1) / 2)) * 60
        prod = d[i] * d[j]
        dmu = np.abs(mu[s][i] - mu[s][j])
        g = groups[s][i]
        rows = []
        for lo, hi in zip(sepbins_arcmin[:-1], sepbins_arcmin[1:]):
            m = (sep >= lo) & (sep < hi)
            if m.sum() < 100:
                continue
            cv = prod[m].mean()
            jk = np.array([prod[m & (g != q)].mean() for q in range(30)])
            e = np.sqrt(29 / 30 * np.sum((jk - jk.mean()) ** 2))
            near = m & (dmu < 0.5)
            far = m & (dmu > 1.0)
            rows.append((lo, hi, m.sum(), cv, e, prod[near].mean() if near.sum() > 50 else np.nan,
                         prod[far].mean() if far.sum() > 50 else np.nan))
        # large scales from cell medians
        up_, med_, err_, n_ = cells[k]
        cxyz = unit(*hp.pix2ang(NSIDE, up_, lonlat=True))
        ctree = cKDTree(cxyz)
        cp = ctree.query_pairs(chord(40.), output_type='ndarray')
        csep = np.degrees(2 * np.arcsin(np.linalg.norm(cxyz[cp[:, 0]] - cxyz[cp[:, 1]], axis=1) / 2))
        cprod = (med_[cp[:, 0]] - med_.mean()) * (med_[cp[:, 1]] - med_.mean())
        crow = []
        for lo, hi in [(0.8, 2), (2, 5), (5, 10), (10, 20), (20, 40)]:
            m = (csep >= lo) & (csep < hi)
            if m.sum() > 30:
                crow.append((lo, hi, m.sum(), cprod[m].mean()))
        out_cov[k] = (rows, crow, var)
        say(f'  {k}: total per-star var {var*1e3:.2f}; star pairs: '
            + '  '.join(f"{lo}-{hi}': {cv*1e3:+.2f}±{e*1e3:.2f} (same-dist {nr*1e3:+.2f}, diff-dist {fr*1e3:+.2f})"
                        for lo, hi, n_p, cv, e, nr, fr in rows))
        say(f'      cell pairs (cov of cell medians): ' + '  '.join(f'{lo}-{hi} deg: {cv*1e3:+.2f}' for lo, hi, n_p, cv in crow))

    # --- plots ---------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax = axes[0, 0]
    for k, colr in zip(['J_H', 'H_Ks', 'H_W1'], ['C0', 'C1', 'C2']):
        cen, med, sig, nn = binned(eh[sel], r[k][sel], np.arange(0.3, 3.01, 0.1), minn=30)
        ax.plot(cen, med, 'o-', ms=3, color=colr, label=f'E({k.replace("_", "−")})/E(H−W2)')
        ax.fill_between(cen, med - sig / np.sqrt(nn), med + sig / np.sqrt(nn), color=colr, alpha=0.3)
    ax.set(xlabel='E(H−W2)', ylabel='color-excess ratio', title='A. Ratios vs extinction (all giants 3800–5200 K)')
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    up_, med_, err_, n_ = cells['J_H']
    ll, bb = hp.pix2ang(NSIDE, up_, lonlat=True)
    ll = ((ll + 180) % 360) - 180
    sc = ax.scatter(ll, bb, c=med_, s=12, cmap='RdBu_r', vmin=-0.1, vmax=0.1)
    plt.colorbar(sc, ax=ax, label='Δ[E(J−H)/E(H−W2)] (cell median)')
    ax.set(xlim=(250, -110), ylim=(-12, 12), xlabel='l (deg)', ylabel='b (deg)', title='B. J−H ratio residual map')
    ax = axes[1, 0]
    ax.scatter(cl, alph, s=8, color='0.4')
    ax.set(xlim=(250, -110), ylim=(0.8, 3.0), xlabel='l (deg)', ylabel='NIR power-law α from E(J−H)/E(H−Ks)',
           title='B. NIR α per cell (|b| any)')
    ax.axhline(np.nanmedian(alph), color='C3', lw=1)
    ax = axes[1, 1]
    for k, colr in zip(['J_H', 'H_Ks', 'H_W1'], ['C0', 'C1', 'C2']):
        rows, crow, var = out_cov[k]
        x = [np.sqrt(max(lo, 0.3) * hi) / 60 for lo, hi, *_ in rows] + [np.sqrt(lo * hi) for lo, hi, *_ in crow]
        y = [cv / var for *_, cv, e, nr, fr in rows] + [cv / var for *_, cv in crow]
        ax.plot(x, y, 'o-', color=colr, ms=4, label=k.replace('_', '−'))
    ax.axhline(0, color='k', lw=0.5)
    ax.set(xscale='log', xlabel='separation (deg)', ylabel='covariance / per-star variance',
           title='C. Spatial correlation of ratio residuals')
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'extlaw_trial.png'), dpi=130)
    plt.close(fig)

    keep = Table({'l': l[sel], 'b': b[sel], 'teff': teff[sel], 'mh': mh[sel], 'logg': logg[sel], 'mu': mu[sel],
                  **{f'E_{k}': E[k][sel] for k in col}})
    keep.write(os.path.join(outdir, 'excess_table.fits'), overwrite=True)
    log.close()


if __name__ == '__main__':
    main(*sys.argv[1:4])
