"""Basic trial of a Teff-dependent RJCE (option C, step 0).

1. Clean, deduplicated APOGEE/MWM giants from the trimmed Astra ASPCAP table.
2. Low-extinction calibration sample (SFD E(B-V) < 0.03): measure the
   intrinsic H-W2, H-[4.5] etc. as a function of Teff and [M/H].
3. Midplane giants: compare A_K from the flat RJCE color with A_K from the
   Teff-dependent locus, and use J-Ks as an independent check.

Usage: python rjce_trial.py <astra_trim.fits> <sfd_map_dir> <outdir>
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table

RJCE_COEF = 0.918          # A_Ks / E(H - [4.5]) (Majewski+11)
RJCE_C0 = {'H_W2': 0.05, 'H_I2': 0.08}   # flat intrinsic colors used for WISE / IRAC
SFD_EXT = {               # A_band / E(B-V)_SFD (Schlafly & Finkbeiner 2011, Rv=3.1)
    'J': 0.723, 'H': 0.460, 'Ks': 0.310, 'W1': 0.180, 'W2': 0.160, 'I2': 0.150}
MH_BINS = [(-2.5, -1.0), (-1.0, -0.5), (-0.5, -0.2), (-0.2, 0.1), (0.1, 0.6)]


# ----------------------------------------------------------------------------
def sfd_ebv(l, b, mapdir):
    """Nearest-pixel SFD E(B-V) from the 4096^2 Lambert polar maps."""
    l = np.radians(np.asarray(l, float))
    b = np.radians(np.asarray(b, float))
    ebv = np.full(l.shape, np.nan)
    for hemi, n in (('ngp', 1), ('sgp', -1)):
        sel = (b >= 0) if n == 1 else (b < 0)
        if not sel.any():
            continue
        img = fits.getdata(os.path.join(mapdir, f'SFD_dust_4096_{hemi}.fits'))
        scale, crpix = 2048, 2048.5
        r = np.sqrt(1 - n * np.sin(b[sel]))
        x = r * np.cos(l[sel]) * scale + crpix - 1
        y = -n * r * np.sin(l[sel]) * scale + crpix - 1
        xi = np.clip(np.round(x).astype(int), 0, 4095)
        yi = np.clip(np.round(y).astype(int), 0, 4095)
        ebv[sel] = img[yi, xi]
    return ebv


def load(path, mapdir):
    t = Table.read(path)
    # one row per star: highest S/N
    snr = np.nan_to_num(np.array(t['snr'], float), nan=-1)
    order = np.lexsort((-snr, np.array(t['sdss_id'])))
    t = t[order]
    _, first = np.unique(np.array(t['sdss_id']), return_index=True)
    t = t[first]
    t['ebv_sfd_map'] = sfd_ebv(t['l'], t['b'], mapdir)
    for c in ['j_mag', 'h_mag', 'k_mag', 'w1_mag', 'w2_mag', 'mag4_5']:
        v = np.array(t[c], float)
        v[(v < -100) | (v > 50)] = np.nan      # -9999 / 99.999 sentinels
        t[c] = v
    return t


def colors(t):
    c = {}
    c['H_W2'] = t['h_mag'] - t['w2_mag']
    c['H_I2'] = t['h_mag'] - t['mag4_5']
    c['H_W1'] = t['h_mag'] - t['w1_mag']
    c['W1_W2'] = t['w1_mag'] - t['w2_mag']
    c['J_Ks'] = t['j_mag'] - t['k_mag']
    c['J_H'] = t['j_mag'] - t['h_mag']
    c['H_Ks'] = t['h_mag'] - t['k_mag']
    c['W2_I2'] = t['w2_mag'] - t['mag4_5']
    return {k: np.array(v, float) for k, v in c.items()}


BANDS = {'H_W2': ('H', 'W2'), 'H_I2': ('H', 'I2'), 'H_W1': ('H', 'W1'),
         'W1_W2': ('W1', 'W2'), 'J_Ks': ('J', 'Ks'), 'J_H': ('J', 'H'),
         'H_Ks': ('H', 'Ks'), 'W2_I2': ('W2', 'I2')}


def base_cuts(t):
    f = lambda c: np.array(t[c], float)
    good = (~np.array(t['flag_bad'])) & (f('snr') > 70)
    good &= np.isfinite(f('teff')) & np.isfinite(f('logg')) & np.isfinite(f('m_h_atm'))
    good &= (f('logg') < 3.5) & (f('teff') > 3000) & (f('teff') < 5500)   # giants
    good &= (f('e_h_mag') < 0.05) & (f('e_j_mag') < 0.05) & (f('e_k_mag') < 0.05)
    good &= (f('e_w2_mag') < 0.05) & (f('w2_frac') > 0.9) & (f('w1_frac') > 0.9)
    good &= (f('e_w1_mag') < 0.05)
    return good


# unWISE bright-star limits (measured in this trial: bias < 0.01 mag fainter than these)
W1_LIM, W2_LIM = 8.5, 8.0


# ----------------------------------------------------------------------------
class Locus:
    """Binned intrinsic-color locus in (Teff, [M/H]); no extrapolation."""

    def __init__(self, teff, mh, y, tstep=100, tmin=3000, tmax=5500, minn=15):
        self.edges = np.arange(tmin, tmax + tstep, tstep)
        self.tcen = 0.5 * (self.edges[:-1] + self.edges[1:])
        nt, nm = len(self.tcen), len(MH_BINS)
        self.med = np.full((nm, nt), np.nan)
        self.sig = np.full((nm, nt), np.nan)
        self.n = np.zeros((nm, nt), int)
        self.mcen = np.zeros(nm)
        ok = np.isfinite(y) & np.isfinite(teff) & np.isfinite(mh)
        for i, (lo, hi) in enumerate(MH_BINS):
            sm = ok & (mh >= lo) & (mh < hi)
            self.mcen[i] = np.median(mh[sm]) if sm.any() else 0.5 * (lo + hi)
            for j in range(nt):
                s = sm & (teff >= self.edges[j]) & (teff < self.edges[j + 1])
                self.n[i, j] = s.sum()
                if s.sum() >= minn:
                    v = y[s]
                    m = np.median(v)
                    r = 1.4826 * np.median(np.abs(v - m))
                    v = v[np.abs(v - m) < 4 * r] if r > 0 else v   # clip outliers
                    self.med[i, j] = np.median(v)
                    self.sig[i, j] = 1.4826 * np.median(np.abs(v - np.median(v)))
        # light smoothing along Teff (n-weighted 3-bin mean), keeps NaN holes
        sm = self.med.copy()
        for i in range(nm):
            for j in range(nt):
                if not np.isfinite(self.med[i, j]):
                    continue
                js = [k for k in (j - 1, j, j + 1) if 0 <= k < nt and np.isfinite(self.med[i, k])]
                w = self.n[i, js].astype(float)
                sm[i, j] = np.sum(self.med[i, js] * w) / w.sum()
        self.smooth = sm

    def _interp_t(self, i, teff):
        row = self.smooth[i]
        good = np.isfinite(row)
        out = np.full(teff.shape, np.nan)
        if good.sum() < 2:
            return out
        tc = self.tcen[good]
        inside = (teff >= tc.min()) & (teff <= tc.max())
        out[inside] = np.interp(teff[inside], tc, row[good])
        # only valid inside the contiguous covered range
        return out

    def __call__(self, teff, mh):
        teff = np.asarray(teff, float)
        mh = np.clip(np.asarray(mh, float), self.mcen[0], self.mcen[-1])
        vals = np.array([self._interp_t(i, teff) for i in range(len(self.mcen))])
        out = np.full(teff.shape, np.nan)
        k = np.clip(np.searchsorted(self.mcen, mh) - 1, 0, len(self.mcen) - 2)
        idx = np.arange(len(teff))
        lo, hi = vals[k, idx], vals[k + 1, idx]
        w = (mh - self.mcen[k]) / (self.mcen[k + 1] - self.mcen[k])
        both = np.isfinite(lo) & np.isfinite(hi)
        out[both] = (1 - w[both]) * lo[both] + w[both] * hi[both]
        # if only one neighbouring [M/H] bin is covered, use it when close in [M/H]
        only_lo = np.isfinite(lo) & ~np.isfinite(hi) & (w < 0.5)
        only_hi = ~np.isfinite(lo) & np.isfinite(hi) & (w >= 0.5)
        out[only_lo] = lo[only_lo]
        out[only_hi] = hi[only_hi]
        return out


def binned(x, y, edges, minn=15):
    cen, med, sig, n = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (x >= lo) & (x < hi) & np.isfinite(y)
        if s.sum() < minn:
            continue
        cen.append(0.5 * (lo + hi))
        med.append(np.median(y[s]))
        sig.append(1.4826 * np.median(np.abs(y[s] - np.median(y[s]))))
        n.append(s.sum())
    return np.array(cen), np.array(med), np.array(sig), np.array(n)


# ----------------------------------------------------------------------------
def main(path, mapdir, outdir):
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, 'summary.txt'), 'w')

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + '\n')

    t = load(path, mapdir)
    say('unique stars:', len(t))
    good = base_cuts(t)
    say('clean giants (logg<3.5, 3000<Teff<5500, S/N>70, good 2MASS+unWISE):', good.sum())
    c = colors(t)
    teff = np.array(t['teff'], float)
    mh = np.array(t['m_h_atm'], float)
    ebv = np.array(t['ebv_sfd_map'], float)
    b = np.array(t['b'], float)
    w1 = np.array(t['w1_mag'], float)
    w2 = np.array(t['w2_mag'], float)

    # dereddened colors for the calibration sample (tiny correction)
    c0 = {k: v - ebv * (SFD_EXT[BANDS[k][0]] - SFD_EXT[BANDS[k][1]])
          for k, v in c.items()}
    cal = good & (ebv < 0.03) & (np.abs(b) > 10)
    say('calibration sample (SFD E(B-V)<0.03, |b|>10):', cal.sum())

    # --- 1. unWISE bright-star bias ---------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, k, mag, band in ((axes[0], 'H_W2', w2, 'W2'), (axes[1], 'H_W1', w1, 'W1')):
        ref = Locus(teff[cal & (mag > 9.5)], mh[cal & (mag > 9.5)], c0[k][cal & (mag > 9.5)])
        res = c0[k] - ref(teff, mh)
        s = cal & np.isfinite(res)
        cen, med, sig, n = binned(mag[s], res[s], np.arange(5.0, 12.5, 0.25))
        say(f'\n{k} residual from faint-star locus vs {band}:')
        for row in zip(cen, med, sig, n):
            if row[0] < 9.0:
                say('  %s=%5.2f  bias=%+.3f  sig=%.3f  n=%d' % ((band,) + row))
        ax.scatter(mag[s], res[s], s=1, alpha=0.1, color='0.5', rasterized=True)
        ax.plot(cen, med, 'o-', color='C3', ms=3)
        ax.axhline(0, color='k', lw=0.5)
        ax.axvline(W2_LIM if band == 'W2' else W1_LIM, color='C0', ls='--')
        ax.set(xlabel=f'unWISE {band}', ylabel=f'{k.replace("_", "−")} − locus',
               ylim=(-0.35, 0.3), title=f'unWISE {band} bright-star bias (low-ext giants)')
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'unwise_bright_bias.png'), dpi=130)
    plt.close(fig)

    w_ok = (w2 > W2_LIM)
    w1_ok = (w1 > W1_LIM)
    calc = cal & w_ok
    edges = np.arange(3000, 5550, 100)
    say(f'\ncalibration stars with W2>{W2_LIM}:', calc.sum())
    say('  Teff (bin start): n  ->',
        ', '.join(f'{int(e)}:{(calc & (teff >= e) & (teff < e + 100)).sum()}' for e in edges[:-1]))

    # --- 2. intrinsic loci -------------------------------------------------
    loci = {}
    for k in ['H_W2', 'H_W1', 'W1_W2', 'J_Ks', 'J_H', 'H_Ks', 'H_I2']:
        s = calc & np.isfinite(c0[k])
        if k in ('H_W1', 'W1_W2'):
            s &= w1_ok
        if s.sum() < 200:
            say(f'{k}: only {s.sum()} calibration stars, skipped')
            continue
        loci[k] = Locus(teff[s], mh[s], c0[k][s])
        res = c0[k][s] - loci[k](teff[s], mh[s])
        rs = 1.4826 * np.nanmedian(np.abs(res))
        say(f'{k}: n={s.sum()}  robust scatter about locus = {rs:.3f}')

    say('\nIntrinsic (H-W2)0 locus [smoothed median (n)] by [M/H] bin:')
    L = loci['H_W2']
    for i, (lo, hi) in enumerate(MH_BINS):
        cells = [f'{int(tc)}:{L.smooth[i, j]:+.3f}({L.n[i, j]})'
                 for j, tc in enumerate(L.tcen) if np.isfinite(L.smooth[i, j]) and j % 2 == 0]
        say(f'  [M/H] {lo:+.1f}..{hi:+.1f} (med {L.mcen[i]:+.2f}): ' + '  '.join(cells))

    keys = ['H_W2', 'H_W1', 'W1_W2', 'J_Ks']
    fig, axes = plt.subplots(len(keys), 1, figsize=(7, 2.9 * len(keys)), sharex=True)
    cmap = plt.get_cmap('viridis')
    for ax, k in zip(axes, keys):
        s = calc & np.isfinite(c0[k]) & ((w1_ok) if k in ('H_W1', 'W1_W2') else True)
        ax.scatter(teff[s], c0[k][s], c=mh[s], s=2, alpha=0.35, cmap='viridis',
                   vmin=-2, vmax=0.5, rasterized=True)
        Lk = loci[k]
        for i in range(len(MH_BINS)):
            col = cmap((np.clip(Lk.mcen[i], -2, 0.5) + 2) / 2.5)
            ax.plot(Lk.tcen, Lk.smooth[i], color='k', lw=3.2)
            ax.plot(Lk.tcen, Lk.smooth[i], color=col, lw=2, label=f'[M/H]≈{Lk.mcen[i]:+.2f}')
        if k in RJCE_C0:
            ax.axhline(RJCE_C0[k], color='r', ls='--', lw=1.5, label='RJCE constant (0.05)')
        lo, hi = np.nanpercentile(c0[k][s], [0.5, 99.7])
        ax.set_ylim(lo - 0.05, hi + 0.05)
        ax.set_ylabel(f'({k.replace("_", "−")})₀')
        ax.invert_xaxis() if ax is axes[0] else None
    axes[0].legend(fontsize=7, ncol=3)
    axes[0].set_title(f'Low-extinction giants (SFD E(B−V)<0.03, W2>{W2_LIM}, W1>{W1_LIM})')
    axes[-1].set_xlabel('ASPCAP Teff (K)')
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'locus.png'), dpi=130)
    plt.close(fig)

    # --- 3. W2 vs GLIMPSE [4.5] in the midplane ---------------------------
    s = good & (np.abs(b) < 2) & np.isfinite(c['W2_I2'])
    cen, med, sig, n = binned(w2[s], c['W2_I2'][s], np.arange(5.0, 12.6, 0.5))
    say('\nW2 - [4.5] vs W2 (midplane giants, GLIMPSE matched):')
    for row in zip(cen, med, sig, n):
        say('  W2=%5.2f  med=%+.3f  sig=%.3f  n=%d' % row)

    # --- 4. midplane comparison -------------------------------------------
    mid = good & (np.abs(b) < 2) & w_ok
    say(f'\nmidplane giants (|b|<2, W2>{W2_LIM}):', mid.sum())
    loc = loci['H_W2'](teff, mh)
    cov = mid & np.isfinite(loc)
    say(f'  covered by calibrated locus: {cov.sum()} ({cov.sum() / mid.sum():.1%})')
    for lo, hi in [(3000, 3400), (3400, 3600), (3600, 3800), (3800, 4200), (4200, 5500)]:
        s = mid & (teff >= lo) & (teff < hi)
        say(f'    Teff {lo}-{hi}: n={s.sum():6d}  covered={np.mean(np.isfinite(loc[s])):.1%}')
    ak_rjce = RJCE_COEF * (c['H_W2'] - RJCE_C0['H_W2'])
    ak_new = RJCE_COEF * (c['H_W2'] - loc)
    dak = ak_new - ak_rjce
    say('  A_K(new) - A_K(RJCE):')
    for lo, hi in [(3000, 3400), (3400, 3600), (3600, 3800), (3800, 4200), (4200, 4600), (4600, 5500)]:
        s = cov & (teff >= lo) & (teff < hi)
        if s.sum():
            p = np.percentile(dak[s], [5, 50, 95])
            say(f'    Teff {lo}-{hi}: n={s.sum():6d}  median={p[1]:+.3f}  5-95%=[{p[0]:+.3f},{p[2]:+.3f}]'
                f'  frac|dA_K|>0.1={np.mean(np.abs(dak[s]) > 0.1):.2f}')
    say(f'    all covered: frac|dA_K|>0.05={np.mean(np.abs(dak[cov]) > 0.05):.2f}  '
        f'>0.1={np.mean(np.abs(dak[cov]) > 0.1):.2f}')

    # independent check with J-Ks
    ejk = c['J_Ks'] - loci['J_Ks'](teff, mh)
    base = cov & np.isfinite(ejk) & (ak_new > 0.1) & (ak_new < 2.0)
    s = base & (teff > 4200)
    scale = np.median(ejk[s] / ak_new[s])
    say(f'\nE(J-Ks)/A_K from warm (Teff>4200) midplane giants, 0.1<A_K<2: {scale:.3f}')
    ak_jk = ejk / scale
    r_old, r_new = ak_rjce - ak_jk, ak_new - ak_jk
    tedges = np.arange(3000, 5600, 100)
    cen, m_old, _, n = binned(teff[base], r_old[base], tedges)
    _, m_new, s_new, _ = binned(teff[base], r_new[base], tedges)
    say('A_K(H-W2) - A_K(J-Ks) vs Teff (midplane, covered stars):')
    for row in zip(cen, m_old, m_new, s_new, n):
        say('  Teff=%4d  RJCE=%+.3f  new=%+.3f  (scatter %.3f)  n=%d' % row)

    fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    ax = axes[0]
    ax.scatter(teff[cov], dak[cov], s=1, alpha=0.15, c='0.4', rasterized=True)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_ylabel('A_K(new) − A_K(RJCE)')
    ax.set_title(f'Midplane giants (|b|<2°, W2>{W2_LIM}) with locus coverage')
    ax = axes[1]
    ax.scatter(teff[base], r_old[base], s=1, alpha=0.05, color='C3', rasterized=True)
    ax.plot(cen, m_old, 'o-', color='C3', ms=4, label='RJCE (flat 0.05)')
    ax.plot(cen, m_new, 'o-', color='C0', ms=4, label='Teff-dependent locus')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_ylabel('A_K(H−W2) − A_K(J−Ks)')
    ax.set_xlabel('ASPCAP Teff (K)')
    ax.invert_xaxis()
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'midplane_dAK.png'), dpi=130)
    plt.close(fig)

    # save the H-W2 locus grid
    L = loci['H_W2']
    out = Table()
    out['teff'] = L.tcen
    for i, (lo, hi) in enumerate(MH_BINS):
        out[f'hw2_mh{L.mcen[i]:+.2f}'] = L.smooth[i]
        out[f'n_mh{L.mcen[i]:+.2f}'] = L.n[i]
    out.write(os.path.join(outdir, 'hw2_locus_grid.csv'), overwrite=True)
    log.close()


if __name__ == '__main__':
    main(*sys.argv[1:4])
