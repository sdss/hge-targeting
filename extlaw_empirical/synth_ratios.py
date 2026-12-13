"""Synthetic photometry of reddened cool giants: bandpass (non-monochromatic) effects.

PHOENIX-ACES HiRes spectra (Husser+2013; Teff 3000-5400 K, one giant log g per
Teff, [M/H] = 0, -0.5, -1) are reddened with several extinction laws and
integrated through the 2MASS (Cohen+2003) and WISE (Wright+2010) relative
spectral responses, photon-counting: m = -2.5 log int F_lam lam T dlam.

For each star and law it tabulates, vs extinction:
  E(c)/E(H-W2) for c = J-H, H-Ks, H-W1, W1-W2   (cumulative, as observed)
  A_Ks / E(H-W2)                                  (the RJCE coefficient)
and compares the trends with E(H-W2) and with Teff against the APOGEE
measurement in excess_table.fits (from extlaw_trial.py).

Usage: python synth_ratios.py <external_dir> <excess_table.fits> <outdir>
  external_dir holds filters/{2mass_J,H,Ks.html (IRSA sec6_4a tables), RSR-W1.txt, RSR-W2.txt} and phoenix/.
"""
import glob
import os
import re
import sys
import warnings

import astropy.units as u
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from dust_extinction.averages import G21_MWAvg
from dust_extinction.parameter_averages import G23

warnings.simplefilter('ignore')
BANDS = ['J', 'H', 'Ks', 'W1', 'W2']
COLS = {'J_H': ('J', 'H'), 'H_Ks': ('H', 'Ks'), 'H_W1': ('H', 'W1'), 'W1_W2': ('W1', 'W2')}
AK0 = np.arange(0, 4.01, 0.05)            # monochromatic A at 2.159 um


def read_filters(d):
    f = {}
    for name in ('J', 'H', 'Ks'):
        txt = re.sub(r'<[^>]*>', ' ', open(os.path.join(d, f'2mass_{name}.html'), errors='ignore').read())
        pairs = re.findall(r'^\s*(\d\.\d+)\s+([0-9.Ee+-]+)\s*$', txt, flags=re.M)
        f[name] = (np.array([float(a) for a, b in pairs]), np.array([float(b) for a, b in pairs]))
    for b in ('W1', 'W2'):
        a = np.loadtxt(os.path.join(d, f'RSR-{b}.txt'), comments='#')
        f[b] = (a[:, 0], a[:, 1])
    return f


def law_funcs():
    """A(lam)/A(2.159um) for each law; lam in um."""
    out = {}
    for name, m in [('G23 Rv3.1', G23(Rv=3.1)), ('G21 MWAvg', G21_MWAvg())]:
        ref = m(2.159 * u.micron)
        out[name] = (lambda mm, rr: (lambda lam: mm(lam * u.micron) / rr))(m, ref)
    for a in (1.7, 1.9, 2.1, 2.3):
        out[f'PL a={a}'] = (lambda aa: (lambda lam: (lam / 2.159) ** -aa))(a)
    return out


def main(ext, excess, outdir):
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, 'synth_summary.txt'), 'w')

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + '\n')

    filt = read_filters(os.path.join(ext, 'filters'))
    for b in BANDS:
        lam, t = filt[b]
        say(f'{b}: {lam.min():.3f}-{lam.max():.3f} um, photon-weighted mean {np.sum(lam**2*t)/np.sum(lam*t):.3f} (flat spectrum)')
    wave = fits.getdata(os.path.join(ext, 'phoenix', 'WAVE.fits')) / 1e4      # um (vacuum)
    sel = (wave > 1.0) & (wave < 5.6)
    wfull = wave[sel]
    dfull = np.gradient(wfull)
    edges = np.arange(1.0, 5.6 + 1e-9, 0.0005)               # rebin to 5 A (R > 2000), flux-conserving mean
    bidx = np.clip(np.digitize(wfull, edges) - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    wsum = np.bincount(bidx, dfull, nb)
    wave = 0.5 * (edges[:-1] + edges[1:])
    dl = np.diff(edges)
    rebin = lambda f: np.bincount(bidx, f * dfull, nb) / np.where(wsum > 0, wsum, 1)
    T = {b: np.interp(wave, *filt[b], left=0, right=0) for b in BANDS}
    inband = {b: T[b] > 0 for b in BANDS}
    laws = law_funcs()
    L = {ln: f(wave) for ln, f in laws.items()}

    files = sorted(glob.glob(os.path.join(ext, 'phoenix', 'lte*.fits')))
    rows = []
    for fn in files:
        h = fits.getheader(fn)
        flux = rebin(fits.getdata(fn)[sel].astype(float))
        teff, logg, mh = h['PHXTEFF'], h['PHXLOGG'], h['PHXM_H']
        for ln in laws:
            mags = {}
            for b in BANDS:
                m = inband[b]
                w = flux[m] * wave[m] * T[b][m] * dl[m]
                att = 10 ** (-0.4 * np.outer(AK0, L[ln][m]))
                mags[b] = -2.5 * np.log10(att @ w / w.sum())          # band extinction A_b(AK0)
            rows.append(dict(teff=teff, logg=logg, mh=mh, law=ln, **{f'A_{b}': mags[b] for b in BANDS}))
    say(f'{len(files)} spectra x {len(laws)} laws')

    def derived(r):
        A = {b: r[f'A_{b}'] for b in BANDS}
        ehw2 = A['H'] - A['W2']
        d = {'E_H_W2': ehw2, 'AK_coef': A['Ks'] / ehw2}
        for c, (x, y) in COLS.items():
            d[c] = (A[x] - A[y]) / ehw2
        return d

    # ---- 1. trends with extinction (4200 K, solar) -----------------------------
    say('\n1. Synthetic ratios vs E(H-W2), Teff 4200 K, [M/H]=0  (index 0 = linear/low-A limit)')
    egrid = [0.1, 0.4, 0.8, 1.2, 1.6, 2.0, 3.0]
    for ln in laws:
        r = [x for x in rows if x['law'] == ln and x['teff'] == 4200 and x['mh'] == 0][0]
        d = derived(r)
        cells = []
        for e in egrid:
            k = np.argmin(np.abs(d['E_H_W2'] - e))
            cells.append(f"E={e}: " + ' '.join(f"{d[c][k]:.3f}" for c in ['J_H', 'H_Ks', 'H_W1']) + f" | {d['AK_coef'][k]:.3f}")
        say(f'  {ln:10s} ' + '   '.join(cells))
    say('  (columns: J_H H_Ks H_W1 | A_Ks/E(H-W2))')

    # ---- observed ---------------------------------------------------------------
    t = Table.read(excess)
    eh = np.array(t['E_H_W2']); teo = np.array(t['teff'])
    obsE = {}
    say('\n   observed (APOGEE, 3800-5200 K): E-bin  J_H H_Ks H_W1')
    ebins = [(0.3, 0.45), (0.45, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.3), (1.3, 1.7), (1.7, 2.2)]
    for lo, hi in ebins:
        s = (eh >= lo) & (eh < hi)
        obsE[(lo, hi)] = (np.median(eh[s]), {c: np.nanmedian(np.array(t[f'E_{c}'])[s] / eh[s]) for c in COLS},
                          np.median(teo[s]))
        say(f'   {lo:.2f}-{hi:.2f} (Teff med {np.median(teo[s]):.0f}): ' + ' '.join(f"{obsE[(lo,hi)][1][c]:.3f}" for c in ['J_H', 'H_Ks', 'H_W1']))

    # ---- 2. Teff trend at E(H-W2) ~ 0.7 --------------------------------------
    say('\n2. Ratios vs Teff at E(H-W2)=0.7 (synthetic: mean of [M/H]=0 and -0.5)')
    tgrid = np.arange(3000, 5401, 100)
    synT = {}
    for ln in laws:
        arr = {c: [] for c in list(COLS) + ['AK_coef']}
        for te in tgrid:
            vals = {c: [] for c in arr}
            for mh in (0.0, -0.5):
                r = [x for x in rows if x['law'] == ln and x['teff'] == te and x['mh'] == mh]
                if not r:
                    continue
                d = derived(r[0])
                for c in arr:
                    vals[c].append(np.interp(0.7, d['E_H_W2'], d[c]))
            for c in arr:
                arr[c].append(np.mean(vals[c]) if vals[c] else np.nan)
        synT[ln] = {c: np.array(v) for c, v in arr.items()}
        say(f'  {ln:10s} J_H: ' + ' '.join(f'{te}:{v:.3f}' for te, v in zip(tgrid[::4], synT[ln]['J_H'][::4]))
            + ' | H_Ks: ' + ' '.join(f'{v:.3f}' for v in synT[ln]['H_Ks'][::4])
            + ' | H_W1: ' + ' '.join(f'{v:.3f}' for v in synT[ln]['H_W1'][::4])
            + ' | A_Ks/E: ' + ' '.join(f'{v:.3f}' for v in synT[ln]['AK_coef'][::4]))
    say(f'      (Teff columns {list(tgrid[::4])})')
    s0 = (eh > 0.4) & (eh < 1.2)
    obsT = {c: [] for c in COLS}
    tob = np.arange(3800, 5200, 100)
    for te in tob:
        s = s0 & (teo >= te) & (teo < te + 100)
        for c in COLS:
            obsT[c].append(np.nanmedian(np.array(t[f'E_{c}'])[s] / eh[s]) if s.sum() > 40 else np.nan)
    obsT = {c: np.array(v) for c, v in obsT.items()}
    say('  observed   J_H: ' + ' '.join(f'{te}:{v:.3f}' for te, v in zip(tob[::2], obsT['J_H'][::2]))
        + ' | H_Ks: ' + ' '.join(f'{v:.3f}' for v in obsT['H_Ks'][::2]) + ' | H_W1: ' + ' '.join(f'{v:.3f}' for v in obsT['H_W1'][::2]))
    say('\n   change 4000 -> 5000 K:  synthetic vs observed')
    for c in ['J_H', 'H_Ks', 'H_W1']:
        o = obsT[c][tob == 5000][0] - obsT[c][tob == 4000][0]
        sv = {ln: synT[ln][c][tgrid == 5000][0] - synT[ln][c][tgrid == 4000][0] for ln in laws}
        say(f'     {c}: observed {o:+.3f};  synthetic ' + ', '.join(f'{ln} {v:+.3f}' for ln, v in sv.items()))
    say('\n   change E(H-W2) 0.37 -> 1.45 at 4200 K: synthetic vs observed')
    olo, ohi = obsE[(0.3, 0.45)], obsE[(1.3, 1.7)]
    for c in ['J_H', 'H_Ks', 'H_W1']:
        sv = {}
        for ln in laws:
            d = derived([x for x in rows if x['law'] == ln and x['teff'] == 4200 and x['mh'] == 0][0])
            sv[ln] = np.interp(ohi[0], d['E_H_W2'], d[c]) - np.interp(olo[0], d['E_H_W2'], d[c])
        say(f'     {c}: observed {ohi[1][c]-olo[1][c]:+.3f};  synthetic ' + ', '.join(f'{ln} {v:+.3f}' for ln, v in sv.items()))

    # ---- 3. what it means for A_K ----------------------------------------------
    say('\n3. RJCE coefficient A_Ks/E(H-W2) (0.918 in RJCE): vs E(H-W2) and Teff, G23 and PL a=1.9')
    for ln in ['G23 Rv3.1', 'PL a=1.9', 'PL a=2.1']:
        for te in (3400, 4000, 4800):
            d = derived([x for x in rows if x['law'] == ln and x['teff'] == te and x['mh'] == 0][0])
            say(f'   {ln:10s} {te} K: ' + '  '.join(f"E={e}:{np.interp(e, d['E_H_W2'], d['AK_coef']):.3f}" for e in (0.1, 0.5, 1.0, 2.0, 3.0)))

    # ---- save + plot ----------------------------------------------------------------
    tab = Table(rows=[{**{k: v for k, v in r.items() if not k.startswith('A_')}} for r in rows])
    for b in BANDS:
        tab[f'A_{b}'] = np.array([r[f'A_{b}'] for r in rows])
    tab.meta['AK0'] = 'monochromatic A at 2.159um grid: 0..4 step 0.05'
    tab.write(os.path.join(outdir, 'synth_extinction.fits'), overwrite=True)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    show = ['G23 Rv3.1', 'PL a=1.7', 'PL a=1.9', 'PL a=2.1']
    for j, c in enumerate(['J_H', 'H_Ks', 'H_W1']):
        ax = axes[0, j]
        for ln in show:
            d = derived([x for x in rows if x['law'] == ln and x['teff'] == 4200 and x['mh'] == 0][0])
            m = d['E_H_W2'] > 0.2
            ax.plot(d['E_H_W2'][m], d[c][m], label=ln)
        ax.plot([v[0] for v in obsE.values()], [v[1][c] for v in obsE.values()], 'ko', label='APOGEE')
        ax.set(xlabel='E(H−W2)', ylabel=f'E({c.replace("_", "−")})/E(H−W2)', xlim=(0, 2.5), title='vs extinction (4200 K)')
        ax.legend(fontsize=7)
        ax = axes[1, j]
        for ln in show:
            ax.plot(tgrid, synT[ln][c], label=ln)
        ax.plot(tob + 50, obsT[c], 'ko', label='APOGEE')
        ax.set(xlabel='Teff', ylabel=f'E({c.replace("_", "−")})/E(H−W2)', title='vs Teff at E(H−W2)≈0.7')
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'synth_vs_observed.png'), dpi=130)
    plt.close(fig)
    log.close()


if __name__ == '__main__':
    main(*sys.argv[1:4])
