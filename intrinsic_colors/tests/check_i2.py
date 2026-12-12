"""Check the GLIMPSE [4.5] path of PhotFit (v0.1).

[1] The library's (H-[4.5])0 (H-W2 locus + Teff-only (W2-[4.5])0 offset)
    against the binned bridge locus from i2_locus.py.
[2] Blind test on APOGEE giants with good [4.5]: spectroscopic labels hidden;
    'truth' A_K = 0.918 E(H-[4.5]) / (1 + r) from the spectroscopic Teff/[M/H].
    Compared with the W2-only fit (truth from H-W2) and RJCE on [4.5].
[3] Per-star agreement of the [4.5] and W2 fits, by W2 magnitude.

Usage: python intrinsic_colors/tests/check_i2.py <astra_raw.fits> <sfd_map_dir> <i2_loci.pkl>
"""
import os
import pickle
import sys
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # intrinsic_colors/
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'python'))
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from hgetargeting.extinction import PhotFit, FLAGS, load_loci  # noqa: E402
from rjce_trial import load, base_cuts  # noqa: E402

warnings.simplefilter('ignore')


def rs(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def main(path, mapdir, pkl):
    with open(pkl, 'rb') as fh:
        P = pickle.load(fh)
    lib = load_loci()
    assert 'H_I2' in lib, 'loci file has no W2_I2_BRIDGE table'
    rng = np.random.default_rng(0)
    T, M = rng.uniform(3000, 5300, 20000), rng.uniform(-1.2, 0.4, 20000)
    d = lib['H_I2'](T, M) - P['H_I2_bridge'](T, M)
    print(f"[1] r = {lib['H_I2'].r:+.4f};  library - binned bridge (H-[4.5])0: median {np.nanmedian(d):+.4f},"
          f" sd {np.nanstd(d):.4f}, |diff|>0.02: {np.nanmean(np.abs(d) > 0.02):.1%}")
    for lo in range(3000, 5200, 400):
        m = (T >= lo) & (T < lo + 400)
        print(f'      Teff {lo}-{lo+400}: {np.nanmedian(d[m]):+.4f}')

    t = load(path, mapdir)
    f = lambda k: np.array(t[k], float)
    i2, ei2 = f('mag4_5'), f('d4_5m')
    i2[(i2 < -100) | (i2 > 50)] = np.nan
    sel = base_cuts(t) & np.isfinite(i2) & (ei2 < 0.05) & (i2 > 6.5) & (f('w2_mag') > 7)
    t = t[sel]
    f = lambda k: np.array(t[k], float)
    teff, mh = f('teff'), f('m_h_atm')
    args = [f(k) for k in ('j_mag', 'h_mag', 'k_mag', 'w1_mag', 'w2_mag', 'e_j_mag', 'e_h_mag', 'e_k_mag',
                           'e_w1_mag', 'e_w2_mag')]
    i2, ei2 = f('mag4_5'), f('d4_5m')
    pf = PhotFit()
    r_i2 = pf.fit(*args, i2=i2, ei2=ei2)
    r_w2 = pf.fit(*args)
    assert np.all(r_i2['flags'] & FLAGS['USED_I2'])
    assert not np.any(r_w2['flags'] & FLAGS['USED_I2'])
    h = f('h_mag')
    k = pf.cfg['rjce_coef']
    true_i2 = k * (h - i2 - lib['H_I2'](teff, mh)) / (1 + lib['H_I2'].r)
    true_w2 = k * (h - pf.correct_w2(f('w2_mag')) - lib['H_W2'](teff, mh))
    print(f'\n[2] blind test, {len(t)} giants with GLIMPSE [4.5]:  median / robust sd of fit - truth')
    print('    Teff        n   [4.5] fit vs [4.5] truth   W2 fit vs W2 truth   RJCE-[4.5]   RJCE-W2')
    for lo, hi in [(3100, 3300), (3300, 3500), (3500, 3700), (3700, 3900), (3900, 4200), (4200, 4600), (4600, 5300)]:
        m = (teff >= lo) & (teff < hi) & np.isfinite(true_i2) & np.isfinite(true_w2)
        if m.sum() < 30:
            continue
        a = r_i2['ak'][m] - true_i2[m]
        b = r_w2['ak'][m] - true_w2[m]
        print(f'    {lo}-{hi} {m.sum():6d}   {np.nanmedian(a):+.3f} / {rs(a):.3f}            {np.nanmedian(b):+.3f} / {rs(b):.3f}'
              f'       {np.nanmedian(r_i2["ak_rjce"][m] - true_i2[m]):+.3f}      {np.nanmedian(r_w2["ak_rjce"][m] - true_w2[m]):+.3f}')
    m = np.isfinite(true_i2)
    print(f'    |dA_K| > 0.1:  [4.5] fit {np.nanmean(np.abs(r_i2["ak"][m] - true_i2[m]) > 0.1):.3f}'
          f'   W2 fit {np.nanmean(np.abs(r_w2["ak"][m] - true_w2[m]) > 0.1):.3f}'
          f'   RJCE-[4.5] {np.nanmean(np.abs(r_i2["ak_rjce"][m] - true_i2[m]) > 0.1):.3f}')
    print(f'    truth [4.5] - truth W2: median {np.nanmedian(true_i2 - true_w2):+.4f}, robust sd {rs(true_i2 - true_w2):.4f}')

    print('\n[3] [4.5] fit - W2 fit (same star), by W2 magnitude:  median / robust sd  (n)')
    dd = r_i2['ak'] - r_w2['ak']
    w2 = f('w2_mag')
    print('    ' + '  '.join(f'{lo}-{lo+1}: {np.nanmedian(dd[(w2 >= lo) & (w2 < lo + 1)]):+.3f} / {rs(dd[(w2 >= lo) & (w2 < lo + 1)]):.3f} ({((w2 >= lo) & (w2 < lo + 1)).sum()})'
                          for lo in range(7, 12) if ((w2 >= lo) & (w2 < lo + 1)).sum() > 30))
    assert abs(np.nanmedian(dd)) < 0.02, 'the [4.5] and W2 fits disagree'
    print('\nall [4.5] checks passed')


if __name__ == '__main__':
    main(*sys.argv[1:4])
