"""End-to-end check of the packaged library against the trial pipeline.

1. The frozen FITS loci evaluate identically to the pickled trial loci.
2. On APOGEE giants, hge_ext.PhotFit reproduces the blind-test A_K errors of
   pipeline/photfit_test.py ('all 4 colors, MAP').
3. Missing J and missing W1 are handled (colors dropped, flags set).

Usage: python intrinsic_colors/tests/check_photfit.py <astra_raw.fits> <sfd_map_dir> <loci.pkl>
"""
import os
import pickle
import sys
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # intrinsic_colors/
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'python'))            # repo python/ (if not installed)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
warnings.simplefilter('ignore')

from hgetargeting.extinction import PhotFit, FLAGS, load_loci  # noqa: E402
from rjce_trial import load, base_cuts, RJCE_COEF  # noqa: E402


def main(path, mapdir, pkl):
    # --- 1. loci ------------------------------------------------------------
    with open(pkl, 'rb') as fh:
        L = pickle.load(fh)
    lib = load_loci()
    rng = np.random.default_rng(0)
    T = rng.uniform(3000, 5500, 20000)
    M = rng.uniform(-1.5, 0.5, 20000)
    for col in [c for c in lib if c in L['hl']]:      # H_I2 is checked in check_i2.py
        ref = L['hl'][col](T, M)
        bad = ~np.isfinite(ref)
        ref[bad] = L['al'][col](T[bad], M[bad])
        new = lib[col](T, M)
        same = (np.isnan(ref) == np.isnan(new)).all() and np.allclose(ref[np.isfinite(ref)], new[np.isfinite(new)])
        print(f'[1] locus {col:6s}: identical = {same}')
        assert same

    # --- 2. blind test reproduction -----------------------------------------
    t = load(path, mapdir)
    good = base_cuts(t)
    f = lambda k: np.array(t[k], float)
    teff, mh = f('teff'), f('m_h_atm')
    pf = PhotFit()
    j, h, ks, w1, w2 = f('j_mag'), f('h_mag'), f('k_mag'), f('w1_mag'), f('w2_mag')
    ej, eh, eks, ew1, ew2 = (f(f'e_{b}_mag') for b in ['j', 'h', 'k', 'w1', 'w2'])
    w2c = pf.correct_w2(w2)
    ak_true = RJCE_COEF * ((h - w2c) - lib['H_W2'](teff, mh))
    use = good & (teff > 3100) & (teff < 5300) & np.isfinite(ak_true) & (w1 > 8.5) & np.isfinite(w2c) \
        & np.isfinite(j) & np.isfinite(ks)
    idx = np.where(use)[0]
    idx = np.r_[idx[teff[idx] < 3700], rng.choice(idx[teff[idx] >= 3700], 40000, replace=False)]
    print(f'\n[2] fitting {len(idx)} APOGEE giants with the library')
    r = pf.fit(j[idx], h[idx], ks[idx], w1[idx], w2[idx], ej[idx], eh[idx], eks[idx], ew1[idx], ew2[idx])
    dA = np.array(r['ak']) - ak_true[idx]
    dR = np.array(r['ak_rjce']) - ak_true[idx]
    tt = teff[idx]
    rs = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    expect = {(3100, 3300): 0.042, (3300, 3500): 0.035, (3500, 3700): 0.016, (3700, 3900): 0.000,
              (3900, 4200): -0.002, (4200, 4600): 0.001, (4600, 5300): 0.000}
    for (lo, hi), e in expect.items():
        s = (tt >= lo) & (tt < hi)
        print(f'   {lo}-{hi}: n={s.sum():6d}  dA_K {np.median(dA[s]):+.3f} / {rs(dA[s]):.3f}'
              f'  (trial: {e:+.3f})   RJCE {np.median(dR[s]):+.3f}')
        assert abs(np.median(dA[s]) - e) < 0.01
    print(f'   |dA_K|>0.1: {np.mean(np.abs(dA) > 0.1):.3f}   RJCE {np.mean(np.abs(dR) > 0.1):.3f}')
    fl = np.array(r['flags'])
    for name, bit in FLAGS.items():
        print(f'   flag {name:15s} {np.mean(fl & bit > 0):.3%}')

    # --- 3. missing bands ---------------------------------------------------
    sub = idx[:5000]
    nan = np.full(len(sub), np.nan)
    r3 = pf.fit(nan, h[sub], ks[sub], w1[sub], w2[sub], nan, eh[sub], eks[sub], ew1[sub], ew2[sub])
    r4 = pf.fit(j[sub], h[sub], ks[sub], nan, w2[sub], ej[sub], eh[sub], eks[sub], nan, ew2[sub])
    for lab, rr, bit in [('no J', r3, FLAGS['NO_J']), ('no W1', r4, FLAGS['NO_W1'])]:
        d = np.array(rr['ak']) - ak_true[sub]
        ok = np.isfinite(d)
        print(f'[3] {lab}: fitted {ok.mean():.0%}, flag set {np.mean(np.array(rr["flags"]) & bit > 0):.0%},'
              f' ncolors={np.median(rr["ncolors"]):.0f}, dA_K median {np.median(d[ok]):+.3f} / {rs(d[ok]):.3f}')
        assert ok.all() and (np.array(rr['flags']) & bit > 0).all()
    print('\nall checks passed')


if __name__ == '__main__':
    main(*sys.argv[1:4])
