"""Freeze the calibrated intrinsic-color loci into a standalone FITS file.

Reads the Locus objects that anchor_trial.py pickles (high-latitude 'hl' and
neighbor-anchored 'al') and writes one table HDU per (color, source):
    EXTNAME = <COLOR>_<HL|ANCHOR>, rows = Teff bin centers,
    columns teff, val_0..val_4 (smoothed locus per [M/H] bin), n_0..n_4 (stars per bin),
    header MCEN0..MCEN4 = median [M/H] of each bin.
The library (hgetargeting.extinction.loci) evaluates these exactly as rjce_trial.Locus does.

v0.1 adds GLIMPSE [4.5]: with the i2_locus.py pickle, a table W2_I2_BRIDGE holds
(W2-[4.5])0 vs Teff (n-weighted mean over [M/H] bins, which agree to ~0.01) and
header R_W2I2 = E(W2-[4.5])/E(H-W2). The library builds
(H-[4.5])0 = (H-W2)0 + (W2-[4.5])0.

Usage: python export_loci.py <loci.pkl> <out.fits> [i2_loci.pkl]
"""
import os
import pickle
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so the pickle finds rjce_trial

COLORS = ['H_W2', 'J_H', 'H_Ks', 'H_W1', 'W1_W2', 'J_Ks']


def main(pkl, out, i2pkl=None):
    with open(pkl, 'rb') as fh:
        L = pickle.load(fh)
    hdus = [fits.PrimaryHDU()]
    hdus[0].header['VERSION'] = ('v0.1' if i2pkl else 'v0', 'HGE Problem 1 loci (v0.1 adds [4.5])')
    hdus[0].header['TEFFSCL'] = ('ASPCAP raw', 'Teff scale of the loci')
    for src, key in (('HL', 'hl'), ('ANCHOR', 'al')):
        for col in COLORS:
            loc = L[key][col]
            cols = [fits.Column(name='teff', format='D', array=loc.tcen)]
            for i in range(len(loc.mcen)):
                cols.append(fits.Column(name=f'val_{i}', format='D', array=loc.smooth[i]))
            for i in range(len(loc.mcen)):
                cols.append(fits.Column(name=f'n_{i}', format='J', array=loc.n[i]))
            h = fits.BinTableHDU.from_columns(cols, name=f'{col}_{src}')
            for i, m in enumerate(loc.mcen):
                h.header[f'MCEN{i}'] = (float(m), f'median [M/H] of bin {i}')
            hdus.append(h)
    if i2pkl:
        with open(i2pkl, 'rb') as fh:
            I2 = pickle.load(fh)
        loc = I2['W2_I2']
        n = np.where(np.isfinite(loc.smooth), loc.n, 0).astype(float)
        tot = n.sum(0)
        val = np.where(tot > 0, np.nansum(np.nan_to_num(loc.smooth) * n, 0) / np.maximum(tot, 1), np.nan)
        ok = tot > 0
        h = fits.BinTableHDU.from_columns([fits.Column(name='teff', format='D', array=loc.tcen[ok]),
                                           fits.Column(name='val', format='D', array=val[ok]),
                                           fits.Column(name='n', format='J', array=tot[ok].astype(int))],
                                          name='W2_I2_BRIDGE')
        h.header['R_W2I2'] = (float(I2['r']), 'E(W2-[4.5])/E(H-W2), fitted within cells')
        h.header['R_ERR'] = (float(I2['r_err']), 'bootstrap error of R_W2I2')
        h.header['COMMENT'] = '(W2-[4.5])0 vs Teff; constant beyond the table ends'
        hdus.append(h)
    fits.HDUList(hdus).writeto(out, overwrite=True)
    print('wrote', out, len(hdus) - 1, 'tables')


if __name__ == '__main__':
    main(*sys.argv[1:4])
