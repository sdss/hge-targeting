"""Freeze the calibrated intrinsic-color loci into a standalone FITS file.

Reads the Locus objects that anchor_trial.py pickles (high-latitude 'hl' and
neighbor-anchored 'al') and writes one table HDU per (color, source):
    EXTNAME = <COLOR>_<HL|ANCHOR>, rows = Teff bin centers,
    columns teff, val_0..val_4 (smoothed locus per [M/H] bin), n_0..n_4 (stars per bin),
    header MCEN0..MCEN4 = median [M/H] of each bin.
The library (hgetargeting.extinction.loci) evaluates these exactly as rjce_trial.Locus does.

Usage: python export_loci.py <loci.pkl> <out.fits>
"""
import os
import pickle
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so the pickle finds rjce_trial

COLORS = ['H_W2', 'J_H', 'H_Ks', 'H_W1', 'W1_W2', 'J_Ks']


def main(pkl, out):
    with open(pkl, 'rb') as fh:
        L = pickle.load(fh)
    hdus = [fits.PrimaryHDU()]
    hdus[0].header['VERSION'] = ('v0', 'HGE Problem 1 loci, 2026-12-11')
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
    fits.HDUList(hdus).writeto(out, overwrite=True)
    print('wrote', out, len(hdus) - 1, 'tables')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
