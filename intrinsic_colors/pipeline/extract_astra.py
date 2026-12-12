"""Stream a column subset out of the Astra ASPCAP allStar catalog (HDU 2).

The table is ~5 GB uncompressed, so rows are read from the gzip stream in
chunks and only the needed columns are kept.

Usage: python extract_astra.py <astraAllStarASPCAP.fits.gz> <out.fits>
"""
import gzip
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table

KEEP = [
    'sdss_id', 'sdss4_apogee_id', 'gaia_dr3_source_id', 'ra', 'dec', 'l', 'b',
    'plx', 'e_plx', 'g_mag', 'bp_mag', 'rp_mag',
    'j_mag', 'e_j_mag', 'h_mag', 'e_h_mag', 'k_mag', 'e_k_mag',
    'w1_mag', 'e_w1_mag', 'w1_frac', 'w2_mag', 'e_w2_mag', 'w2_frac',
    'w1uflags', 'w2uflags', 'w1aflags', 'w2aflags',
    'mag4_5', 'd4_5m', 'sqf_4_5',
    'ebv', 'ebv_flags', 'ebv_sfd', 'ebv_bayestar_2019', 'ebv_edenhofer_2023',
    'ebv_zhang_2023', 'ebv_rjce_glimpse', 'ebv_rjce_allwise',
    'telescope', 'snr', 'spectrum_flags',
    'irfm_teff', 'teff', 'e_teff', 'logg', 'e_logg', 'm_h_atm', 'e_m_h_atm',
    'fe_h', 'e_fe_h', 'result_flags', 'flag_warn', 'flag_bad',
]


def main(infile, outfile, chunk=100_000):
    with fits.open(infile) as h:
        hdr = h[2].header
        cols = h[2].columns
        datloc = h[2].fileinfo()['datLoc']
    dtype = cols.dtype.newbyteorder('>')
    nrows, rowlen = hdr['NAXIS2'], hdr['NAXIS1']
    assert dtype.itemsize == rowlen
    keep = [c for c in KEEP if c in cols.names]
    missing = set(KEEP) - set(keep)
    if missing:
        print('missing columns:', missing)

    parts = []
    with gzip.open(infile, 'rb') as fz:
        fz.seek(datloc)
        done = 0
        while done < nrows:
            n = min(chunk, nrows - done)
            buf = fz.read(n * rowlen)
            arr = np.frombuffer(buf, dtype=dtype, count=n)
            parts.append(np.array(arr[keep]))
            done += n
            print(f'{done}/{nrows}', flush=True)
    data = np.concatenate(parts)
    t = Table(data)
    # apply TSCAL/TZERO (e.g. unsigned ints) and decode strings
    for c in keep:
        col = cols[c]
        if col.format == 'L':  # FITS logicals are stored as 'T'/'F' bytes
            t[c] = np.asarray(t[c]).astype('i1') == ord('T')
            continue
        if col.bzero not in (None, 0) or col.bscale not in (None, 1):
            t[c] = t[c].astype(float) * (col.bscale or 1) + (col.bzero or 0)
            if col.bzero == 2**63 or col.bzero == 2**31 or col.bzero == 2**15:
                t[c] = np.round(t[c]).astype('u8')
        if t[c].dtype.kind == 'S':
            t[c] = np.char.strip(np.char.decode(t[c], 'ascii'))
        if t[c].dtype.byteorder == '>':
            t[c] = t[c].astype(t[c].dtype.newbyteorder('='))
    t.write(outfile, overwrite=True)
    print('wrote', outfile, len(t))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
