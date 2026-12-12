"""Build an ASPCAP table for rjce_trial.py that uses raw (uncalibrated) parameters
and fills the S/N missing for SDSS-IV rows in Astra 0.8 from DR17 allStarLiter.

Inputs are two column extracts made by extract_astra.py from the same Astra file
(so they are row-aligned): the photometry extract and the raw-parameter extract.

Usage: python build_aspcap_raw.py <astra_trim.fits> <astra_cool.fits> <allStarLiter-dr17.fits.gz> <out.fits>
"""
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table


def main(trim, cool, dr17, out):
    t = Table.read(trim)
    c = Table.read(cool)
    assert len(t) == len(c) and np.all(np.array(t['sdss_id']) == np.array(c['sdss_id']))

    # --- DR17 S/N per APOGEE_ID (best row) ---------------------------------
    h = fits.getdata(dr17, 1)
    aid = np.char.strip(np.array(h['APOGEE_ID']).astype(str))
    snr17 = np.nan_to_num(np.array(h['SNR'], float), nan=-1)
    o = np.lexsort((-snr17, aid))
    aid, snr17 = aid[o], snr17[o]
    _, first = np.unique(aid, return_index=True)
    aid, snr17 = aid[first], snr17[first]

    a4 = np.char.strip(np.array(t['sdss4_apogee_id']).astype(str))
    snr = np.array(t['snr'], float)
    need = ~np.isfinite(snr) & (a4 != '')
    idx = np.searchsorted(aid, a4)
    idx = np.clip(idx, 0, len(aid) - 1)
    hit = need & (aid[idx] == a4)
    snr[hit] = np.where(snr17[idx[hit]] > 0, snr17[idx[hit]], np.nan)
    print(f'rows with missing S/N: {need.sum()}, filled from DR17: {hit.sum()}, '
          f'still missing: {(~np.isfinite(snr)).sum()}')
    t['snr'] = snr
    t['snr_source'] = np.where(hit, 'dr17', 'astra')

    # --- swap in raw parameters -------------------------------------------
    for cal, raw in (('teff', 'raw_teff'), ('logg', 'raw_logg'), ('m_h_atm', 'raw_m_h_atm')):
        t[f'cal_{cal}'] = t[cal]
        v = np.array(c[raw], float)
        v[v < -100] = np.nan          # -999 sentinels
        t[cal] = v
    t['raw_teff'] = t['teff']
    t.write(out, overwrite=True)
    print('wrote', out, len(t))


if __name__ == '__main__':
    main(*sys.argv[1:5])
